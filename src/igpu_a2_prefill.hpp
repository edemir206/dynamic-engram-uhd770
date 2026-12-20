#pragma once
// Zero-Copy Intel UHD Xe-LP (24 EU) Vulkan 1.3/1.6 DP4A Prefill Engine for A2-8L & A2-4L!
// Reads the EXACT SAME A2-8L / A2-4L K_tile=256 packed weights directly from UMA RAM
// (zero repacking, zero extra weight RAM!) and unpacks 4 consecutive weights per uint32
// via branchless SWAR bit-spread (m * 0x00204081 & 0x01010101) -> hardware OpSDot (DP4A INT8)!

#include "kernel_a2_4l_tile256.hpp"
#include "spirv_dp4a_emitter.hpp"
#include "vulkan_dp4a_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace n100 {

// Prepare FWHT-256 int8 activations [B, K] + x_scale [B, ng] + x_sum [B, ng] for iGPU DP4A!
// Uses exact same [-31..31] quantization as CPU prepare_a2_4l_tile256_act -> bit-exact parity!
inline void prepare_igpu_a2_batch_acts(
    const float *X_f32, int B, int K, bool use_fwht, uint64_t fwht_seed,
    const float *inv_smooth_scale,
    int8_t *out_xq, float *out_x_scale, int32_t *out_x_sum, int num_threads) {
    assert(K % 256 == 0);
    const int ng = K / 256;
    alignas(32) float rademacher[256];
    if (use_fwht) fill_rademacher_256(rademacher, fwht_seed);

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && B >= 2)
    for (int b = 0; b < B; ++b) {
        const float *xb = X_f32 + static_cast<std::size_t>(b) * static_cast<std::size_t>(K);
        int8_t *dq = out_xq + static_cast<std::size_t>(b) * static_cast<std::size_t>(K);
        float  *ds = out_x_scale + static_cast<std::size_t>(b) * static_cast<std::size_t>(ng);
        int32_t *dx = out_x_sum  + static_cast<std::size_t>(b) * static_cast<std::size_t>(ng);
        alignas(32) float buf[256];

        for (int g = 0; g < ng; ++g) {
            const float *src = xb + static_cast<std::size_t>(g) * 256ULL;
            if (inv_smooth_scale) {
                const float *is = inv_smooth_scale + static_cast<std::size_t>(g) * 256ULL;
                if (use_fwht) {
                    for (int i = 0; i < 256; i += 8) {
                        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(is + i));
                        _mm256_store_ps(buf + i, _mm256_mul_ps(v, _mm256_load_ps(rademacher + i)));
                    }
                    fwht256_inplace(buf);
                } else {
                    for (int i = 0; i < 256; i += 8) {
                        _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(is + i)));
                    }
                }
            } else if (use_fwht) {
                for (int i = 0; i < 256; i += 8) {
                    _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_load_ps(rademacher + i)));
                }
                fwht256_inplace(buf);
            } else {
                std::memcpy(buf, src, 256 * sizeof(float));
            }
            const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            __m256 vmaxv = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) {
                vmaxv = _mm256_max_ps(vmaxv, _mm256_and_ps(_mm256_load_ps(buf + i), vabs_mask));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmaxv), _mm256_extractf128_ps(vmaxv, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float amax = _mm_cvtss_f32(m128);
            const float x_sc = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
            const float inv_sc = (amax > 1e-12f) ? (31.0f / amax) : 0.0f;
            ds[g] = x_sc;
            const __m256 vinv = _mm256_set1_ps(inv_sc);
            const __m256i vmin = _mm256_set1_epi32(-31);
            const __m256i vmax = _mm256_set1_epi32(31);
            __m256i vsum = _mm256_setzero_si256();
            int8_t *dg = dq + static_cast<std::size_t>(g) * 256ULL;
            for (int i = 0; i < 256; i += 8) {
                __m256i vi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(buf + i), vinv));
                vi = _mm256_max_epi32(vi, vmin);
                vi = _mm256_min_epi32(vi, vmax);
                vsum = _mm256_add_epi32(vsum, vi);
                const __m128i lo32 = _mm256_castsi256_si128(vi);
                const __m128i hi32 = _mm256_extracti128_si256(vi, 1);
                const __m128i w16 = _mm_packs_epi32(lo32, hi32);
                const __m128i b8  = _mm_packs_epi16(w16, w16);
                _mm_storel_epi64(reinterpret_cast<__m128i *>(dg + i), b8);
            }
            alignas(32) int32_t sum_lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(sum_lanes), vsum);
            dx[g] = sum_lanes[0] + sum_lanes[1] + sum_lanes[2] + sum_lanes[3]
                  + sum_lanes[4] + sum_lanes[5] + sum_lanes[6] + sum_lanes[7];
        }
    }
}

// ============================================================================
// SPIR-V 1.6 Zero-Copy A2-8L (3-bit) / A2-4L (2-bit) Cooperative-SLM DP4A Shader (v3)
//
// Workgroup: LocalSize = (16, 16, 1) = 256 threads (16x Xe-LP SIMD16 subgroups)
//   - BM = 64 rows (4 row-blocks), BN = 64 tokens, K_sub = 32 (8 u32) -> TM = 4, TN = 4
//   - Total SLM = 4.25 KiB (slm_w[8*64] + slm_x[8*64] + slm_sc[64]) -> MAX Xe-LP occupancy!
//   - Transposed SLM layout [k * 64 + row] / [k * 64 + tok] -> ZERO SLM bank conflicts &
//     100% uniform SLM broadcast on X across SIMD16 lanes!
//   - 256 threads map 1:1 to 64 rows x 4 p-steps -> 1 SWAR unpack (8 weights) per 128 OpSDot!
//   - For B <= 64, gridY = 1 -> every weight in W is read from DDR4 EXACTLY ONCE!
//   - Inner k = 0..7 loop is fully unrolled (128 back-to-back OpSDot per sub-tile).
//
// Bindings (set 0):
//   0 = W_u32    (uint32_t[], raw zero-copy dense_ram / A2-8L or A2-4L buffer!)
//   1 = X_u32    (uint32_t[], [B, K/4], signed int8 activations)
//   2 = X_scale  (float[],    [B, ng])
//   3 = X_sum    (int32_t[],  [B, ng])
//   4 = Y_f32    (float[],    [B, M])
// PushConstants (28 bytes):
//   {M, ng, B, w_u32_offset, y_f32_offset, y_stride_m, b_offset}
// ============================================================================
inline std::vector<uint32_t> emit_spirv_dp4a_a2_tile256(
    bool is_8l, bool predicate_invalid_tokens = false) {
    SpirvBuilder sb;

    constexpr uint16_t OpExtInstImport = 11;
    constexpr uint16_t OpExtInst = 12;
    constexpr uint16_t OpTypeFloat = 22;
    constexpr uint16_t OpConvertSToF = 111;
    constexpr uint16_t OpFAdd = 129;
    constexpr uint16_t OpFMul = 133;
    constexpr uint16_t OpSelect = 169;
    constexpr uint16_t OpIEqual = 170;
    constexpr uint16_t OpShiftLeftLogical = 196;
    constexpr uint16_t OpBitwiseOr = 197;
    constexpr uint32_t GlslUnpackHalf2x16 = 62;

    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapShader});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProduct});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProductInput4x8BitPacked});

    const uint32_t ext_glsl = sb.next_id();
    {
        std::vector<uint32_t> w;
        w.push_back(ext_glsl);
        SpirvBuilder::append_string(w, "GLSL.std.450");
        sb.caps_.push_back(SpirvBuilder::pack_op(OpExtInstImport, static_cast<uint16_t>(1 + w.size())));
        sb.caps_.insert(sb.caps_.end(), w.begin(), w.end());
    }
    SpirvBuilder::append_op(sb.caps_, spv::OpMemoryModel, {0, 1});

    const uint32_t t_void = sb.next_id(), t_bool = sb.next_id();
    const uint32_t t_u32  = sb.next_id(), t_i32  = sb.next_id(), t_f32 = sb.next_id();
    const uint32_t t_vu3  = sb.next_id(), t_vf2  = sb.next_id(), t_fn  = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeVoid, {t_void});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeBool, {t_bool});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_u32, 32, 0});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_i32, 32, 1});
    SpirvBuilder::append_op(sb.types_, OpTypeFloat, {t_f32, 32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vu3, t_u32, 3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vf2, t_f32, 2});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeFunction, {t_fn, t_void});

    auto add_u32 = [&](uint32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_u32, id, v});
        return id;
    };
    auto add_i32 = [&](int32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_i32, id, static_cast<uint32_t>(v)});
        return id;
    };
    auto add_f32 = [&](float v) {
        uint32_t bits = 0; std::memcpy(&bits, &v, 4);
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_f32, id, bits});
        return id;
    };

    const uint32_t c_u0 = add_u32(0), c_u1 = add_u32(1), c_u2 = add_u32(2), c_u3 = add_u32(3);
    const uint32_t c_u4 = add_u32(4), c_u5 = add_u32(5), c_u6 = add_u32(6), c_u7 = add_u32(7), c_u8 = add_u32(8);
    const uint32_t c_u16 = add_u32(16), c_u32 = add_u32(32), c_u48 = add_u32(48), c_u63 = add_u32(63), c_u64 = add_u32(64);
    const uint32_t c_u264 = add_u32(264), c_u512 = add_u32(512);
    const uint32_t c_tile_u32 = add_u32(is_8l ? 392U : 264U);
    const uint32_t c_mask0f = add_u32(0x0FU);
    const uint32_t c_mul0 = add_u32(0x00204081U), c_and0 = add_u32(0x01010101U);
    const uint32_t c_mul1 = add_u32(0x00408102U), c_and1 = add_u32(0x02020202U);
    const uint32_t c_mul2 = add_u32(0x00810204U), c_and2 = add_u32(0x04040404U);
    const uint32_t c_scope_wg = add_u32(2), c_sem_wg = add_u32(264);

    const uint32_t c_i0 = add_i32(0), c_i_coeff = add_i32(is_8l ? 7 : 3);
    const uint32_t c_f0 = add_f32(0.0f);
    const uint32_t c_16m[4] = {c_u0, c_u16, c_u32, c_u48};
    uint32_t c_k64[8];
    for (int ki = 0; ki < 8; ++ki) c_k64[ki] = add_u32(static_cast<uint32_t>(ki * 64));

    // Storage buffer & SLM types (4.25 KiB total SLM!)
    const uint32_t t_rta_u32 = sb.next_id(), t_rta_i32 = sb.next_id(), t_rta_f32 = sb.next_id();
    const uint32_t t_ssbo_u32 = sb.next_id(), t_ssbo_i32 = sb.next_id(), t_ssbo_f32 = sb.next_id();
    const uint32_t t_pc_s = sb.next_id();
    const uint32_t t_slm_wx = sb.next_id(), t_slm_sc = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_i32, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_f32, t_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_u32, t_rta_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_i32, t_rta_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_f32, t_rta_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_pc_s, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeArray, {t_slm_wx, t_u32, c_u512}); // 8 k x 64 row/tok = 2 KiB
    SpirvBuilder::append_op(sb.types_, spv::OpTypeArray, {t_slm_sc, t_f32, c_u64});  // 64 f32 scales = 0.25 KiB

    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_u32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_i32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_f32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_u32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_u32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_i32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_i32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_f32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_f32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_pc_s, spv::DecBlock});
    for (uint32_t m = 0; m < 7; ++m) {
        SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_s, m, spv::DecOffset, m * 4});
    }

    const uint32_t tp_ssbo_u32 = sb.next_id(), tp_ssbo_i32 = sb.next_id(), tp_ssbo_f32 = sb.next_id();
    const uint32_t tp_u32_ssbo = sb.next_id(), tp_i32_ssbo = sb.next_id(), tp_f32_ssbo = sb.next_id();
    const uint32_t tp_pc_s = sb.next_id(), tp_u32_pc = sb.next_id(), tp_vu3_in = sb.next_id();
    const uint32_t tp_slm_wx = sb.next_id(), tp_slm_sc = sb.next_id();
    const uint32_t tp_u32_wg = sb.next_id(), tp_f32_wg = sb.next_id();
    const uint32_t tp_u32_fn = sb.next_id(), tp_i32_fn = sb.next_id(), tp_f32_fn = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_u32, spv::StorageStorageBuffer, t_ssbo_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_i32, spv::StorageStorageBuffer, t_ssbo_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_f32, spv::StorageStorageBuffer, t_ssbo_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_ssbo, spv::StorageStorageBuffer, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_i32_ssbo, spv::StorageStorageBuffer, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_f32_ssbo, spv::StorageStorageBuffer, t_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_s, spv::StoragePushConstant, t_pc_s});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_pc, spv::StoragePushConstant, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_vu3_in, spv::StorageInput, t_vu3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_slm_wx, spv::StorageWorkgroup, t_slm_wx});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_slm_sc, spv::StorageWorkgroup, t_slm_sc});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_wg, spv::StorageWorkgroup, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_f32_wg, spv::StorageWorkgroup, t_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_fn, spv::StorageFunction, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_i32_fn, spv::StorageFunction, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_f32_fn, spv::StorageFunction, t_f32});

    const uint32_t v_W = sb.next_id(), v_X = sb.next_id(), v_Xs = sb.next_id(), v_Xsum = sb.next_id(), v_Y = sb.next_id();
    const uint32_t v_pc = sb.next_id(), v_wgid = sb.next_id(), v_lid = sb.next_id();
    const uint32_t v_slm_x = sb.next_id(), v_slm_w = sb.next_id(), v_slm_sc = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_W,      spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_X,      spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_f32, v_Xs,     spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_i32, v_Xsum,   spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_f32, v_Y,      spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_pc_s,     v_pc,     spv::StoragePushConstant});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_vu3_in,   v_wgid,   spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_vu3_in,   v_lid,    spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_slm_wx,   v_slm_x,  spv::StorageWorkgroup});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_slm_wx,   v_slm_w,  spv::StorageWorkgroup});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_slm_sc,   v_slm_sc, spv::StorageWorkgroup});

    const uint32_t binds[5] = {v_W, v_X, v_Xs, v_Xsum, v_Y};
    for (uint32_t b = 0; b < 5; ++b) {
        SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {binds[b], spv::DecDescriptorSet, 0});
        SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {binds[b], spv::DecBinding, b});
    }
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_wgid, spv::DecBuiltIn, spv::BuiltInWorkgroupId});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_lid,  spv::DecBuiltIn, spv::BuiltInLocalInvocationId});

    const uint32_t fn_main = sb.next_id();
    {
        std::vector<uint32_t> ep = {5, fn_main};
        SpirvBuilder::append_string(ep, "main");
        ep.push_back(v_wgid); ep.push_back(v_lid);
        ep.push_back(v_W); ep.push_back(v_X); ep.push_back(v_Xs); ep.push_back(v_Xsum); ep.push_back(v_Y);
        ep.push_back(v_pc); ep.push_back(v_slm_x); ep.push_back(v_slm_w); ep.push_back(v_slm_sc);
        sb.entry_.push_back(SpirvBuilder::pack_op(spv::OpEntryPoint, static_cast<uint16_t>(1 + ep.size())));
        sb.entry_.insert(sb.entry_.end(), ep.begin(), ep.end());
    }
    SpirvBuilder::append_op(sb.entry_, spv::OpExecutionMode, {fn_main, 17 /* LocalSize */, 16, 16, 1});

    auto op = [&](uint16_t code, std::initializer_list<uint32_t> args) {
        SpirvBuilder::append_op(sb.code_, code, args);
    };
    auto uadd = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpIAdd, {t_u32, r, a, b}); return r; };
    auto umul = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpIMul, {t_u32, r, a, b}); return r; };
    auto ushr = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpShiftRightLogical, {t_u32, r, a, b}); return r; };
    auto ushl = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(OpShiftLeftLogical, {t_u32, r, a, b}); return r; };
    auto uand = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpBitwiseAnd, {t_u32, r, a, b}); return r; };
    auto uor  = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(OpBitwiseOr, {t_u32, r, a, b}); return r; };

    auto load_pc = [&](uint32_t idx_c) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_u32_pc, ptr, v_pc, idx_c});
        op(spv::OpLoad, {t_u32, val, ptr});
        return val;
    };
    auto load_u32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_u32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_u32, val, ptr});
        return val;
    };
    auto load_i32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_i32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_i32, val, ptr});
        return val;
    };
    auto load_f32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_f32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_f32, val, ptr});
        return val;
    };

    op(spv::OpFunction, {t_void, fn_main, 0, t_fn});
    const uint32_t lbl_entry = sb.next_id();
    op(spv::OpLabel, {lbl_entry});

    const uint32_t lv_g = sb.next_id(), lv_s = sb.next_id();
    op(spv::OpVariable, {tp_u32_fn, lv_g, spv::StorageFunction});
    op(spv::OpVariable, {tp_u32_fn, lv_s, spv::StorageFunction});

    uint32_t lv_acc[4][4], lv_facc[4][4]; // TM=4 rows x TN=4 tokens = 16 accumulators

    // All Function-storage variables must be declared before any
    // non-variable instruction in the first basic block.
    for (int m = 0; m < 4; ++m) {
        for (int t = 0; t < 4; ++t) {
            lv_acc[m][t]  = sb.next_id();
            lv_facc[m][t] = sb.next_id();
            op(spv::OpVariable, {tp_i32_fn, lv_acc[m][t],  spv::StorageFunction});
            op(spv::OpVariable, {tp_f32_fn, lv_facc[m][t], spv::StorageFunction});
        }
    }

    // Initialize only after all local variables have been declared.
    for (int m = 0; m < 4; ++m) {
        for (int t = 0; t < 4; ++t) {
            op(spv::OpStore, {lv_facc[m][t], c_f0});
        }
    }

    const uint32_t pc_M     = load_pc(c_u0); (void)pc_M;
    const uint32_t pc_ng    = load_pc(c_u1);
    const uint32_t pc_B     = load_pc(c_u2);
    const uint32_t pc_woff  = load_pc(c_u3);
    const uint32_t pc_yoff  = load_pc(c_u4);
    const uint32_t pc_ystr  = load_pc(c_u5);
    const uint32_t pc_boff = load_pc(c_u6);

    const uint32_t wgid = sb.next_id(), lid = sb.next_id();
    op(spv::OpLoad, {t_vu3, wgid, v_wgid});
    op(spv::OpLoad, {t_vu3, lid,  v_lid});
    const uint32_t rb_blk = sb.next_id(), b_blk = sb.next_id();
    const uint32_t lx = sb.next_id(), ly = sb.next_id();
    op(spv::OpCompositeExtract, {t_u32, rb_blk, wgid, 0});
    op(spv::OpCompositeExtract, {t_u32, b_blk,  wgid, 1});
    op(spv::OpCompositeExtract, {t_u32, lx,     lid,  0}); // 0..15
    op(spv::OpCompositeExtract, {t_u32, ly,     lid,  1}); // 0..15

    const uint32_t tid      = uadd(umul(ly, c_u16), lx);          // 0..255
    const uint32_t rb_base  = umul(rb_blk, c_u4);                 // first of 4 row-blocks
    const uint32_t row_base = umul(rb_blk, c_u64);                // first of 64 global rows
    const uint32_t b_base   = uadd(umul(b_blk, c_u64), pc_boff);                 // first of 64 tokens (BN=64)

    // Cooperative W unpack mapping: 256 threads = 64 rows x 4 p-offsets (ZERO bank conflicts!)
    const uint32_t w_row    = uand(tid, c_u63);                   // 0..63 = (ly & 3)*16 + lx
    const uint32_t rb_off   = uand(ly, c_u3);                     // 0..3
    const uint32_t p_off    = ushr(ly, c_u2);                     // 0..3
    const uint32_t rb_my    = uadd(rb_base, rb_off);
    const uint32_t r_word   = ushr(lx, c_u2);                     // 0..3
    const uint32_t r_shift  = ushl(uand(lx, c_u3), c_u3);         // 0,8,16,24
    const uint32_t sc_word  = ushr(lx, c_u1);                     // 0..7
    const uint32_t sc_is_lo = sb.next_id();
    op(OpIEqual, {t_bool, sc_is_lo, uand(lx, c_u1), c_u0});
    const uint32_t is_sc_thr = sb.next_id();
    op(spv::OpULessThan, {t_bool, is_sc_thr, tid, c_u64});        // ly < 4 -> 64 unique rows!

    const uint32_t slm_w_dst0 = uadd(umul(ushl(p_off, c_u1), c_u64), w_row);          // (2*p_off)*64 + w_row
    const uint32_t slm_w_dst1 = uadd(slm_w_dst0, c_u64);                              // (2*p_off+1)*64 + w_row

    // Cooperative X load mapping: 256 threads x 2 slots = 512 u32 (coalesced in k!)
    const uint32_t x_k      = uand(tid, c_u7);                    // 0..7
    const uint32_t x_tok0   = ushr(tid, c_u3);                    // 0..31
    const uint32_t x_tok1   = uadd(x_tok0, c_u32);                // 32..63
    const uint32_t slm_x_d0 = uadd(umul(x_k, c_u64), x_tok0);     // x_k*64 + x_tok0
    const uint32_t slm_x_d1 = uadd(slm_x_d0, c_u32);              // x_k*64 + x_tok1
    const uint32_t gtok0    = uadd(b_base, x_tok0);
    const uint32_t gtok1    = uadd(b_base, x_tok1);
    const uint32_t gtok0_ok = sb.next_id(), gtok1_ok = sb.next_id();
    op(spv::OpULessThan, {t_bool, gtok0_ok, gtok0, pc_B});
    op(spv::OpULessThan, {t_bool, gtok1_ok, gtok1, pc_B});

    const uint32_t rb_stride_u32 = umul(pc_ng, c_tile_u32);
    const uint32_t rb_my_base    = uadd(pc_woff, umul(rb_my, rb_stride_u32));
    const uint32_t x_stride_u32  = umul(pc_ng, c_u64);
    const uint32_t gtok0_xbase   = umul(gtok0, x_stride_u32);
    const uint32_t gtok1_xbase   = umul(gtok1, x_stride_u32);

    // Precompute inner-loop row/token offsets (transposed SLM -> ZERO bank conflicts!)
    uint32_t row_loc[4], tok_loc[4], bt_glob[4], bt_ok[4];
    for (int i = 0; i < 4; ++i) {
        row_loc[i] = uadd(lx, c_16m[i]);
        tok_loc[i] = uadd(ly, c_16m[i]);
        bt_glob[i] = uadd(b_base, tok_loc[i]);
        bt_ok[i]   = sb.next_id();
        op(spv::OpULessThan, {t_bool, bt_ok[i], bt_glob[i], pc_B});
    }

    auto unpack_4w = [&](uint32_t b0_nib, uint32_t b1_nib, uint32_t b2_nib_opt) {
        const uint32_t p0 = uand(umul(b0_nib, c_mul0), c_and0);
        const uint32_t p1 = uand(umul(b1_nib, c_mul1), c_and1);
        const uint32_t w01 = uor(p0, p1);
        if (!is_8l) return w01;
        const uint32_t p2 = uand(umul(b2_nib_opt, c_mul2), c_and2);
        return uor(w01, p2);
    };

    // Outer loop: g = 0 .. pc_ng - 1 (each group = 256 weights = 8 sub-tiles of 32 weights)
    op(spv::OpStore, {lv_g, c_u0});
    const uint32_t lbl_g_hdr = sb.next_id(), lbl_g_body = sb.next_id(), lbl_g_cont = sb.next_id(), lbl_g_end = sb.next_id();
    op(spv::OpBranch, {lbl_g_hdr});
    op(spv::OpLabel, {lbl_g_hdr});
    const uint32_t g_val = sb.next_id(), g_cond = sb.next_id();
    op(spv::OpLoad, {t_u32, g_val, lv_g});
    op(spv::OpULessThan, {t_bool, g_cond, g_val, pc_ng});
    op(spv::OpLoopMerge, {lbl_g_end, lbl_g_cont, 0});
    op(spv::OpBranchConditional, {g_cond, lbl_g_body, lbl_g_end});

    op(spv::OpLabel, {lbl_g_body});

    for (int m = 0; m < 4; ++m)
        for (int t = 0; t < 4; ++t)
            op(spv::OpStore, {lv_acc[m][t], c_i0});

    const uint32_t tile_my  = uadd(rb_my_base, umul(g_val, c_tile_u32));
    const uint32_t p01_base = uadd(uadd(tile_my, c_u8), r_word);
    const uint32_t p2_base  = is_8l ? uadd(uadd(tile_my, c_u264), r_word) : c_u0;
    const uint32_t g_x_off  = umul(g_val, c_u64);

    // Cooperative scale load into slm_sc[64] (only tid < 64)
    {
        const uint32_t l_sc_t = sb.next_id(), l_sc_m = sb.next_id();
        op(spv::OpSelectionMerge, {l_sc_m, 0});
        op(spv::OpBranchConditional, {is_sc_thr, l_sc_t, l_sc_m});
        op(spv::OpLabel, {l_sc_t});
        const uint32_t sc_raw = load_u32_ssbo(v_W, uadd(tile_my, sc_word));
        const uint32_t sc_v2 = sb.next_id(), sc_x = sb.next_id(), sc_y = sb.next_id(), w_sc = sb.next_id(), sc_p = sb.next_id();
        op(OpExtInst, {t_vf2, sc_v2, ext_glsl, GlslUnpackHalf2x16, sc_raw});
        op(spv::OpCompositeExtract, {t_f32, sc_x, sc_v2, 0});
        op(spv::OpCompositeExtract, {t_f32, sc_y, sc_v2, 1});
        op(OpSelect, {t_f32, w_sc, sc_is_lo, sc_x, sc_y});
        op(spv::OpAccessChain, {tp_f32_wg, sc_p, v_slm_sc, w_row});
        op(spv::OpStore, {sc_p, w_sc});
        op(spv::OpBranch, {l_sc_m});
        op(spv::OpLabel, {l_sc_m});
    }

    // Sub-tile loop: s = 0 .. 7 (each sub-tile = 4 p-steps = 8 u32 = 32 weights)
    op(spv::OpStore, {lv_s, c_u0});
    const uint32_t lbl_s_hdr = sb.next_id(), lbl_s_body = sb.next_id(), lbl_s_cont = sb.next_id(), lbl_s_end = sb.next_id();
    op(spv::OpBranch, {lbl_s_hdr});
    op(spv::OpLabel, {lbl_s_hdr});
    const uint32_t s_val = sb.next_id(), s_cond = sb.next_id();
    op(spv::OpLoad, {t_u32, s_val, lv_s});
    op(spv::OpULessThan, {t_bool, s_cond, s_val, c_u8});
    op(spv::OpLoopMerge, {lbl_s_end, lbl_s_cont, 0});
    op(spv::OpBranchConditional, {s_cond, lbl_s_body, lbl_s_end});

    op(spv::OpLabel, {lbl_s_body});

    // A) Cooperative 1-pair W SWAR unpack into slm_w[8][64] (0 bank conflicts!)
    const uint32_t p_val = uadd(ushl(s_val, c_u2), p_off);
    const uint32_t p8    = ushl(p_val, c_u3);
    const uint32_t w01_lo_w = load_u32_ssbo(v_W, uadd(p01_base, p8));
    const uint32_t w01_hi_w = load_u32_ssbo(v_W, uadd(uadd(p01_base, p8), c_u4));
    const uint32_t b01_lo   = ushr(w01_lo_w, r_shift);
    const uint32_t b01_hi   = ushr(w01_hi_w, r_shift);

    uint32_t b2_lo_nib = c_u0, b2_hi_nib = c_u0;
    if (is_8l) {
        const uint32_t w2_w    = load_u32_ssbo(v_W, uadd(p2_base, ushl(p_val, c_u2)));
        const uint32_t b2_byte = ushr(w2_w, r_shift);
        b2_lo_nib = uand(b2_byte, c_mask0f);
        b2_hi_nib = uand(ushr(b2_byte, c_u4), c_mask0f);
    }
    const uint32_t w_lo_4x8 = unpack_4w(uand(b01_lo, c_mask0f), uand(ushr(b01_lo, c_u4), c_mask0f), b2_lo_nib);
    const uint32_t w_hi_4x8 = unpack_4w(uand(b01_hi, c_mask0f), uand(ushr(b01_hi, c_u4), c_mask0f), b2_hi_nib);

    const uint32_t sw_p0 = sb.next_id(), sw_p1 = sb.next_id();
    op(spv::OpAccessChain, {tp_u32_wg, sw_p0, v_slm_w, slm_w_dst0});
    op(spv::OpAccessChain, {tp_u32_wg, sw_p1, v_slm_w, slm_w_dst1});
    op(spv::OpStore, {sw_p0, w_lo_4x8});
    op(spv::OpStore, {sw_p1, w_hi_4x8});

    // B) Cooperative X load (2 slots/thread) into slm_x[8][64]
    const uint32_t gk = uadd(uadd(g_x_off, ushl(s_val, c_u3)), x_k);
    auto load_x_slot = [&](uint32_t ok_flag, uint32_t xbase, uint32_t slm_dst) {
        const uint32_t sp = sb.next_id();
        op(spv::OpAccessChain, {tp_u32_wg, sp, v_slm_x, slm_dst});
        const uint32_t l_t = sb.next_id(), l_f = sb.next_id(), l_m = sb.next_id();
        op(spv::OpSelectionMerge, {l_m, 0});
        op(spv::OpBranchConditional, {ok_flag, l_t, l_f});
        op(spv::OpLabel, {l_t});
        const uint32_t xv = load_u32_ssbo(v_X, uadd(xbase, gk));
        op(spv::OpStore, {sp, xv});
        op(spv::OpBranch, {l_m});
        op(spv::OpLabel, {l_f});
        op(spv::OpStore, {sp, c_u0});
        op(spv::OpBranch, {l_m});
        op(spv::OpLabel, {l_m});
    };
    load_x_slot(gtok0_ok, gtok0_xbase, slm_x_d0);
    load_x_slot(gtok1_ok, gtok1_xbase, slm_x_d1);

    // Barrier 1: slm_w[8][64] and slm_x[8][64] ready
    op(spv::OpControlBarrier, {c_scope_wg, c_scope_wg, c_sem_wg});

    // C) Fully unrolled ki = 0..7: DP4A.
    for (int ki = 0; ki < 8; ++ki) {
        uint32_t wv[4];

        // W is shared by all four token accumulators.
        for (int m = 0; m < 4; ++m) {
            const uint32_t wp = sb.next_id();
            wv[m] = sb.next_id();
            op(spv::OpAccessChain, {tp_u32_wg, wp, v_slm_w,
                                    uadd(c_k64[ki], row_loc[m])});
            op(spv::OpLoad, {t_u32, wv[m], wp});
        }

        if (!predicate_invalid_tokens) {
            // Original path: calculate all four tokens.
            uint32_t xv[4];

            for (int t = 0; t < 4; ++t) {
                const uint32_t xp = sb.next_id();
                xv[t] = sb.next_id();
                op(spv::OpAccessChain, {tp_u32_wg, xp, v_slm_x,
                                        uadd(c_k64[ki], tok_loc[t])});
                op(spv::OpLoad, {t_u32, xv[t], xp});
            }

            for (int m = 0; m < 4; ++m) {
                for (int t = 0; t < 4; ++t) {
                    const uint32_t cur = sb.next_id();
                    const uint32_t d = sb.next_id();
                    const uint32_t nxt = sb.next_id();

                    op(spv::OpLoad, {t_i32, cur, lv_acc[m][t]});
                    op(spv::OpSDot, {t_i32, d, wv[m], xv[t], 0});
                    op(spv::OpIAdd, {t_i32, nxt, cur, d});
                    op(spv::OpStore, {lv_acc[m][t], nxt});
                }
            }
        } else {
            // Experimental path: skip X loads and DP4A for invalid tokens.
            // All branches reconverge before the workgroup barrier.
            for (int t = 0; t < 4; ++t) {
                const uint32_t l_compute = sb.next_id();
                const uint32_t l_merge = sb.next_id();

                op(spv::OpSelectionMerge, {l_merge, 0});
                op(spv::OpBranchConditional,
                   {bt_ok[t], l_compute, l_merge});

                op(spv::OpLabel, {l_compute});

                const uint32_t xp = sb.next_id();
                const uint32_t xv = sb.next_id();

                op(spv::OpAccessChain, {tp_u32_wg, xp, v_slm_x,
                                        uadd(c_k64[ki], tok_loc[t])});
                op(spv::OpLoad, {t_u32, xv, xp});

                for (int m = 0; m < 4; ++m) {
                    const uint32_t cur = sb.next_id();
                    const uint32_t d = sb.next_id();
                    const uint32_t nxt = sb.next_id();

                    op(spv::OpLoad, {t_i32, cur, lv_acc[m][t]});
                    op(spv::OpSDot, {t_i32, d, wv[m], xv, 0});
                    op(spv::OpIAdd, {t_i32, nxt, cur, d});
                    op(spv::OpStore, {lv_acc[m][t], nxt});
                }

                op(spv::OpBranch, {l_merge});
                op(spv::OpLabel, {l_merge});
            }
        }
    }

    // Barrier 2: finish reading SLM before next sub-tile overwrites
    op(spv::OpControlBarrier, {c_scope_wg, c_scope_wg, c_sem_wg});

    op(spv::OpBranch, {lbl_s_cont});
    op(spv::OpLabel, {lbl_s_cont});
    op(spv::OpStore, {lv_s, uadd(s_val, c_u1)});
    op(spv::OpBranch, {lbl_s_hdr});
    op(spv::OpLabel, {lbl_s_end});

    // D) Per-group exact dequantization across TM=4 rows x TN=4 tokens
    uint32_t wsc[4];
    for (int m = 0; m < 4; ++m) {
        const uint32_t sp = sb.next_id(); wsc[m] = sb.next_id();
        op(spv::OpAccessChain, {tp_f32_wg, sp, v_slm_sc, row_loc[m]});
        op(spv::OpLoad, {t_f32, wsc[m], sp});
    }
    for (int t = 0; t < 4; ++t) {
        const uint32_t l_ok = sb.next_id(), l_sk = sb.next_id();
        op(spv::OpSelectionMerge, {l_sk, 0});
        op(spv::OpBranchConditional, {bt_ok[t], l_ok, l_sk});

        op(spv::OpLabel, {l_ok});
        const uint32_t bg_idx = uadd(umul(bt_glob[t], pc_ng), g_val);
        const uint32_t xsum_v = load_i32_ssbo(v_Xsum, bg_idx);
        const uint32_t xsc_v  = load_f32_ssbo(v_Xs,   bg_idx);
        const uint32_t corr   = sb.next_id();
        op(spv::OpIMul, {t_i32, corr, c_i_coeff, xsum_v});
        for (int m = 0; m < 4; ++m) {
            const uint32_t acc_v = sb.next_id(), acc2 = sb.next_id(), dot_i = sb.next_id();
            const uint32_t dot_f = sb.next_id(), sc_mul = sb.next_id(), prod = sb.next_id(), cur_f = sb.next_id(), nxt_f = sb.next_id();
            op(spv::OpLoad, {t_i32, acc_v, lv_acc[m][t]});
            op(spv::OpIAdd, {t_i32, acc2, acc_v, acc_v});
            op(spv::OpISub, {t_i32, dot_i, acc2, corr});
            op(OpConvertSToF, {t_f32, dot_f, dot_i});
            op(OpFMul, {t_f32, sc_mul, wsc[m], xsc_v});
            op(OpFMul, {t_f32, prod, dot_f, sc_mul});
            op(spv::OpLoad, {t_f32, cur_f, lv_facc[m][t]});
            op(OpFAdd, {t_f32, nxt_f, cur_f, prod});
            op(spv::OpStore, {lv_facc[m][t], nxt_f});
        }
        op(spv::OpBranch, {l_sk});
        op(spv::OpLabel, {l_sk});
    }

    // Barrier 3: ensure all threads read slm_sc before next group g+1 overwrites slm_sc
    op(spv::OpControlBarrier, {c_scope_wg, c_scope_wg, c_sem_wg});
    op(spv::OpBranch, {lbl_g_cont});
    op(spv::OpLabel, {lbl_g_cont});
    op(spv::OpStore, {lv_g, uadd(g_val, c_u1)});
    op(spv::OpBranch, {lbl_g_hdr});
    op(spv::OpLabel, {lbl_g_end});

    // E) Write Y_f32[y_off + bt * y_stride_m + (row_base + m*16 + lx)] (100% coalesced!)
    for (int t = 0; t < 4; ++t) {
        const uint32_t l_w = sb.next_id(), l_d = sb.next_id();
        op(spv::OpSelectionMerge, {l_d, 0});
        op(spv::OpBranchConditional, {bt_ok[t], l_w, l_d});

        op(spv::OpLabel, {l_w});
        const uint32_t y_row0 = uadd(pc_yoff, uadd(umul(bt_glob[t], pc_ystr), uadd(row_base, lx)));
        for (int m = 0; m < 4; ++m) {
            const uint32_t y_ptr = sb.next_id(), y_val = sb.next_id();
            op(spv::OpLoad, {t_f32, y_val, lv_facc[m][t]});
            op(spv::OpAccessChain, {tp_f32_ssbo, y_ptr, v_Y, c_u0, uadd(y_row0, c_16m[m])});
            op(spv::OpStore, {y_ptr, y_val});
        }
        op(spv::OpBranch, {l_d});
        op(spv::OpLabel, {l_d});
    }

    op(spv::OpReturn, {});
    op(spv::OpFunctionEnd, {});
    return sb.finalize();
}

// ============================================================================
// Wave 6C: Zero-SLM, Zero-Barrier, L1-Broadcast Low-Batch Decode Shader (B in 1..4)
// Workgroup: LocalSize = (16, 2, 1) = 32 threads = 2 row-blocks (32 rows/WG)
//   - 1 thread = 1 output row -> 100% coalesced W reads, W unpacked straight to registers!
//   - X[0..B-1] (<=16 KiB) hits Xe-LP 192 KiB L1 uniform broadcast across all 16 lanes!
//   - Zero SLM, zero barriers, zero branches inside p = 0..31!
// ============================================================================
inline std::vector<uint32_t> emit_spirv_dp4a_a2_decode_b(bool is_8l, int B_fixed) {
    assert(B_fixed >= 1 && B_fixed <= 4);
    SpirvBuilder sb;

    constexpr uint16_t OpExtInstImport = 11;
    constexpr uint16_t OpExtInst = 12;
    constexpr uint16_t OpTypeFloat = 22;
    constexpr uint16_t OpConvertSToF = 111;
    constexpr uint16_t OpFAdd = 129;
    constexpr uint16_t OpFMul = 133;
    constexpr uint16_t OpSelect = 169;
    constexpr uint16_t OpIEqual = 170;
    constexpr uint16_t OpShiftLeftLogical = 196;
    constexpr uint16_t OpBitwiseOr = 197;
    constexpr uint32_t GlslUnpackHalf2x16 = 62;

    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapShader});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProduct});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProductInput4x8BitPacked});

    const uint32_t ext_glsl = sb.next_id();
    {
        std::vector<uint32_t> w;
        w.push_back(ext_glsl);
        SpirvBuilder::append_string(w, "GLSL.std.450");
        sb.caps_.push_back(SpirvBuilder::pack_op(OpExtInstImport, static_cast<uint16_t>(1 + w.size())));
        sb.caps_.insert(sb.caps_.end(), w.begin(), w.end());
    }
    SpirvBuilder::append_op(sb.caps_, spv::OpMemoryModel, {0, 1});

    const uint32_t t_void = sb.next_id(), t_bool = sb.next_id();
    const uint32_t t_u32  = sb.next_id(), t_i32  = sb.next_id(), t_f32 = sb.next_id();
    const uint32_t t_vu3  = sb.next_id(), t_vf2  = sb.next_id(), t_fn  = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeVoid, {t_void});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeBool, {t_bool});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_u32, 32, 0});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_i32, 32, 1});
    SpirvBuilder::append_op(sb.types_, OpTypeFloat, {t_f32, 32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vu3, t_u32, 3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vf2, t_f32, 2});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeFunction, {t_fn, t_void});

    auto add_u32 = [&](uint32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_u32, id, v});
        return id;
    };
    auto add_i32 = [&](int32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_i32, id, static_cast<uint32_t>(v)});
        return id;
    };
    auto add_f32 = [&](float v) {
        uint32_t bits = 0; std::memcpy(&bits, &v, 4);
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_f32, id, bits});
        return id;
    };

    const uint32_t c_u0 = add_u32(0), c_u1 = add_u32(1), c_u2 = add_u32(2), c_u3 = add_u32(3);
    const uint32_t c_u4 = add_u32(4), c_u5 = add_u32(5), c_u8 = add_u32(8);
    const uint32_t c_u16 = add_u32(16), c_u32 = add_u32(32), c_u64 = add_u32(64), c_u264 = add_u32(264);
    const uint32_t c_tile_u32 = add_u32(is_8l ? 392U : 264U);
    const uint32_t c_mask0f = add_u32(0x0FU);
    const uint32_t c_mul0 = add_u32(0x00204081U), c_and0 = add_u32(0x01010101U);
    const uint32_t c_mul1 = add_u32(0x00408102U), c_and1 = add_u32(0x02020202U);
    const uint32_t c_mul2 = add_u32(0x00810204U), c_and2 = add_u32(0x04040404U);
    const uint32_t c_i0 = add_i32(0), c_i_coeff = add_i32(is_8l ? 7 : 3);
    const uint32_t c_f0 = add_f32(0.0f);
    const uint32_t c_b[4] = {c_u0, c_u1, c_u2, c_u3};

    const uint32_t t_rta_u32 = sb.next_id(), t_rta_i32 = sb.next_id(), t_rta_f32 = sb.next_id();
    const uint32_t t_ssbo_u32 = sb.next_id(), t_ssbo_i32 = sb.next_id(), t_ssbo_f32 = sb.next_id();
    const uint32_t t_pc_s = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_i32, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_f32, t_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_u32, t_rta_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_i32, t_rta_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_f32, t_rta_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_pc_s, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32});

    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_u32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_i32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_f32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_u32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_u32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_i32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_i32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_f32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_f32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_pc_s, spv::DecBlock});
    for (uint32_t m = 0; m < 6; ++m) {
        SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_s, m, spv::DecOffset, m * 4});
    }

    const uint32_t tp_ssbo_u32 = sb.next_id(), tp_ssbo_i32 = sb.next_id(), tp_ssbo_f32 = sb.next_id();
    const uint32_t tp_u32_ssbo = sb.next_id(), tp_i32_ssbo = sb.next_id(), tp_f32_ssbo = sb.next_id();
    const uint32_t tp_pc_s = sb.next_id(), tp_u32_pc = sb.next_id(), tp_vu3_in = sb.next_id();
    const uint32_t tp_u32_fn = sb.next_id(), tp_i32_fn = sb.next_id(), tp_f32_fn = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_u32, spv::StorageStorageBuffer, t_ssbo_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_i32, spv::StorageStorageBuffer, t_ssbo_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_f32, spv::StorageStorageBuffer, t_ssbo_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_ssbo, spv::StorageStorageBuffer, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_i32_ssbo, spv::StorageStorageBuffer, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_f32_ssbo, spv::StorageStorageBuffer, t_f32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_s, spv::StoragePushConstant, t_pc_s});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_pc, spv::StoragePushConstant, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_vu3_in, spv::StorageInput, t_vu3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_u32_fn, spv::StorageFunction, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_i32_fn, spv::StorageFunction, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_f32_fn, spv::StorageFunction, t_f32});

    const uint32_t v_W = sb.next_id(), v_X = sb.next_id(), v_Xs = sb.next_id(), v_Xsum = sb.next_id(), v_Y = sb.next_id();
    const uint32_t v_pc = sb.next_id(), v_wgid = sb.next_id(), v_lid = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_W,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_X,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_f32, v_Xs,   spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_i32, v_Xsum, spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_f32, v_Y,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_pc_s,     v_pc,   spv::StoragePushConstant});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_vu3_in,   v_wgid, spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_vu3_in,   v_lid,  spv::StorageInput});

    const uint32_t binds[5] = {v_W, v_X, v_Xs, v_Xsum, v_Y};
    for (uint32_t b = 0; b < 5; ++b) {
        SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {binds[b], spv::DecDescriptorSet, 0});
        SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {binds[b], spv::DecBinding, b});
    }
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_wgid, spv::DecBuiltIn, spv::BuiltInWorkgroupId});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_lid,  spv::DecBuiltIn, spv::BuiltInLocalInvocationId});

    const uint32_t fn_main = sb.next_id();
    {
        std::vector<uint32_t> ep = {5, fn_main};
        SpirvBuilder::append_string(ep, "main");
        ep.push_back(v_wgid); ep.push_back(v_lid);
        ep.push_back(v_W); ep.push_back(v_X); ep.push_back(v_Xs); ep.push_back(v_Xsum); ep.push_back(v_Y);
        ep.push_back(v_pc);
        sb.entry_.push_back(SpirvBuilder::pack_op(spv::OpEntryPoint, static_cast<uint16_t>(1 + ep.size())));
        sb.entry_.insert(sb.entry_.end(), ep.begin(), ep.end());
    }
    SpirvBuilder::append_op(sb.entry_, spv::OpExecutionMode, {fn_main, 17 /* LocalSize */, 16, 2, 1});

    auto op = [&](uint16_t code, std::initializer_list<uint32_t> args) { SpirvBuilder::append_op(sb.code_, code, args); };
    auto uadd = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpIAdd, {t_u32, r, a, b}); return r; };
    auto umul = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpIMul, {t_u32, r, a, b}); return r; };
    auto ushr = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpShiftRightLogical, {t_u32, r, a, b}); return r; };
    auto ushl = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(OpShiftLeftLogical, {t_u32, r, a, b}); return r; };
    auto uand = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(spv::OpBitwiseAnd, {t_u32, r, a, b}); return r; };
    auto uor  = [&](uint32_t a, uint32_t b) { uint32_t r = sb.next_id(); op(OpBitwiseOr, {t_u32, r, a, b}); return r; };

    auto load_pc = [&](uint32_t idx_c) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_u32_pc, ptr, v_pc, idx_c});
        op(spv::OpLoad, {t_u32, val, ptr});
        return val;
    };
    auto load_u32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_u32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_u32, val, ptr});
        return val;
    };
    auto load_i32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_i32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_i32, val, ptr});
        return val;
    };
    auto load_f32_ssbo = [&](uint32_t var, uint32_t idx) {
        uint32_t ptr = sb.next_id(), val = sb.next_id();
        op(spv::OpAccessChain, {tp_f32_ssbo, ptr, var, c_u0, idx});
        op(spv::OpLoad, {t_f32, val, ptr});
        return val;
    };

    op(spv::OpFunction, {t_void, fn_main, 0, t_fn});
    const uint32_t lbl_entry = sb.next_id();
    op(spv::OpLabel, {lbl_entry});

    const uint32_t lv_g = sb.next_id(), lv_p = sb.next_id();
    op(spv::OpVariable, {tp_u32_fn, lv_g, spv::StorageFunction});
    op(spv::OpVariable, {tp_u32_fn, lv_p, spv::StorageFunction});

    uint32_t lv_acc[4], lv_facc[4];
    for (int b = 0; b < B_fixed; ++b) {
        lv_acc[b]  = sb.next_id();
        lv_facc[b] = sb.next_id();
        op(spv::OpVariable, {tp_i32_fn, lv_acc[b],  spv::StorageFunction});
        op(spv::OpVariable, {tp_f32_fn, lv_facc[b], spv::StorageFunction});
        op(spv::OpStore, {lv_facc[b], c_f0});
    }

    const uint32_t pc_M    = load_pc(c_u0); (void)pc_M;
    const uint32_t pc_ng   = load_pc(c_u1);
    const uint32_t pc_B    = load_pc(c_u2); (void)pc_B;
    const uint32_t pc_woff = load_pc(c_u3);
    const uint32_t pc_yoff = load_pc(c_u4);
    const uint32_t pc_ystr = load_pc(c_u5);

    const uint32_t wgid = sb.next_id(), lid = sb.next_id();
    op(spv::OpLoad, {t_vu3, wgid, v_wgid});
    op(spv::OpLoad, {t_vu3, lid,  v_lid});
    const uint32_t wg_x = sb.next_id(), lx = sb.next_id(), ly = sb.next_id();
    op(spv::OpCompositeExtract, {t_u32, wg_x, wgid, 0});
    op(spv::OpCompositeExtract, {t_u32, lx,   lid,  0}); // 0..15
    op(spv::OpCompositeExtract, {t_u32, ly,   lid,  1}); // 0..1

    const uint32_t rb_my      = uadd(umul(wg_x, c_u2), ly);
    const uint32_t global_row = uadd(umul(rb_my, c_u16), lx);
    const uint32_t r_word     = ushr(lx, c_u2);                  // 0..3
    const uint32_t r_shift    = ushl(uand(lx, c_u3), c_u3);      // 0,8,16,24
    const uint32_t sc_word    = ushr(lx, c_u1);                  // 0..7
    const uint32_t sc_is_lo   = sb.next_id();
    op(OpIEqual, {t_bool, sc_is_lo, uand(lx, c_u1), c_u0});

    const uint32_t rb_stride_u32 = umul(pc_ng, c_tile_u32);
    const uint32_t rb_my_base    = uadd(pc_woff, umul(rb_my, rb_stride_u32));
    const uint32_t x_stride_u32  = umul(pc_ng, c_u64);
    uint32_t xb_off[4];
    for (int b = 0; b < B_fixed; ++b) xb_off[b] = umul(c_b[b], x_stride_u32);

    auto unpack_4w = [&](uint32_t b0_nib, uint32_t b1_nib, uint32_t b2_nib_opt) {
        const uint32_t p0 = uand(umul(b0_nib, c_mul0), c_and0);
        const uint32_t p1 = uand(umul(b1_nib, c_mul1), c_and1);
        const uint32_t w01 = uor(p0, p1);
        if (!is_8l) return w01;
        const uint32_t p2 = uand(umul(b2_nib_opt, c_mul2), c_and2);
        return uor(w01, p2);
    };

    // Outer loop: g = 0 .. pc_ng - 1
    op(spv::OpStore, {lv_g, c_u0});
    const uint32_t lbl_g_hdr = sb.next_id(), lbl_g_body = sb.next_id(), lbl_g_cont = sb.next_id(), lbl_g_end = sb.next_id();
    op(spv::OpBranch, {lbl_g_hdr});
    op(spv::OpLabel, {lbl_g_hdr});
    const uint32_t g_val = sb.next_id(), g_cond = sb.next_id();
    op(spv::OpLoad, {t_u32, g_val, lv_g});
    op(spv::OpULessThan, {t_bool, g_cond, g_val, pc_ng});
    op(spv::OpLoopMerge, {lbl_g_end, lbl_g_cont, 0});
    op(spv::OpBranchConditional, {g_cond, lbl_g_body, lbl_g_end});

    op(spv::OpLabel, {lbl_g_body});
    for (int b = 0; b < B_fixed; ++b) op(spv::OpStore, {lv_acc[b], c_i0});

    const uint32_t tile_my  = uadd(rb_my_base, umul(g_val, c_tile_u32));
    const uint32_t p01_base = uadd(uadd(tile_my, c_u8), r_word);
    const uint32_t p2_base  = is_8l ? uadd(uadd(tile_my, c_u264), r_word) : c_u0;
    const uint32_t g_x_off  = umul(g_val, c_u64);

    // Load row FP16 scale
    const uint32_t sc_raw = load_u32_ssbo(v_W, uadd(tile_my, sc_word));
    const uint32_t sc_v2 = sb.next_id(), sc_x = sb.next_id(), sc_y = sb.next_id(), w_sc = sb.next_id();
    op(OpExtInst, {t_vf2, sc_v2, ext_glsl, GlslUnpackHalf2x16, sc_raw});
    op(spv::OpCompositeExtract, {t_f32, sc_x, sc_v2, 0});
    op(spv::OpCompositeExtract, {t_f32, sc_y, sc_v2, 1});
    op(OpSelect, {t_f32, w_sc, sc_is_lo, sc_x, sc_y});

    // Inner loop: p = 0 .. 31 (ZERO SLM, ZERO barriers, 100% coalesced W + L1 broadcast X!)
    op(spv::OpStore, {lv_p, c_u0});
    const uint32_t lbl_p_hdr = sb.next_id(), lbl_p_body = sb.next_id(), lbl_p_cont = sb.next_id(), lbl_p_end = sb.next_id();
    op(spv::OpBranch, {lbl_p_hdr});
    op(spv::OpLabel, {lbl_p_hdr});
    const uint32_t p_val = sb.next_id(), p_cond = sb.next_id();
    op(spv::OpLoad, {t_u32, p_val, lv_p});
    op(spv::OpULessThan, {t_bool, p_cond, p_val, c_u32});
    op(spv::OpLoopMerge, {lbl_p_end, lbl_p_cont, 0});
    op(spv::OpBranchConditional, {p_cond, lbl_p_body, lbl_p_end});

    op(spv::OpLabel, {lbl_p_body});
    const uint32_t p8 = ushl(p_val, c_u3);
    const uint32_t w01_lo_w = load_u32_ssbo(v_W, uadd(p01_base, p8));
    const uint32_t w01_hi_w = load_u32_ssbo(v_W, uadd(uadd(p01_base, p8), c_u4));
    const uint32_t b01_lo   = ushr(w01_lo_w, r_shift);
    const uint32_t b01_hi   = ushr(w01_hi_w, r_shift);
    uint32_t b2_lo_nib = c_u0, b2_hi_nib = c_u0;
    if (is_8l) {
        const uint32_t w2_w    = load_u32_ssbo(v_W, uadd(p2_base, ushl(p_val, c_u2)));
        const uint32_t b2_byte = ushr(w2_w, r_shift);
        b2_lo_nib = uand(b2_byte, c_mask0f);
        b2_hi_nib = uand(ushr(b2_byte, c_u4), c_mask0f);
    }
    const uint32_t w_lo_4x8 = unpack_4w(uand(b01_lo, c_mask0f), uand(ushr(b01_lo, c_u4), c_mask0f), b2_lo_nib);
    const uint32_t w_hi_4x8 = unpack_4w(uand(b01_hi, c_mask0f), uand(ushr(b01_hi, c_u4), c_mask0f), b2_hi_nib);

    const uint32_t k0 = uadd(g_x_off, ushl(p_val, c_u1));
    const uint32_t k1 = uadd(k0, c_u1);
    for (int b = 0; b < B_fixed; ++b) {
        const uint32_t x0 = load_u32_ssbo(v_X, uadd(xb_off[b], k0));
        const uint32_t x1 = load_u32_ssbo(v_X, uadd(xb_off[b], k1));
        const uint32_t d0 = sb.next_id(), d1 = sb.next_id(), d01 = sb.next_id(), cur = sb.next_id(), nxt = sb.next_id();
        op(spv::OpSDot, {t_i32, d0, w_lo_4x8, x0, 0});
        op(spv::OpSDot, {t_i32, d1, w_hi_4x8, x1, 0});
        op(spv::OpIAdd, {t_i32, d01, d0, d1});
        op(spv::OpLoad, {t_i32, cur, lv_acc[b]});
        op(spv::OpIAdd, {t_i32, nxt, cur, d01});
        op(spv::OpStore, {lv_acc[b], nxt});
    }

    op(spv::OpBranch, {lbl_p_cont});
    op(spv::OpLabel, {lbl_p_cont});
    op(spv::OpStore, {lv_p, uadd(p_val, c_u1)});
    op(spv::OpBranch, {lbl_p_hdr});
    op(spv::OpLabel, {lbl_p_end});

    // Exact per-group dequantization for b = 0..B_fixed-1
    for (int b = 0; b < B_fixed; ++b) {
        const uint32_t bg_idx = uadd(umul(c_b[b], pc_ng), g_val);
        const uint32_t xsum_v = load_i32_ssbo(v_Xsum, bg_idx);
        const uint32_t xsc_v  = load_f32_ssbo(v_Xs,   bg_idx);
        const uint32_t corr   = sb.next_id(), acc_v = sb.next_id(), acc2 = sb.next_id(), dot_i = sb.next_id();
        const uint32_t dot_f  = sb.next_id(), sc_mul = sb.next_id(), prod = sb.next_id(), cur_f = sb.next_id(), nxt_f = sb.next_id();
        op(spv::OpIMul, {t_i32, corr, c_i_coeff, xsum_v});
        op(spv::OpLoad, {t_i32, acc_v, lv_acc[b]});
        op(spv::OpIAdd, {t_i32, acc2, acc_v, acc_v});
        op(spv::OpISub, {t_i32, dot_i, acc2, corr});
        op(OpConvertSToF, {t_f32, dot_f, dot_i});
        op(OpFMul, {t_f32, sc_mul, w_sc, xsc_v});
        op(OpFMul, {t_f32, prod, dot_f, sc_mul});
        op(spv::OpLoad, {t_f32, cur_f, lv_facc[b]});
        op(OpFAdd, {t_f32, nxt_f, cur_f, prod});
        op(spv::OpStore, {lv_facc[b], nxt_f});
    }

    op(spv::OpBranch, {lbl_g_cont});
    op(spv::OpLabel, {lbl_g_cont});
    op(spv::OpStore, {lv_g, uadd(g_val, c_u1)});
    op(spv::OpBranch, {lbl_g_hdr});
    op(spv::OpLabel, {lbl_g_end});

    for (int b = 0; b < B_fixed; ++b) {
        const uint32_t y_idx = uadd(pc_yoff, uadd(umul(c_b[b], pc_ystr), global_row));
        const uint32_t y_ptr = sb.next_id(), y_val = sb.next_id();
        op(spv::OpLoad, {t_f32, y_val, lv_facc[b]});
        op(spv::OpAccessChain, {tp_f32_ssbo, y_ptr, v_Y, c_u0, y_idx});
        op(spv::OpStore, {y_ptr, y_val});
    }

    op(spv::OpReturn, {});
    op(spv::OpFunctionEnd, {});
    return sb.finalize();
}

// ============================================================================
// High-Level Zero-Copy Intel UHD iGPU Prefill Engine for Qwen3.5-35B-A3B
// Manages ONE zero-copy dense_ram UMA buffer + small activation/output scratch!
// ============================================================================
struct IgpuA2PrefillEngine {
    static constexpr int MAX_B = 256; // Wave 8C: supports B=64/128/256 prefill chunks (gridY = ceil(B/64))
    static constexpr int MAX_K = 4096;
    static constexpr int MAX_Y_ELEMS = 8192 + 4096; // QKV (8192) + Gate (4096) in ONE submit!

    struct PushArgs {
        uint32_t M;
        uint32_t ng;
        uint32_t B;
        uint32_t w_u32_offset;
        uint32_t y_f32_offset;
        uint32_t y_stride_m;
        uint32_t b_offset;
    };

    std::unique_ptr<VulkanDp4aContext> vk;
    ComputePipelineObj pipe_8l{};
    ComputePipelineObj pipe_8l_pred{};
    ComputePipelineObj pipe_4l{};
    ComputePipelineObj pipe_dec_8l[4]{}; // Wave 6C: specialized zero-barrier decode pipelines for B=1,2,3,4!
    UmaBuffer dense_uma{};   // Zero-copy 513 MiB dense_ram shared by CPU decode & iGPU prefill!
    UmaBuffer x_u32_uma{};   // [MAX_B * MAX_K] bytes = 256 KiB
    UmaBuffer x_sc_uma{};    // [MAX_B * (MAX_K/256)] floats = 4 KiB
    UmaBuffer x_sum_uma{};   // [MAX_B * (MAX_K/256)] int32 = 4 KiB
    UmaBuffer y_f32_uma{};   // [MAX_B * MAX_Y_ELEMS] floats = 3.0 MiB
    bool ready = false;
    std::string device_name;

    ~IgpuA2PrefillEngine() { release(); }

    void release() {
        if (!vk) return;
        vk->destroy_pipeline(pipe_8l);
        vk->destroy_pipeline(pipe_8l_pred);
        vk->destroy_pipeline(pipe_4l);
        for (int i = 0; i < 4; ++i) vk->destroy_pipeline(pipe_dec_8l[i]);
        vk->destroy_buffer(y_f32_uma);
        vk->destroy_buffer(x_sum_uma);
        vk->destroy_buffer(x_sc_uma);
        vk->destroy_buffer(x_u32_uma);
        vk->destroy_buffer(dense_uma);
        vk.reset();
        ready = false;
    }

    bool init(std::size_t dense_bytes) {
        try {
            vk = std::make_unique<VulkanDp4aContext>();
            device_name = vk->device_name;
            dense_uma = vk->create_uma_buffer(dense_bytes);
            x_u32_uma = vk->create_uma_buffer(static_cast<std::size_t>(MAX_B) * MAX_K);
            x_sc_uma  = vk->create_uma_buffer(static_cast<std::size_t>(MAX_B) * (MAX_K / 256) * sizeof(float));
            x_sum_uma = vk->create_uma_buffer(static_cast<std::size_t>(MAX_B) * (MAX_K / 256) * sizeof(int32_t));
            y_f32_uma = vk->create_uma_buffer(2ULL * static_cast<std::size_t>(MAX_B) * MAX_Y_ELEMS * sizeof(float));

            auto spv8 = emit_spirv_dp4a_a2_tile256(true);
            auto spv8_pred = emit_spirv_dp4a_a2_tile256(true, true);
            auto spv4 = emit_spirv_dp4a_a2_tile256(false);

            pipe_8l = vk->create_pipeline(spv8, 5, sizeof(PushArgs), nullptr, 1);
            pipe_8l_pred = vk->create_pipeline(spv8_pred, 5, sizeof(PushArgs), nullptr, 1);
            pipe_4l = vk->create_pipeline(spv4, 5, sizeof(PushArgs), nullptr, 1);

            vk->bind_buffers_at(pipe_8l, 0, {&dense_uma, &x_u32_uma, &x_sc_uma, &x_sum_uma, &y_f32_uma});
            vk->bind_buffers_at(pipe_8l_pred, 0, {&dense_uma, &x_u32_uma, &x_sc_uma, &x_sum_uma, &y_f32_uma});
            vk->bind_buffers_at(pipe_4l, 0, {&dense_uma, &x_u32_uma, &x_sc_uma, &x_sum_uma, &y_f32_uma});
            for (int b = 0; b < 4; ++b) {
                auto spv_d = emit_spirv_dp4a_a2_decode_b(true, b + 1);
                pipe_dec_8l[b] = vk->create_pipeline(spv_d, 5, sizeof(PushArgs), nullptr, 1);
                vk->bind_buffers_at(pipe_dec_8l[b], 0, {&dense_uma, &x_u32_uma, &x_sc_uma, &x_sum_uma, &y_f32_uma});
            }
            ready = true;
            return true;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[iGPU init] %s\n", e.what());
            release();
            return false;
        } catch (...) {
            release();
            return false;
        }
    }

    uint8_t *dense_ptr() noexcept { return static_cast<uint8_t *>(dense_uma.mapped); }

    struct MatDispatch {
        const uint8_t *w_ptr; // Must lie inside dense_uma!
        int M;                // Must be multiple of 64!
        uint32_t y_f32_offset;
        uint32_t y_stride_m;
    };

    // Execute 1..3 A2-8L projections sharing the SAME input X[B, K] in ONE single Vulkan submit!
    void run_dense_8l_multi(
        const float *X_f32, int B, int K, bool use_fwht, uint64_t fwht_seed,
        const float *inv_smooth_scale, int cpu_threads,
        const MatDispatch *mats, int n_mats,
        int split_mode = -1, int y_slot = 0) {
        assert(ready && B >= 1 && B <= MAX_B && K <= MAX_K && (K % 256 == 0));
        assert(split_mode >= -1 && split_mode <= 1);
        prepare_igpu_a2_batch_acts(
            X_f32, B, K, use_fwht, fwht_seed, inv_smooth_scale,
            static_cast<int8_t *>(x_u32_uma.mapped),
            static_cast<float *>(x_sc_uma.mapped),
            static_cast<int32_t *>(x_sum_uma.mapped),
            cpu_threads);

        const uint8_t *base = dense_ptr();
        const uint32_t ng = static_cast<uint32_t>(K / 256);
        const uint32_t gy = static_cast<uint32_t>((B + 63) / 64);

        // Automatic split dispatch is initially restricted to the exact
        // QKV+Gate workload validated on Intel UHD 770:
        // K=2048, M=8192+4096, B=72 or B=80.
        const uint32_t y_slot_add = static_cast<uint32_t>(y_slot) *
                                    static_cast<uint32_t>(MAX_B * MAX_Y_ELEMS);
        const int batch_remainder = B % 64;

        const bool auto_split_candidate =
            K == 2048 &&
            B >= 64 &&
            (B == 72 || B == 80) &&
            n_mats == 2 &&
            mats != nullptr &&
            mats[0].M == 8192 &&
            mats[1].M == 4096 &&
            (batch_remainder == 8 || batch_remainder == 16);

        // -1 = automatic, 0 = original, 1 = forced split.
        const bool use_split_dispatch =
            split_mode == 1 ||
            (split_mode == -1 && auto_split_candidate);

        vk->begin_batch();
        for (int i = 0; i < n_mats; ++i) {
            assert((mats[i].M % 64) == 0);
            const std::size_t boff = static_cast<std::size_t>(mats[i].w_ptr - base);
            assert((boff & 3ULL) == 0 && boff < dense_uma.size);

            const uint32_t gx = static_cast<uint32_t>(mats[i].M / 64);

            if (!use_split_dispatch) {
                PushArgs pc{
                    static_cast<uint32_t>(mats[i].M),
                    ng,
                    static_cast<uint32_t>(B),
                    static_cast<uint32_t>(boff >> 2),
                    mats[i].y_f32_offset + y_slot_add,
                    mats[i].y_stride_m,
                    0
                };

                vk->cmd_dispatch(
                    pipe_8l, 0, &pc,
                    static_cast<uint32_t>(sizeof(PushArgs)),
                    gx, gy, 1);
            } else {
                const uint32_t full_blocks = static_cast<uint32_t>(B / 64);
                const uint32_t remainder = static_cast<uint32_t>(B % 64);

                if (full_blocks > 0) {
                    PushArgs pc_full{
                        static_cast<uint32_t>(mats[i].M),
                        ng,
                        static_cast<uint32_t>(B),
                        static_cast<uint32_t>(boff >> 2),
                        mats[i].y_f32_offset + y_slot_add,
                        mats[i].y_stride_m,
                        0
                    };

                    vk->cmd_dispatch(
                        pipe_8l, 0, &pc_full,
                        static_cast<uint32_t>(sizeof(PushArgs)),
                        gx, full_blocks, 1);
                }

                if (remainder > 0) {
                    const uint32_t partial_offset = full_blocks * 64;

                    PushArgs pc_partial{
                        static_cast<uint32_t>(mats[i].M),
                        ng,
                        static_cast<uint32_t>(B),
                        static_cast<uint32_t>(boff >> 2),
                        mats[i].y_f32_offset + y_slot_add,
                        mats[i].y_stride_m,
                        partial_offset
                    };

                    vk->cmd_dispatch(
                        pipe_8l_pred, 0, &pc_partial,
                        static_cast<uint32_t>(sizeof(PushArgs)),
                        gx, 1, 1);
                }
            }
        }
        vk->end_and_submit_batch();
    }

    // Wave 6C: Ultra-fast Zero-Barrier Decode Dispatch (B in 1..4) for 1..3 A2-8L projections!
    void run_dense_8l_decode_multi(
        const float * const *X_ptrs, int B, int K, bool use_fwht, uint64_t fwht_seed,
        const float *inv_smooth_scale, int cpu_threads,
        const MatDispatch *mats, int n_mats) {
        assert(ready && B >= 1 && B <= 4 && K <= MAX_K && (K % 256 == 0));
        alignas(32) float X_contig[4 * MAX_K];
        for (int b = 0; b < B; ++b) std::memcpy(X_contig + static_cast<std::size_t>(b) * K, X_ptrs[b], static_cast<std::size_t>(K) * sizeof(float));
        prepare_igpu_a2_batch_acts(
            X_contig, B, K, use_fwht, fwht_seed, inv_smooth_scale,
            static_cast<int8_t *>(x_u32_uma.mapped),
            static_cast<float *>(x_sc_uma.mapped),
            static_cast<int32_t *>(x_sum_uma.mapped),
            cpu_threads);

        const uint8_t *base = dense_ptr();
        const uint32_t ng = static_cast<uint32_t>(K / 256);
        auto &pipe = pipe_dec_8l[B - 1];

        vk->begin_batch();
        for (int i = 0; i < n_mats; ++i) {
            assert((mats[i].M % 32) == 0);
            const std::size_t boff = static_cast<std::size_t>(mats[i].w_ptr - base);
            assert((boff & 3ULL) == 0 && boff < dense_uma.size);
            PushArgs pc{
                static_cast<uint32_t>(mats[i].M),
                ng,
                static_cast<uint32_t>(B),
                static_cast<uint32_t>(boff >> 2),
                mats[i].y_f32_offset,
                mats[i].y_stride_m,
                  0
            };
            vk->cmd_dispatch(pipe, 0, &pc, static_cast<uint32_t>(sizeof(PushArgs)),
                             static_cast<uint32_t>(mats[i].M / 32), 1, 1);
        }
        vk->end_and_submit_batch();
    }

    const float *y_f32_ptr(int y_slot = 0) const noexcept {
        return static_cast<const float *>(y_f32_uma.mapped) +
               static_cast<std::size_t>(y_slot) * static_cast<std::size_t>(MAX_B) * MAX_Y_ELEMS;
    }
};

} // namespace n100
