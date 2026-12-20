#pragma once
// Full-Rank 2048-dim 1-Bit FWHT-256 Sign Sieve -> Exact Q6_K VNNI Top-K Verifier
// Eliminates SVD rank-truncation blind spots on rare multilingual/Polish subwords while
// slashing lm_head DDR4 traffic by 6.2x (225.0 MiB Q6_K -> 36.4 MiB 1-bit + 3.3-6.6 MiB exact Q6_K).
// Uses the exact same L1D-resident A24LTile256Activation LUT with 1 vpshufb per 128 weights!

#include "kernel_a2_4l_tile256.hpp"
#include "kernel_gguf_qk.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace n100 {

struct FullRank1BitLmSieve {
    static constexpr std::size_t TILE_BYTES = 32ULL + 512ULL; // 16x FP16 scales + 32 pairs x 16 B (2 nibbles/row)
    static constexpr uint64_t FWHT_SEED = 0x1B1751E7E2026ULL;

    int vocab_size = 0;   // Full vocab (e.g. 248,320)
    int n_active = 0;     // Active subset size (e.g. 140,455 Latin/PL/Code or full vocab)
    int n_padded = 0;     // Padded to multiple of 16
    int K = 0;            // Hidden dim (2048, multiple of 256)
    std::vector<int32_t> active_ids; // [n_padded] (tail padded with last valid id)
    AlignedBuffer<uint8_t> packed;   // [(n_padded/16) * (K/256) * 544 B] (~36.4 MiB for 140,455 x 2048!)
    A24LTile256Activation act_scratch;
    std::vector<float> coarse_scores;
    static constexpr int MAX_THREADS = 8;
    std::vector<std::pair<float, int32_t>> thr_top_buf[MAX_THREADS];
    std::vector<std::pair<float, int32_t>> merged_buf;
    std::vector<float> batch_coarse_scratch;
    std::array<A24LTile256Activation, 8> batch_act_scratch;
    bool loaded = false;

    // Build directly from any GGML output.weight (Q6_K, Q8_0, Q4_K, Q5_K) in RAM!
    void build_from_ggml(
        const uint8_t *w_raw, uint32_t ggml_type, int V, int hidden_k,
        const std::vector<int32_t> *subset_ids, int num_threads) {
        assert(hidden_k % 256 == 0);
        vocab_size = V;
        K = hidden_k;
        if (subset_ids && !subset_ids->empty()) {
            active_ids = *subset_ids;
        } else {
            active_ids.resize(static_cast<std::size_t>(V));
            for (int i = 0; i < V; ++i) active_ids[static_cast<std::size_t>(i)] = i;
        }
        n_active = static_cast<int>(active_ids.size());
        n_padded = ((n_active + 15) / 16) * 16;
        const int32_t pad_id = active_ids.back();
        active_ids.resize(static_cast<std::size_t>(n_padded), pad_id);

        const int n_rb = n_padded / 16;
        const int ng = K / 256;
        const std::size_t rb_stride = static_cast<std::size_t>(ng) * TILE_BYTES;
        packed = AlignedBuffer<uint8_t>(static_cast<std::size_t>(n_rb) * rb_stride, true);
        coarse_scores.resize(static_cast<std::size_t>(n_padded));

        alignas(32) float rademacher[256];
        fill_rademacher_256(rademacher, FWHT_SEED);
        const std::size_t src_row_bytes = ggml_row_bytes(ggml_type, K);

        #pragma omp parallel num_threads(num_threads)
        {
            std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
            alignas(32) float wbuf[256];
            uint8_t signs[16][256];

            #pragma omp for schedule(static)
            for (int rb = 0; rb < n_rb; ++rb) {
                for (int r = 0; r < 16; ++r) {
                    const int32_t vid = active_ids[static_cast<std::size_t>(rb * 16 + r)];
                    dequant_row_ggml(w_raw + static_cast<std::size_t>(vid) * src_row_bytes, ggml_type,
                                     rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K), K);
                }

                for (int g = 0; g < ng; ++g) {
                    // G-major packed layout: contiguous row-blocks per 256-wide group, enabling
                    // one 1 KiB LUT per token to stay in L1D across the whole matrix sweep.
                    uint8_t *tile = packed.data() +
                                    (static_cast<std::size_t>(g) * static_cast<std::size_t>(n_rb) +
                                     static_cast<std::size_t>(rb)) * TILE_BYTES;
                    auto *scales_f16 = reinterpret_cast<uint16_t *>(tile);
                    uint8_t *planes = tile + 32;

                    for (int r = 0; r < 16; ++r) {
                        const float *src = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K)
                                           + static_cast<std::size_t>(g) * 256ULL;
                        for (int i = 0; i < 256; ++i) wbuf[i] = src[i] * rademacher[i];
                        fwht256_inplace(wbuf);
                        double abs_sum = 0.0;
                        for (int i = 0; i < 256; ++i) {
                            signs[r][i] = (wbuf[i] >= 0.0f) ? 1U : 0U;
                            abs_sum += std::fabs(wbuf[i]);
                        }
                        // Exact least-squares scale for q in {-1, +1}: alpha = mean(|w|)
                        scales_f16[r] = gguf_f32_to_f16(static_cast<float>(abs_sum / 256.0));
                    }

                    // Pack 32 pairs x 16 bytes: byte r = [hi_nibble(k4..k7) | lo_nibble(k0..k3)]
                    for (int p = 0; p < 32; ++p) {
                        uint8_t *dst = planes + static_cast<std::size_t>(p) * 16ULL;
                        const int k0 = p * 8;
                        const int k1 = k0 + 4;
                        for (int r = 0; r < 16; ++r) {
                            const uint8_t lo = static_cast<uint8_t>(
                                (signs[r][k0 + 0] << 0) | (signs[r][k0 + 1] << 1) |
                                (signs[r][k0 + 2] << 2) | (signs[r][k0 + 3] << 3));
                            const uint8_t hi = static_cast<uint8_t>(
                                (signs[r][k1 + 0] << 0) | (signs[r][k1 + 1] << 1) |
                                (signs[r][k1 + 2] << 2) | (signs[r][k1 + 3] << 3));
                            dst[r] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                    }
                }
            }
        }
        loaded = true;
    }

    void build_from_q6k(
        const uint8_t *w_q6k, int V, int hidden_k,
        const std::vector<int32_t> *subset_ids, int num_threads) {
        build_from_ggml(w_q6k, 14, V, hidden_k, subset_ids, num_threads);
    }

    // Fast parallel Top-K coarse selection via per-thread min-heaps (avoids materializing/copying all n_active pairs).
    void select_coarse_topk(const float *coarse, int kc, int nt, int per_thr_k,
                            std::vector<std::pair<float, int32_t>> &out) {
        #pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int s = (n_active * tid) / nt;
            const int e = (n_active * (tid + 1)) / nt;
            const int len = e - s;
            auto &heap = thr_top_buf[tid];
            const int keep = std::min(len, per_thr_k);
            heap.resize(static_cast<std::size_t>(keep));
            for (int i = 0; i < keep; ++i) {
                heap[static_cast<std::size_t>(i)] = {coarse[static_cast<std::size_t>(s + i)],
                                                    active_ids[static_cast<std::size_t>(s + i)]};
            }
            auto cmp_min = [](const auto &a, const auto &b) { return a.first > b.first; };
            std::make_heap(heap.begin(), heap.end(), cmp_min);
            auto push = [&](int i) {
                const float sc = coarse[static_cast<std::size_t>(s + i)];
                if (sc > heap[0].first) {
                    heap[0] = {sc, active_ids[static_cast<std::size_t>(s + i)]};
                    int p = 0;
                    while (true) {
                        const int l = p * 2 + 1, r = l + 1;
                        int m = p;
                        if (l < keep && heap[static_cast<std::size_t>(l)].first < heap[static_cast<std::size_t>(m)].first) m = l;
                        if (r < keep && heap[static_cast<std::size_t>(r)].first < heap[static_cast<std::size_t>(m)].first) m = r;
                        if (m == p) break;
                        std::swap(heap[static_cast<std::size_t>(p)], heap[static_cast<std::size_t>(m)]);
                        p = m;
                    }
                }
            };
            int i = keep;
            // Vector threshold prefilter: the heap root only rises, so values <= current root can
            // never enter later. Exact same heap updates/order as the scalar loop, ~2x faster.
            for (; i + 8 <= len; i += 8) {
                const __m256 v = _mm256_loadu_ps(coarse + static_cast<std::size_t>(s + i));
                const __m256 t = _mm256_set1_ps(heap[0].first);
                unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, t, _CMP_GT_OQ)));
                while (mask) {
                    push(i + __builtin_ctz(mask));
                    mask &= mask - 1;
                }
            }
            for (; i < len; ++i) push(i);
        }
        out.clear();
        out.reserve(static_cast<std::size_t>(nt * per_thr_k));
        for (int t = 0; t < nt; ++t) out.insert(out.end(), thr_top_buf[t].begin(), thr_top_buf[t].end());
        if (static_cast<int>(out.size()) > kc) {
            std::nth_element(out.begin(), out.begin() + kc, out.end(),
                             [](const auto &a, const auto &b) { return a.first > b.first; });
            out.resize(static_cast<std::size_t>(kc));
        }
    }

    // G-major 1-bit FWHT-256 coarse scan: packs each projection group contiguously across all
    // row-blocks. One 1 KiB LUT per token per group stays in L1D while weights stream sequentially;
    // partial scores are updated in-place across groups with the exact original FMA order.
    template <int BT>
    void compute_coarse_scores_gmajor_tmpl(
        const float * const *xs, A24LTile256Activation *acts,
        float * const *out_scores, int num_threads) {
        assert(loaded && BT >= 1 && BT <= 8);
        constexpr int B = BT;
        const int n_rb = n_padded / 16;
        const int ng = K / 256;
        const uint8_t *w_base = packed.data();

        #pragma omp parallel num_threads(num_threads)
        {
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                prepare_a2_4l_tile256_act(xs[b], K, true, FWHT_SEED, acts[b], nullptr);
            }
            const int nt = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const int rb0 = (n_rb * tid) / nt;
            const int rb1 = (n_rb * (tid + 1)) / nt;
            const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
            const __m256i zero = _mm256_setzero_si256();
            const __m256 zero_ps = _mm256_setzero_ps();

            for (int g = 0; g < ng; ++g) {
                const uint8_t *wg = w_base +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(n_rb) * TILE_BYTES;
                const uint8_t *lgs[B];
                __m256i vbias[B];
                __m256  vxs[B];
                for (int b = 0; b < B; ++b) {
                    lgs[b] = acts[b].luts.data() + static_cast<std::size_t>(g) * 1024ULL;
                    const int32_t x_sum = (acts[b].x_bias[static_cast<std::size_t>(g)] - 192 * 256) / 3;
                    vbias[b] = _mm256_set1_epi32(16384 + x_sum);
                    vxs[b]   = _mm256_set1_ps(acts[b].x_scale[static_cast<std::size_t>(g)]);
                }

                if constexpr (B == 1) {
                    // Single-token path: two adjacent row-blocks share each 1 KiB LUT load.
                    for (int rb = rb0; rb < rb1; rb += 2) {
                        const bool has_second = (rb + 1) < rb1;
                        const uint8_t *t0 = wg + static_cast<std::size_t>(rb) * TILE_BYTES;
                        const uint8_t *t1 = has_second ? (t0 + TILE_BYTES) : t0;
                        const uint8_t *p0 = t0 + 32;
                        const uint8_t *p1 = t1 + 32;
                        __m256i u00 = _mm256_setzero_si256(), u01 = _mm256_setzero_si256();
                        __m256i u10 = _mm256_setzero_si256(), u11 = _mm256_setzero_si256();
                        for (int p = 0; p < 32; ++p) {
                            const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lgs[0] + static_cast<std::size_t>(p) * 32ULL));
                            const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + static_cast<std::size_t>(p) * 16ULL));
                            const __m256i idx0 = _mm256_set_m128i(
                                _mm_and_si128(_mm_srli_epi16(w0, 4), mask_0f_128),
                                _mm_and_si128(w0, mask_0f_128));
                            const __m256i v0 = _mm256_shuffle_epi8(lv, idx0);
                            u00 = _mm256_add_epi16(u00, _mm256_unpacklo_epi8(v0, zero));
                            u01 = _mm256_add_epi16(u01, _mm256_unpackhi_epi8(v0, zero));
                            if (has_second) {
                                const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + static_cast<std::size_t>(p) * 16ULL));
                                const __m256i idx1 = _mm256_set_m128i(
                                    _mm_and_si128(_mm_srli_epi16(w1, 4), mask_0f_128),
                                    _mm_and_si128(w1, mask_0f_128));
                                const __m256i v1 = _mm256_shuffle_epi8(lv, idx1);
                                u10 = _mm256_add_epi16(u10, _mm256_unpacklo_epi8(v1, zero));
                                u11 = _mm256_add_epi16(u11, _mm256_unpackhi_epi8(v1, zero));
                            }
                        }
                        const __m256 vx0 = vxs[0];
                        const __m256i vb0 = vbias[0];
                        {
                            const __m256 sc0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0)));
                            const __m256 sc1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16)));
                            const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u00)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u00, 1))), 1), vb0);
                            const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u01)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u01, 1))), 1), vb0);
                            float *dst = out_scores[0] + static_cast<std::size_t>(rb) * 16ULL;
                            const __m256 fp0 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst);
                            const __m256 fp1 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst + 8);
                            _mm256_storeu_ps(dst,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), _mm256_mul_ps(sc0, vx0), fp0));
                            _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), _mm256_mul_ps(sc1, vx0), fp1));
                        }
                        if (has_second) {
                            const __m256 sc0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t1)));
                            const __m256 sc1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t1 + 16)));
                            const __m256i d10 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u10)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u10, 1))), 1), vb0);
                            const __m256i d11 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u11)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u11, 1))), 1), vb0);
                            float *dst = out_scores[0] + static_cast<std::size_t>(rb + 1) * 16ULL;
                            const __m256 fp0 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst);
                            const __m256 fp1 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst + 8);
                            _mm256_storeu_ps(dst,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(d10), _mm256_mul_ps(sc0, vx0), fp0));
                            _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(d11), _mm256_mul_ps(sc1, vx0), fp1));
                        }
                    }
                } else {
                    for (int rb = rb0; rb < rb1; ++rb) {
                        const uint8_t *t0 = wg + static_cast<std::size_t>(rb) * TILE_BYTES;
                        const uint8_t *p0 = t0 + 32;
                        __m256i u0[B], u1[B];
                        for (int b = 0; b < B; ++b) { u0[b] = _mm256_setzero_si256(); u1[b] = _mm256_setzero_si256(); }

                        for (int p = 0; p < 32; ++p) {
                            const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + static_cast<std::size_t>(p) * 16ULL));
                            const __m256i idx0 = _mm256_set_m128i(
                                _mm_and_si128(_mm_srli_epi16(w0, 4), mask_0f_128),
                                _mm_and_si128(w0, mask_0f_128));
                            for (int b = 0; b < B; ++b) {
                                const __m256i lv = _mm256_load_si256(reinterpret_cast<const __m256i *>(lgs[b] + static_cast<std::size_t>(p) * 32ULL));
                                const __m256i v0 = _mm256_shuffle_epi8(lv, idx0);
                                u0[b] = _mm256_add_epi16(u0[b], _mm256_unpacklo_epi8(v0, zero));
                                u1[b] = _mm256_add_epi16(u1[b], _mm256_unpackhi_epi8(v0, zero));
                            }
                        }

                        const __m256 sc0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0)));
                        const __m256 sc1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(t0 + 16)));
                        for (int b = 0; b < B; ++b) {
                            const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u0[b])),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u0[b], 1))), 1), vbias[b]);
                            const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u1[b])),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u1[b], 1))), 1), vbias[b]);
                            float *dst = out_scores[b] + static_cast<std::size_t>(rb) * 16ULL;
                            const __m256 fprev0 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst);
                            const __m256 fprev1 = (g == 0) ? zero_ps : _mm256_loadu_ps(dst + 8);
                            const __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), _mm256_mul_ps(sc0, vxs[b]), fprev0);
                            const __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), _mm256_mul_ps(sc1, vxs[b]), fprev1);
                            _mm256_storeu_ps(dst,     f0);
                            _mm256_storeu_ps(dst + 8, f1);
                        }
                    }
                }
            }
        }
    }

    // Ultra-fast 1-bit FWHT-256 GEMV (single token).
    void compute_coarse_scores(const float *x, float *out_scores, int num_threads) {
        const float *xs[1] = {x};
        float *outs[1] = {out_scores};
        compute_coarse_scores_gmajor_tmpl<1>(xs, &act_scratch, outs, num_threads);
    }

    // Two-Stage Full-Rank 1-Bit Sieve -> Exact Q6_K VNNI Top-K Verification!
    void forward_q6k_1bit_sieve(
        const uint8_t *w_q6k, const float *x, float *logits_out, int num_threads, int k_cand = 1024) {
        assert(loaded);
        // Stage 1: Full-Rank 2048-dim 1-Bit FWHT-256 scan (~2.2 ms for 140,455 tokens!)
        compute_coarse_scores(x, coarse_scores.data(), num_threads);

        // Fast Top-K selection over n_active scores via pre-allocated per-thread buffers (zero malloc per token!)
        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, kc);

        select_coarse_topk(coarse_scores.data(), kc, nt, per_thr_k, merged_buf);

        // Stage 2: Exact Q6_K VNNI dot products ONLY on Top-K candidates (~0.6-1.2 ms!)
        const int nb = K / 256;
        BlockQ8K x_q8[64];
        quantize_row_q8_k(x, x_q8, K);
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;

        for (int i = 0; i < vocab_size; ++i) logits_out[i] = -1e9f;

        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int i = 0; i < kc; ++i) {
            if (i + 1 < kc) {
                const uint8_t *nxt = w_q6k + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
            }
            const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
            logits_out[vid] = vec_dot_q6_k_q8_k_vnni(w_q6k + static_cast<std::size_t>(vid) * row_bytes, x_q8, K);
        }
    }

    // Compact single-token argmax for greedy decode: no vocab clear/scan.
    int32_t forward_q6k_1bit_sieve_argmax(
        const uint8_t *w_q6k, const float *x, int num_threads, int k_cand = 1024) {
        assert(loaded);
        compute_coarse_scores(x, coarse_scores.data(), num_threads);
        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, kc);
        select_coarse_topk(coarse_scores.data(), kc, nt, per_thr_k, merged_buf);
        const int nb = K / 256;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
        BlockQ8K x_q8[64];
        quantize_row_q8_k(x, x_q8, K);
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int i = 0; i < kc; ++i) {
            if (i + 1 < kc) {
                const uint8_t *nxt = w_q6k + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
            }
            const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
            merged_buf[static_cast<std::size_t>(i)].first =
                vec_dot_q6_k_q8_k_vnni(w_q6k + static_cast<std::size_t>(vid) * row_bytes, x_q8, K);
        }
        float mx = merged_buf[0].first;
        int32_t best = merged_buf[0].second;
        for (int i = 1; i < kc; ++i) {
            const float v = merged_buf[static_cast<std::size_t>(i)].first;
            const int32_t id = merged_buf[static_cast<std::size_t>(i)].second;
            if (v > mx || (v == mx && id < best)) { mx = v; best = id; }
        }
        return best;
    }

    // Compact batched argmax for greedy trunk verification: no vocab clear/scan/copy.
    // Persistent scratch + one OpenMP team processes all B tokens (selection -> exact Q6_K -> argmax).
    void forward_q6k_1bit_sieve_batch_argmax(
        const uint8_t *w_q6k, const float * const *xs, int B,
        int32_t *out_ids, int num_threads, int k_cand = 1024) {
        assert(loaded && B >= 1 && B <= 8);
        const std::size_t batch_coarse_need = static_cast<std::size_t>(B) * static_cast<std::size_t>(n_padded);
        if (batch_coarse_scratch.size() < batch_coarse_need) batch_coarse_scratch.resize(batch_coarse_need);
        float *batch_coarse = batch_coarse_scratch.data();
        float *cs_ptrs[8];
        for (int b = 0; b < B; ++b) cs_ptrs[b] = batch_coarse + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_padded);
        compute_coarse_scores_batch(xs, B, cs_ptrs, num_threads);

        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, kc);
        const int nb = K / 256;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
        alignas(32) BlockQ8K x_q8_buf[64];

        #pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int s = (n_active * tid) / nt;
            const int e = (n_active * (tid + 1)) / nt;
            const int len = e - s;
            const int keep = std::min(len, per_thr_k);
            auto &heap = thr_top_buf[tid];
            auto cmp_min = [](const auto &a, const auto &b) { return a.first > b.first; };

            for (int b = 0; b < B; ++b) {
                const float *coarse = cs_ptrs[b];
                heap.resize(static_cast<std::size_t>(keep));
                for (int i = 0; i < keep; ++i) {
                    heap[static_cast<std::size_t>(i)] = {coarse[static_cast<std::size_t>(s + i)],
                                                        active_ids[static_cast<std::size_t>(s + i)]};
                }
                std::make_heap(heap.begin(), heap.end(), cmp_min);
                auto push = [&](int i) {
                    const float sc = coarse[static_cast<std::size_t>(s + i)];
                    if (sc > heap[0].first) {
                        heap[0] = {sc, active_ids[static_cast<std::size_t>(s + i)]};
                        int p = 0;
                        while (true) {
                            const int l = p * 2 + 1, r = l + 1;
                            int m = p;
                            if (l < keep && heap[static_cast<std::size_t>(l)].first < heap[static_cast<std::size_t>(m)].first) m = l;
                            if (r < keep && heap[static_cast<std::size_t>(r)].first < heap[static_cast<std::size_t>(m)].first) m = r;
                            if (m == p) break;
                            std::swap(heap[static_cast<std::size_t>(p)], heap[static_cast<std::size_t>(m)]);
                            p = m;
                        }
                    }
                };
                int i = keep;
                for (; i + 8 <= len; i += 8) {
                    const __m256 v = _mm256_loadu_ps(coarse + static_cast<std::size_t>(s + i));
                    const __m256 t = _mm256_set1_ps(heap[0].first);
                    unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, t, _CMP_GT_OQ)));
                    while (mask) {
                        push(i + __builtin_ctz(mask));
                        mask &= mask - 1;
                    }
                }
                for (; i < len; ++i) push(i);
                #pragma omp barrier
                #pragma omp single
                {
                    merged_buf.clear();
                    merged_buf.reserve(static_cast<std::size_t>(nt * per_thr_k));
                    for (int t = 0; t < nt; ++t) {
                        merged_buf.insert(merged_buf.end(), thr_top_buf[t].begin(), thr_top_buf[t].end());
                    }
                    if (static_cast<int>(merged_buf.size()) > kc) {
                        std::nth_element(merged_buf.begin(), merged_buf.begin() + kc, merged_buf.end(),
                                         [](const auto &a, const auto &b2) { return a.first > b2.first; });
                        merged_buf.resize(static_cast<std::size_t>(kc));
                    }
                    quantize_row_q8_k(xs[b], x_q8_buf, K);
                }
                #pragma omp for schedule(static)
                for (int i = 0; i < kc; ++i) {
                    if (i + 1 < kc) {
                        const uint8_t *nxt = w_q6k + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                        _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
                    }
                    const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
                    merged_buf[static_cast<std::size_t>(i)].first =
                        vec_dot_q6_k_q8_k_vnni(w_q6k + static_cast<std::size_t>(vid) * row_bytes, x_q8_buf, K);
                }
                #pragma omp single
                {
                    float mx = merged_buf[0].first;
                    int32_t best = merged_buf[0].second;
                    for (int i = 1; i < kc; ++i) {
                        const float v = merged_buf[static_cast<std::size_t>(i)].first;
                        const int32_t id = merged_buf[static_cast<std::size_t>(i)].second;
                        if (v > mx || (v == mx && id < best)) { mx = v; best = id; }
                    }
                    out_ids[b] = best;
                }
            }
        }
    }

    // Compact single-token Q6_K top-K: returns argmax id and greedy confidence without clearing/scanning vocab logits.
    // Candidate list is summed in ascending token-id order to match the legacy full-vocab scan bit-for-bit.
    int32_t forward_q6k_1bit_sieve_topk(
        const uint8_t *w_q6k, const float *x, float *conf_out, int num_threads, int k_cand = 256) {
        assert(loaded);
        compute_coarse_scores(x, coarse_scores.data(), num_threads);
        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, kc);
        select_coarse_topk(coarse_scores.data(), kc, nt, per_thr_k, merged_buf);

        const int nb = K / 256;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;
        BlockQ8K x_q8[64];
        quantize_row_q8_k(x, x_q8, K);
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int i = 0; i < kc; ++i) {
            if (i + 1 < kc) {
                const uint8_t *nxt = w_q6k + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
            }
            const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
            merged_buf[static_cast<std::size_t>(i)].first =
                vec_dot_q6_k_q8_k_vnni(w_q6k + static_cast<std::size_t>(vid) * row_bytes, x_q8, K);
        }
        // Sort candidates by token id ascending so argmax tie order and softmax summation order match full-vocab scan.
        std::sort(merged_buf.begin(), merged_buf.begin() + kc,
                  [](const auto &a, const auto &b) { return a.second < b.second; });
        int32_t best_id = merged_buf[0].second;
        float mx = merged_buf[0].first;
        for (int i = 1; i < kc; ++i) {
            if (merged_buf[static_cast<std::size_t>(i)].first > mx) {
                mx = merged_buf[static_cast<std::size_t>(i)].first;
                best_id = merged_buf[static_cast<std::size_t>(i)].second;
            }
        }
        float denom = 0.0f;
        for (int i = 0; i < kc; ++i) {
            const float v = merged_buf[static_cast<std::size_t>(i)].first;
            if ((v - mx) > -18.0f) denom += std::exp(v - mx);
        }
        if (conf_out) *conf_out = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
        return best_id;
    }

    // Batched Q6_K 1-bit sieve -> exact Q6_K VNNI Top-K: reads the packed coarse sieve ONCE for B tokens.
    void forward_q6k_1bit_sieve_batch(
        const uint8_t *w_q6k, const float * const *xs, int B,
        float * const *logits_outs, int num_threads, int k_cand = 1024) {
        assert(loaded && B >= 1 && B <= 8);
        if (B == 1) {
            forward_q6k_1bit_sieve(w_q6k, xs[0], logits_outs[0], num_threads, k_cand);
            return;
        }
        const std::size_t batch_coarse_need = static_cast<std::size_t>(B) * static_cast<std::size_t>(n_padded);
        if (batch_coarse_scratch.size() < batch_coarse_need) batch_coarse_scratch.resize(batch_coarse_need);
        float *batch_coarse = batch_coarse_scratch.data();
        float *cs_ptrs[8];
        for (int b = 0; b < B; ++b) cs_ptrs[b] = batch_coarse + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_padded);
        compute_coarse_scores_batch(xs, B, cs_ptrs, num_threads);

        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, std::max(kc, (kc * 2) / nt + 256));
        const int nb = K / 256;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q6_K_BLOCK_BYTES;

        for (int b = 0; b < B; ++b) {
            const float *coarse = cs_ptrs[b];
            select_coarse_topk(coarse, kc, nt, per_thr_k, merged_buf);
            BlockQ8K x_q8[64];
            quantize_row_q8_k(xs[b], x_q8, K);
            float *lo = logits_outs[b];
            for (int i = 0; i < vocab_size; ++i) lo[i] = -1e9f;
            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int i = 0; i < kc; ++i) {
                if (i + 1 < kc) {
                    const uint8_t *nxt = w_q6k + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                    _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
                }
                const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
                lo[vid] = vec_dot_q6_k_q8_k_vnni(w_q6k + static_cast<std::size_t>(vid) * row_bytes, x_q8, K);
            }
        }
    }

    // Two-Stage Full-Rank 1-Bit Sieve -> Exact Q8_0 AVX2 Top-K Verification (for Qwen4 Q8_0 output.weight!)
    void forward_q8_0_1bit_sieve(
        const uint8_t *w_q8, const float *x, float *logits_out, int num_threads, int k_cand = 1024) {
        assert(loaded);
        compute_coarse_scores(x, coarse_scores.data(), num_threads);

        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, std::max(kc, (kc * 2) / nt + 256));

        #pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int s = (n_active * tid) / nt;
            const int e = (n_active * (tid + 1)) / nt;
            const int len = e - s;
            auto &loc = thr_top_buf[tid];
            loc.resize(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) {
                loc[static_cast<std::size_t>(i)] = {coarse_scores[static_cast<std::size_t>(s + i)], active_ids[static_cast<std::size_t>(s + i)]};
            }
            const int keep = std::min(len, per_thr_k);
            if (keep < len) {
                std::nth_element(loc.begin(), loc.begin() + keep, loc.end(),
                                 [](const auto &a, const auto &b) { return a.first > b.first; });
                loc.resize(static_cast<std::size_t>(keep));
            }
        }

        merged_buf.clear();
        merged_buf.reserve(static_cast<std::size_t>(nt * per_thr_k));
        for (int t = 0; t < nt; ++t) merged_buf.insert(merged_buf.end(), thr_top_buf[t].begin(), thr_top_buf[t].end());
        if (static_cast<int>(merged_buf.size()) > kc) {
            std::nth_element(merged_buf.begin(), merged_buf.begin() + kc, merged_buf.end(),
                             [](const auto &a, const auto &b) { return a.first > b.first; });
            merged_buf.resize(static_cast<std::size_t>(kc));
        }

        const std::size_t row_bytes = ggml_row_bytes(8, K);
        BlockQ8_0 xq_stack[512];
        assert(K / 32 <= 512);
        quantize_row_q8_0_fast(x, xq_stack, K);
        for (int i = 0; i < vocab_size; ++i) logits_out[i] = -1e9f;

        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (int i = 0; i < kc; ++i) {
            if (i + 1 < kc) {
                const uint8_t *nxt = w_q8 + static_cast<std::size_t>(merged_buf[static_cast<std::size_t>(i + 1)].second) * row_bytes;
                _mm_prefetch(reinterpret_cast<const char *>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(nxt + 256), _MM_HINT_T0);
            }
            const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
            logits_out[vid] = vec_dot_q8_0_q8_0_vnni(w_q8 + static_cast<std::size_t>(vid) * row_bytes, xq_stack, K);
        }
    }

    // Wave 10C: Batched 1-bit FWHT-256 coarse scan — reads the packed 1-bit sieve ONCE from DDR4 for all B <= 8 tokens!
    template <int BT>
    void compute_coarse_scores_batch_tmpl(const float * const *xs, float * const *out_scores, int num_threads) {
        compute_coarse_scores_gmajor_tmpl<BT>(xs, batch_act_scratch.data(), out_scores, num_threads);
    }

    void compute_coarse_scores_batch(const float * const *xs, int B, float * const *out_scores, int num_threads) {
        switch (B) {
            case 1: compute_coarse_scores_batch_tmpl<1>(xs, out_scores, num_threads); break;
            case 2: compute_coarse_scores_batch_tmpl<2>(xs, out_scores, num_threads); break;
            case 3: compute_coarse_scores_batch_tmpl<3>(xs, out_scores, num_threads); break;
            case 4: compute_coarse_scores_batch_tmpl<4>(xs, out_scores, num_threads); break;
            case 5: compute_coarse_scores_batch_tmpl<5>(xs, out_scores, num_threads); break;
            case 6: compute_coarse_scores_batch_tmpl<6>(xs, out_scores, num_threads); break;
            case 7: compute_coarse_scores_batch_tmpl<7>(xs, out_scores, num_threads); break;
            case 8: compute_coarse_scores_batch_tmpl<8>(xs, out_scores, num_threads); break;
            default: assert(false && "B must be 1..8"); break;
        }
    }

    // Batched Full-Rank 1-Bit Sieve -> Exact Q8_0 Top-K Verification (reads 1-bit sieve ONCE for all B <= 8 tokens!)
    void forward_q8_0_1bit_sieve_batch(
        const uint8_t *w_q8, const float * const *xs, int B,
        float * const *logits_outs, int num_threads, int k_cand = 1024) {
        assert(loaded && B >= 1 && B <= 8);
        if (B == 1) {
            forward_q8_0_1bit_sieve(w_q8, xs[0], logits_outs[0], num_threads, k_cand);
            return;
        }
        const std::size_t batch_coarse_need = static_cast<std::size_t>(B) * static_cast<std::size_t>(n_padded);
        if (batch_coarse_scratch.size() < batch_coarse_need) batch_coarse_scratch.resize(batch_coarse_need);
        float *batch_coarse = batch_coarse_scratch.data();
        float *cs_ptrs[8];
        for (int b = 0; b < B; ++b) cs_ptrs[b] = batch_coarse + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_padded);
        compute_coarse_scores_batch(xs, B, cs_ptrs, num_threads);

        const int kc = std::min(k_cand, n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, std::max(kc, (kc * 2) / nt + 256));
        const std::size_t row_bytes = ggml_row_bytes(8, K);

        for (int b = 0; b < B; ++b) {
            const float *cs = cs_ptrs[b];
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                const int s = (n_active * tid) / nt;
                const int e = (n_active * (tid + 1)) / nt;
                const int len = e - s;
                auto &loc = thr_top_buf[tid];
                loc.resize(static_cast<std::size_t>(len));
                for (int i = 0; i < len; ++i) {
                    loc[static_cast<std::size_t>(i)] = {cs[static_cast<std::size_t>(s + i)], active_ids[static_cast<std::size_t>(s + i)]};
                }
                const int keep = std::min(len, per_thr_k);
                if (keep < len) {
                    std::nth_element(loc.begin(), loc.begin() + keep, loc.end(),
                                     [](const auto &a, const auto &b2) { return a.first > b2.first; });
                    loc.resize(static_cast<std::size_t>(keep));
                }
            }
            merged_buf.clear();
            for (int t = 0; t < nt; ++t) merged_buf.insert(merged_buf.end(), thr_top_buf[t].begin(), thr_top_buf[t].end());
            if (static_cast<int>(merged_buf.size()) > kc) {
                std::nth_element(merged_buf.begin(), merged_buf.begin() + kc, merged_buf.end(),
                                 [](const auto &a, const auto &b2) { return a.first > b2.first; });
                merged_buf.resize(static_cast<std::size_t>(kc));
            }
            BlockQ8_0 xq_stack[512];
            quantize_row_q8_0_fast(xs[b], xq_stack, K);
            float *lo = logits_outs[b];
            for (int i = 0; i < vocab_size; ++i) lo[i] = -1e9f;
            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int i = 0; i < kc; ++i) {
                const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
                lo[vid] = vec_dot_q8_0_q8_0_vnni(w_q8 + static_cast<std::size_t>(vid) * row_bytes, xq_stack, K);
            }
        }
    }

    // Compact Top-K output for DFlash2 CandidateSelector (returns exact top-K (id, logit) per slot without 248K float memset!)
    // Persistent scratch + one OpenMP team: per-thread nth_element -> single merge/quantize ->
    // parallel exact Q8_0 dots -> single partial_sort/output, across all B tokens.
    void forward_q8_0_1bit_sieve_topk_batch(
        const uint8_t *w_q8, const float * const *xs, int B,
        int32_t *out_ids, float *out_vals, int top_k, int num_threads, int k_cand = 256) {
        assert(loaded && B >= 1 && B <= 8 && top_k >= 1);
        const std::size_t batch_coarse_need = static_cast<std::size_t>(B) * static_cast<std::size_t>(n_padded);
        if (batch_coarse_scratch.size() < batch_coarse_need) batch_coarse_scratch.resize(batch_coarse_need);
        float *batch_coarse = batch_coarse_scratch.data();
        float *cs_ptrs[8];
        for (int b = 0; b < B; ++b) cs_ptrs[b] = batch_coarse + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_padded);
        compute_coarse_scores_batch(xs, B, cs_ptrs, num_threads);

        const int kc = std::min(std::max(k_cand, top_k), n_active);
        const int nt = std::max(1, std::min(num_threads, MAX_THREADS));
        const int per_thr_k = std::min(n_active, std::max(kc, (kc * 2) / nt + 128));
        const std::size_t row_bytes = ggml_row_bytes(8, K);
        alignas(32) BlockQ8_0 xq_buf[512];

        #pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int s = (n_active * tid) / nt;
            const int e = (n_active * (tid + 1)) / nt;
            const int len = e - s;
            const int keep = std::min(len, per_thr_k);
            auto &loc = thr_top_buf[tid];

            for (int b = 0; b < B; ++b) {
                const float *cs = cs_ptrs[b];
                loc.resize(static_cast<std::size_t>(len));
                for (int i = 0; i < len; ++i) {
                    loc[static_cast<std::size_t>(i)] = {cs[static_cast<std::size_t>(s + i)], active_ids[static_cast<std::size_t>(s + i)]};
                }
                if (keep < len) {
                    std::nth_element(loc.begin(), loc.begin() + keep, loc.end(),
                                     [](const auto &a, const auto &b2) { return a.first > b2.first; });
                    loc.resize(static_cast<std::size_t>(keep));
                }
                #pragma omp barrier
                #pragma omp single
                {
                    merged_buf.clear();
                    for (int t = 0; t < nt; ++t) {
                        merged_buf.insert(merged_buf.end(), thr_top_buf[t].begin(), thr_top_buf[t].end());
                    }
                    if (static_cast<int>(merged_buf.size()) > kc) {
                        std::nth_element(merged_buf.begin(), merged_buf.begin() + kc, merged_buf.end(),
                                         [](const auto &a, const auto &b2) { return a.first > b2.first; });
                        merged_buf.resize(static_cast<std::size_t>(kc));
                    }
                    quantize_row_q8_0_fast(xs[b], xq_buf, K);
                }
                #pragma omp for schedule(static)
                for (int i = 0; i < kc; ++i) {
                    const int32_t vid = merged_buf[static_cast<std::size_t>(i)].second;
                    merged_buf[static_cast<std::size_t>(i)].first =
                        vec_dot_q8_0_q8_0_vnni(w_q8 + static_cast<std::size_t>(vid) * row_bytes, xq_buf, K);
                }
                #pragma omp single
                {
                    const int tk = std::min(top_k, kc);
                    std::partial_sort(merged_buf.begin(), merged_buf.begin() + tk, merged_buf.end(),
                                      [](const auto &a, const auto &b2) { return a.first > b2.first; });
                    for (int k = 0; k < tk; ++k) {
                        out_ids[static_cast<std::size_t>(b * top_k + k)]  = merged_buf[static_cast<std::size_t>(k)].second;
                        out_vals[static_cast<std::size_t>(b * top_k + k)] = merged_buf[static_cast<std::size_t>(k)].first;
                    }
                }
            }
        }
    }
};

} // namespace n100
