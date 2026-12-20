#pragma once
// Full End-to-End Qwen4-35B-A3B (qwen4exp, ~57B total: 35B MoE + 20.5B Engram) Runtime for Intel N100!
//   - 40 Trunk Layers: 10 x (3x Gated DeltaNet [32V/16QK d=128, sigmoid output gate] + 1x QSA [16Q/2KV d=256])
//   - 4-Branch Hyper-Connections (hc=4, low_rank=256): down/up packed in A2-8L, 4-row scalar inject in exact Q8_0
//   - Layer 1 Engram / PLE (20.5B N-gram table): Zero-RAM async io_uring + O_DIRECT prefetch overlapped with Layer 0!
//   - 256 MoE Experts (8 routed + 1 shared): HYBRID_25B (920 KiB/expert) + 2Q-LRU Hot RAM + io_uring O_DIRECT Cold NVMe
//   - lm_head (248,320 x 2048 Q8_0): Full-Rank 1-Bit FWHT-256 Sieve (36.4 MiB) -> Exact Q8_0 Top-4096 (~3.5 ms/tok!)

#include "igpu_a2_prefill.hpp"
#include "lm_head_1bit_sieve.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_scale_probe.hpp"
#include "qwen4_prefill_profiler.hpp"
#include "qwen4_suffix_spec.hpp"
#include "qwen4_moe_cache.hpp"
#include "qwen4_mtp.hpp"
#include "user_engram_delta.hpp"
#include "user_engram_surprise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <immintrin.h>
#include <memory>
#include <omp.h>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace n100 {

enum class Qwen4RunMode { NATIVE_GGUF, SSD_CACHE };

struct Qwen4PrefillPipeline {
    std::mutex cv_mu;
    std::condition_variable cv;
    int done_layers_a = 0;
    int state_layers_a = 0; // chunk A attention state ready for layer l (early signal before MoE)
    std::exception_ptr error;
    std::mutex gpu_mu;
    std::mutex moe_mu;
};

struct Qwen4StepStats {
    double total_ms = 0.0;
    double dense_ms = 0.0;
    double dense_prep_ms = 0.0;
    double dense_gemm_ms = 0.0;
    double dense_dn_conv_ms = 0.0;
    double dense_dn_rec_ms = 0.0;
    double dense_qsa_ms = 0.0;
    double hc_ms = 0.0;
    double ple_ms = 0.0;
    double moe_cpu_ms = 0.0;
    double io_wait_ms = 0.0;
    double lm_head_ms = 0.0;
    int hot_expert_hits = 0;
    int cold_expert_reads = 0;
    int active_experts = 0;
    int user_engram_hits = 0;
    int user_engram_tries = 0;
    double user_engram_io_ms = 0.0;
    double sum_engram_alpha = 0.0;
    int engram_alpha_cnt = 0;
    int engram_pruned_cold = 0;
    int engram_pruned_hot = 0;
};

struct Qwen4LayerRefs {
    bool is_full_attn = false;
    bool is_ple = false;

    // 4-Branch Hyper-Connections (pinned exact Q8_0 in RAM -> 100% lossless & faster than A2-8L!)
    std::vector<float>   hc_attn_norm;           // [8192] F32
    std::vector<float>   hc_ffn_norm;            // [8192] F32
    std::vector<uint8_t> hc_attn_inject_q8;      // [4 x 8192] Q8_0 = 34.8 KiB
    std::vector<uint8_t> hc_ffn_inject_q8;       // [4 x 8192] Q8_0 = 34.8 KiB
    std::vector<uint8_t> hc_attn_down_inj_ram;   // [260 x 8192] Q8_0 = 2.16 MiB
    std::vector<uint8_t> hc_attn_up_ram;         // [8192 x 256] Q8_0 = 2.13 MiB
    std::vector<uint8_t> hc_ffn_down_inj_ram;    // [260 x 8192] Q8_0 = 2.16 MiB
    std::vector<uint8_t> hc_ffn_up_ram;          // [8192 x 256] Q8_0 = 2.13 MiB

    // Native GGUF pointers (used in NATIVE_GGUF & cache building)
    const uint8_t *hc_attn_down_inj = nullptr; uint32_t t_hc_adi = 0;
    const uint8_t *hc_attn_up       = nullptr; uint32_t t_hc_au  = 0;
    const uint8_t *hc_ffn_down_inj  = nullptr; uint32_t t_hc_fdi = 0;
    const uint8_t *hc_ffn_up        = nullptr; uint32_t t_hc_fu  = 0;

    // DeltaNet (30 layers)
    const uint8_t *attn_qkv_gate = nullptr; uint32_t t_qkv_gate = 0;
    const uint8_t *ssm_ba        = nullptr; uint32_t t_ssm_ba   = 0;
    const uint8_t *ssm_out       = nullptr; uint32_t t_ssm_out  = 0;
    std::vector<float> ssm_conv1d, ssm_conv1d_t, ssm_a, ssm_dt_bias, ssm_norm;
    std::vector<uint8_t> ssm_ba_ram;

    // QSA Attention (10 layers)
    const uint8_t *attn_q = nullptr; uint32_t t_q = 0;
    const uint8_t *attn_k = nullptr; uint32_t t_k = 0;
    const uint8_t *attn_v = nullptr; uint32_t t_v = 0;
    const uint8_t *attn_o = nullptr; uint32_t t_o = 0;
    std::vector<float> attn_q_norm, attn_k_norm;
    std::vector<float> idx_q_norm, idx_k_norm;
    std::vector<uint8_t> idx_q_proj_ram, idx_k_proj_ram;
    uint32_t t_idx_q = 0, t_idx_k = 0;

    // Layer 1 PLE / Engram projections (small, pinned in RAM for razor-sharp Engram gating!)
    std::vector<uint8_t> ple_key_ram, ple_value_ram;
    uint32_t t_ple_key = 0, t_ple_value = 0;
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE Router + Shared Expert + Native Routed Pointers
    std::vector<uint8_t> router_q8; // [256 x 2048] Q8_0 (quantized from F32 at load for 4x speed!)
    std::vector<float>   shexp_gate_w;
    const uint8_t *sh_g = nullptr; uint32_t t_sh_g = 0;
    const uint8_t *sh_u = nullptr; uint32_t t_sh_u = 0;
    const uint8_t *sh_d = nullptr; uint32_t t_sh_d = 0;
    const uint8_t *exps_g = nullptr; uint32_t t_exps_g = 0; std::size_t exp_g_stride = 0;
    const uint8_t *exps_u = nullptr; uint32_t t_exps_u = 0; std::size_t exp_u_stride = 0;
    const uint8_t *exps_d = nullptr; uint32_t t_exps_d = 0; std::size_t exp_d_stride = 0;

    // Cache A2-8L Dense + HC pointers (pointing into pinned dense_ram)
    const uint8_t *c_attn_q = nullptr, *c_attn_k = nullptr, *c_attn_v = nullptr, *c_attn_o = nullptr;
    const uint8_t *c_attn_qkv = nullptr, *c_attn_gate = nullptr, *c_ssm_out = nullptr;
    const uint8_t *c_sh_g = nullptr, *c_sh_u = nullptr, *c_sh_d = nullptr;
    const uint8_t *c_hc_attn_down = nullptr, *c_hc_attn_up = nullptr;
    const uint8_t *c_hc_ffn_down  = nullptr, *c_hc_ffn_up  = nullptr;

    // 2Q-LRU Hot RAM Expert Slot Tracking + Persistent Core Pinning
    std::array<int16_t, 256> exp_to_rank{};
    std::array<int16_t, 256> exp_to_slot{};
    std::array<uint16_t, 256> slot_to_exp{};
    std::array<uint32_t, 256> slot_last_used{};
    std::array<uint16_t, 256> slot_hits{};
    std::array<uint8_t, 256>  slot_pinned{};
    std::array<uint32_t, 256> exp_profile_hits{};
    uint32_t lru_clock = 0;
};

struct Qwen4MoeRuntime {
    static constexpr int N_LAYERS = 40;
    static constexpr int D_MODEL = 2048;
    static constexpr int HC_MULT = 4;
    static constexpr int HC_DIM  = D_MODEL * HC_MULT; // 8192
    static constexpr int HC_LR   = 256;
    static constexpr int N_EXPERTS = 256;
    static constexpr int TOP_K = 8;
    static constexpr int MOE_INTER = 512;
    static constexpr int DN_V_HEADS = 32;
    static constexpr int DN_QK_HEADS = 16;
    static constexpr int DN_HDIM = 128;
    static constexpr int GQA_Q_HEADS = 16;
    static constexpr int GQA_KV_HEADS = 2;
    static constexpr int GQA_HDIM = 256;
    static constexpr int ROPE_DIM = 64;
    static constexpr int QSA_KPOOL = 4;
    static_assert(QSA_KPOOL <= 8, "idx_k_raw is an 8-slot ring: pooling window must fit in it");
    static constexpr int QSA_TOP_K = 2048;
    static constexpr int QSA_IDX_H = 4;
    static constexpr int QSA_IDX_DIM = 128;
    static constexpr int MAX_THREADS = 8; // online host threads supported by per-thread scratch (4 P-cores x SMT2)
    static constexpr int COLD_WAVE = 48;  // async O_DIRECT cold-expert window (hidden under shared+hot CPU compute)

    const GgufModelFile *gguf_ptr = nullptr;
    Qwen4RunMode mode = Qwen4RunMode::NATIVE_GGUF;
    int num_threads = 3;
    int max_seq_len = 2048;
    int vocab_size = 248320;
    int hot_experts_per_layer = 144;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    // Model-wide pinned weights
    uint32_t tok_embd_type = 13; // Q5_K in Unsloth UD-Q4_K_M
    const uint8_t *tok_embd_ptr = nullptr;
    uint32_t output_type = 8;    // Q8_0 in Unsloth UD-Q4_K_M
    AlignedBuffer<uint8_t> output_ram; // pinned output.weight (515 MiB Q8_0)
    std::vector<float>   hc_head_norm; // [8192] F32
    std::vector<uint8_t> hc_head_down_ram, hc_head_up_ram;
    uint32_t t_hc_hd = 8, t_hc_hu = 8;

    std::vector<Qwen4LayerRefs> layers;
    Qwen4PleConfig ple_cfg{};
    Qwen4EngramIoReader engram_io;
    bool engram_enabled = false;
    UserEngramIoReader user_engram_io;
    bool user_engram_enabled = false;
    UserEngramBuilder *active_ingest_builder = nullptr;
    int ingest_skip_prefix = 0;
    bool ingest_stop_after_ple = false;

    // Hybrid #2 (NAEE + CASE): Engram-Gated MoE Expert Pruning (0 MiB RAM, opt-in via --engram-prune)
    bool  engram_prune = false;
    float engram_prune_alpha = 0.025f;
    float engram_prune_cold_ratio = 0.45f;
    float engram_prune_hot_ratio  = 0.25f;
    int   engram_prune_min_k = 4;
    std::vector<float> ep_alpha_samples;
    std::vector<float> ep_w7_ratio_samples;

    bool enable_user_engram(const std::string &path, float max_gate = 0.30f, std::string *err_out = nullptr) {
        user_engram_io.max_gate = std::clamp(max_gate, 0.0f, 0.30f);
        user_engram_enabled = user_engram_io.open_delta(path, err_out);
        return user_engram_enabled;
    }

    void disable_user_engram() {
        user_engram_io.close_reader();
        user_engram_enabled = false;
    }

    static float compute_engram_surprise(const float *ctx_vec, const float *ple_vec, int dim) noexcept {
        double dot = 0.0, nc = 0.0, np = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double c = static_cast<double>(ctx_vec[d]);
            const double p = static_cast<double>(ple_vec[d]);
            dot += c * p;
            nc += c * c;
            np += p * p;
        }
        if (nc < 1e-12 || np < 1e-12) return 0.5f;
        const double cos_sim = dot / std::sqrt(nc * np);
        return std::clamp(static_cast<float>(0.5 * (1.0 - cos_sim)), 0.05f, 1.0f);
    }

    // Cache, 1-Bit Sieve, & Pinned Hot RAM
    Qwen4SsdCache cache;
    FullRank1BitLmSieve lm_1bit_sieve;
    FullRank1BitLmSieve lm_1bit_sieve_draft; // Wave 9.2 FR-Spec compact draft sieve (~36K-48K tokens, ~10-12 MiB)
    bool use_1bit_lm_head = true;
    bool use_fr_spec_draft = true;
    bool use_latin_vocab = true;
    int sieve_k_cand = 1024;
    std::vector<int32_t> active_vocab_ids;
    std::vector<int32_t> draft_vocab_ids;

    std::unique_ptr<DeltaIoEngine> cold_io;
    std::vector<AlignedBuffer<uint8_t>> cold_rx_bufs;
    AlignedBuffer<uint8_t> dense_ram;
    IgpuA2PrefillEngine igpu_prefill;
    bool use_igpu_prefill = true; // Zero-Copy Intel UHD 24 EU Xe-LP Vulkan 1.6 DP4A prefill (shares dense UMA!)
    bool use_igpu_decode  = false; // Wave 6C: Opt-in (--igpu-decode) Zero-Barrier iGPU DP4A Decode for B=2..4 (off by default on 6W N100 due to shared CPU+iGPU PL1 power throttling!)
    std::vector<AlignedBuffer<uint8_t>> hot_exp_ram;
    bool pinned_hot_ram = false;
    bool use_exact_q8_hc = true; // Pinned VNNI Hyper-Connections (Q4_0 default or exact Q8_0 via --exact-q8-hc)
    bool use_q4_hc = true;       // Wave 6A: Q4_0 VNNI (4.50 bpw) for 80 trunk HC gates (-160 MiB RAM, ~1.8x faster HC!)
    float moe_top_p = 1.00f;     // Wave 6A: Dynamic Top-P MoE routing (default 1.00 = exact Top-8 for lossless Polish & MTP alignment)
    int   moe_min_k = 4;         // Wave 6A: Minimum active routed experts per layer
    bool  probe_teal = false;    // Wave 6A: Empirical TEAL activation sparsity probe on SiLU(gate)*up
    bool  profile_dense = false; // Wave 6B: Micro-profiler breakdown inside dense (prep/gemm/conv/rec/qsa)
    uint64_t teal_rows = 0;
    double   teal_sum_lt1 = 0.0;
    double   teal_sum_lt5 = 0.0;
    double   teal_sum_lt10 = 0.0;
    double   teal_sum_bot40_l2 = 0.0;

    // Recurrent, PLE Conv, INT8 KV Cache (12.0 MiB / 1K -> 64K in 770 MiB!), & QSA Indexer States
    std::array<int, N_LAYERS> dn_idx{};
    std::array<int, N_LAYERS> gqa_idx{};
    AlignedBuffer<uint16_t> dn_state;       // 30 * 32 * 16384 fp16 = 30.0 MiB
    AlignedBuffer<float>    dn_conv_state;  // 30 * 3 * 8192 floats
    std::vector<float>      ple_conv_state; // 8192 * ((conv_k-1)*ngram) floats
    std::vector<int32_t>    token_history;  // sequence history for exact PLE N-gram hash
    Qwen4KvScaleProbe kv_probe;                  // diagnostic only (env N100_KSTATS=1)
    Qwen4PrefillProfiler prefill_prof;           // diagnostic only (env N100_PREFILL_PROFILE=1)
    std::vector<AlignedBuffer<int8_t>>   k_cache, v_cache; // Wave 7: Per-head INT8 KV (-75% vs FP32, SNR > 42 dB!)
    std::vector<AlignedBuffer<uint16_t>> k_scale, v_scale; // [max_seq * GQA_KV_HEADS] FP16 per-head scales
    std::vector<AlignedBuffer<float>>    idx_k_raw;        // Wave 7: 8-slot rolling ring buffer [8 * 128] (40 KiB total!)
    std::vector<AlignedBuffer<uint16_t>> idx_k_pool;       // Wave 7: FP16 pooled indexer keys (-50% RAM, AVX2 F16C scan!)
    std::vector<float> rope_cos, rope_sin;

    // Built-in MTP (blk.40) + Wave 9/10C B<=8 Batched Verify / Speculative Rollback + MoE-Spec + DFlash2 Aux Hooks
    static constexpr int MAX_VB = 8;
    static constexpr int MAX_SNAPS = 7;
    static constexpr int DFLASH_NTGT = 5;
    int moe_spec_budget = 16; // Wave 9B: max unique experts/layer in B>=4 verify (b=0 ALWAYS exact 8/8; 0=off)
    Qwen4MtpHead mtp;
    int mtp_pos_offset = 0; // Empirical offset for blk.40 RoPE/KV pos (default 0)
    bool has_last_trunk_h = false;
    AlignedBuffer<float>    last_trunk_h;            // [HC_DIM] trunk residual after blk.39
    AlignedBuffer<float>    batch_h_nextn[MAX_VB];   // [8][HC_DIM] trunk residuals for batch tokens
    std::vector<float>      batch_logits[MAX_VB + 2];// [0..7] target verify, [8] MTP d_1, [9] MTP d_2
    int32_t                 draft_topk_best_id = 0;
    float                   draft_topk_best_conf = 1.0f;
    bool                    lm_batch_argmax_only = false;
    int32_t                 lm_batch_argmax[MAX_VB]{};
    bool                    lm_single_argmax_only = false;
    int32_t                 lm_single_argmax = 0;
    // Wave 10C/10D: DFlash2 5-layer target hidden state capture ([19, 23, 27, 31, 35], 5 x 2048 = 10240 floats/tok)
    Qwen4DFlash2Engine      dflash2;
    bool                    capture_dflash_aux = false;
    int                     dflash_hook_mode = 0;    // 0 = pre-attn mixed_x at layer l+1 (SGLang), 1 = mean 4-stream HC after l, 2 = stream 0 after l
    int                     dflash_target_layers[DFLASH_NTGT] = {19, 23, 27, 31, 35};
    std::vector<float>      batch_dflash_aux[MAX_VB];
    std::vector<float>      dflash_mask_emb;         // pre-dequantized [D_MODEL] embedding for mask_token_id (248077)
    AlignedBuffer<uint16_t> dn_state_snap[MAX_SNAPS];       // 30.0 MiB each (allocated lazily!)
    AlignedBuffer<float>    dn_conv_state_snap[MAX_SNAPS];  // 2.81 MiB each
    std::vector<float>      ple_conv_state_snap[MAX_SNAPS]; // 288 KiB each

    // Scratch buffers (zero heap allocation inside decode hot loop)
    AlignedBuffer<float> res_hc, mixed_x, blk_out, qkv_buf, z_buf, dn_out, q_full, k_buf, v_buf, attn_out;
    AlignedBuffer<float> moe_acc, sh_g_out, sh_u_out, sh_mid, sh_out, ple_emb, logits;
    AlignedBuffer<float> moe_terms; // [MAX_VB * (TOP_K+1) * D_MODEL] canonical MoE slots
    A24LTile256Activation act_8192, act_256, act_2048, act_4096, act_512;
    A24LTile256Activation bact_2048[MAX_VB], bact_4096[MAX_VB];
    A24LTile256Activation thread_bact_512[MAX_THREADS][MAX_VB]; // persistent per-thread batched 512 activations (0 allocs in hot loop!)
    std::vector<A24LTile256Activation> thread_act_512;

    static void router_gemm_q8_fused(
        const uint8_t *w_base, const float *x_flat, int B, float *y_flat,
        int M, int K, int num_threads, BlockQ8_0 *xq_buf) {
        const int nb = K / 32;
        const std::size_t row_bytes = static_cast<std::size_t>(nb) * Q8_0_BLOCK_BYTES;
        #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && M >= 16)
        {
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                quantize_row_q8_0_fast(x_flat + static_cast<std::size_t>(b) * static_cast<std::size_t>(K),
                                       xq_buf + static_cast<std::size_t>(b) * static_cast<std::size_t>(nb), K);
            }
            const BlockQ8_0 *xqs[4];
            #pragma omp for schedule(static)
            for (int m = 0; m < M; ++m) {
                const uint8_t *row = w_base + static_cast<std::size_t>(m) * row_bytes;
                int b0 = 0;
                for (; b0 + 4 <= B; b0 += 4) {
                    for (int j = 0; j < 4; ++j)
                        xqs[j] = xq_buf + static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(nb);
                    float tmp[4];
                    vec_dot_q8_0_q8_0_vnni_xB<4>(row, xqs, K, tmp);
                    for (int j = 0; j < 4; ++j)
                        y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + m] = tmp[j];
                }
                const int rem = B - b0;
                if (rem == 3) {
                    for (int j = 0; j < 3; ++j)
                        xqs[j] = xq_buf + static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(nb);
                    float tmp[3];
                    vec_dot_q8_0_q8_0_vnni_xB<3>(row, xqs, K, tmp);
                    for (int j = 0; j < 3; ++j)
                        y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + m] = tmp[j];
                } else if (rem == 2) {
                    for (int j = 0; j < 2; ++j)
                        xqs[j] = xq_buf + static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(nb);
                    float tmp[2];
                    vec_dot_q8_0_q8_0_vnni_xB<2>(row, xqs, K, tmp);
                    for (int j = 0; j < 2; ++j)
                        y_flat[static_cast<std::size_t>(b0 + j) * static_cast<std::size_t>(M) + m] = tmp[j];
                } else if (rem == 1) {
                    y_flat[static_cast<std::size_t>(b0) * static_cast<std::size_t>(M) + m] =
                        vec_dot_q8_0_q8_0_vnni(row, xq_buf + static_cast<std::size_t>(b0) * static_cast<std::size_t>(nb), K);
                }
            }
        }
    }

    static double now_ms() noexcept {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) * 1e-6;
    }

    int select_moe_top_p(const std::pair<float, int> *top8, int *out_e, float *out_w, bool allow_prune) const noexcept {
        float tsum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) tsum += top8[k].first;
        const float inv_t = (tsum > 0.0f) ? (1.0f / tsum) : (1.0f / static_cast<float>(TOP_K));
        int k_act = TOP_K;
        if (allow_prune && moe_top_p < 0.9999f) {
            const int min_k = std::max(1, std::min(moe_min_k, TOP_K));
            float cum = 0.0f;
            k_act = 0;
            for (int k = 0; k < TOP_K; ++k) {
                cum += top8[k].first * inv_t;
                k_act = k + 1;
                if (k_act >= min_k && cum >= moe_top_p) break;
            }
        }
        float sel_sum = 0.0f;
        for (int k = 0; k < k_act; ++k) sel_sum += top8[k].first;
        const float inv_s = (sel_sum > 0.0f) ? (1.0f / sel_sum) : (1.0f / static_cast<float>(k_act));
        for (int k = 0; k < k_act; ++k) {
            out_e[k] = top8[k].second;
            out_w[k] = top8[k].first * inv_s;
        }
        return k_act;
    }

    void record_teal_probe(const float *em, int n) noexcept {
        float mx = 0.0f;
        float sq[MOE_INTER];
        double tot_l2 = 0.0;
        for (int i = 0; i < n; ++i) {
            const float a = std::fabs(em[i]);
            if (a > mx) mx = a;
            const float s = a * a;
            sq[i] = s;
            tot_l2 += static_cast<double>(s);
        }
        if (mx <= 1e-12f || tot_l2 <= 1e-20) return;
        int c1 = 0, c5 = 0, c10 = 0;
        const float t1 = 0.01f * mx, t5 = 0.05f * mx, t10 = 0.10f * mx;
        for (int i = 0; i < n; ++i) {
            const float a = std::fabs(em[i]);
            if (a < t1)  ++c1;
            if (a < t5)  ++c5;
            if (a < t10) ++c10;
        }
        const int k40 = (n * 40) / 100;
        std::nth_element(sq, sq + k40, sq + n);
        double bot40 = 0.0;
        for (int i = 0; i < k40; ++i) bot40 += static_cast<double>(sq[i]);
        #pragma omp critical(qwen4_teal_probe_lock)
        {
            teal_rows++;
            teal_sum_lt1      += static_cast<double>(c1)  / static_cast<double>(n);
            teal_sum_lt5      += static_cast<double>(c5)  / static_cast<double>(n);
            teal_sum_lt10     += static_cast<double>(c10) / static_cast<double>(n);
            teal_sum_bot40_l2 += bot40 / tot_l2;
        }
    }

    static bool is_latin_pl_code_token(const std::string &raw) noexcept {
        if (raw.empty() || raw.size() == 1) return true;
        const std::size_t n = raw.size();
        std::size_t i = 0;
        while (i < n) {
            const uint8_t b0 = static_cast<uint8_t>(raw[i]);
            if (b0 < 0x80) { ++i; continue; }
            if (b0 >= 0xC2 && b0 <= 0xC5) {
                if (i + 1 < n && (static_cast<uint8_t>(raw[i + 1]) & 0xC0) == 0x80) { i += 2; continue; }
                return false;
            }
            if (b0 == 0xE2 && i + 2 < n) {
                const uint8_t b1 = static_cast<uint8_t>(raw[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(raw[i + 2]);
                if ((b2 & 0xC0) == 0x80 && (b1 == 0x80 || b1 == 0x81 || (b1 >= 0x86 && b1 <= 0x89))) { i += 3; continue; }
                return false;
            }
            return false;
        }
        return true;
    }

    static bool has_polish_diacritic(const std::string &raw) noexcept {
        const std::size_t n = raw.size();
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const uint8_t b0 = static_cast<uint8_t>(raw[i]);
            const uint8_t b1 = static_cast<uint8_t>(raw[i + 1]);
            if ((b0 == 0xC4 && (b1 == 0x84 || b1 == 0x85 || b1 == 0x86 || b1 == 0x87 || b1 == 0x98 || b1 == 0x99)) ||
                (b0 == 0xC5 && (b1 == 0x81 || b1 == 0x82 || b1 == 0x83 || b1 == 0x84 || b1 == 0x9A || b1 == 0x9B || (b1 >= 0xB9 && b1 <= 0xBC))) ||
                (b0 == 0xC3 && (b1 == 0x93 || b1 == 0xB3))) {
                return true;
            }
        }
        return false;
    }

    static void quantize_f32_mat_to_q8_0(const float *src, int M, int K, std::vector<uint8_t> &dst) {
        const std::size_t rb = ggml_row_bytes(8, K);
        dst.resize(static_cast<std::size_t>(M) * rb);
        const int nb = K / 32;
        for (int m = 0; m < M; ++m) {
            const float *rsrc = src + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
            uint8_t *rdst = dst.data() + static_cast<std::size_t>(m) * rb;
            for (int b = 0; b < nb; ++b) {
                const float *xb = rsrc + static_cast<std::size_t>(b) * 32ULL;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
                const float d = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                const uint16_t d16 = gguf_f32_to_f16(d);
                uint8_t *bp = rdst + static_cast<std::size_t>(b) * Q8_0_BLOCK_BYTES;
                std::memcpy(bp, &d16, 2);
                for (int i = 0; i < 32; ++i) {
                    const int v = std::clamp<int>(static_cast<int>(std::lrintf(xb[i] * inv)), -127, 127);
                    bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                }
            }
        }
    }

    static void pread_all_fd(int fd, uint8_t *dst, std::size_t len, uint64_t off) {
        std::size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
            if (n <= 0) throw std::runtime_error("pread() failed while loading Qwen4 weights");
            done += static_cast<std::size_t>(n);
        }
    }

    void reset_state() noexcept {
        if (dn_state.size()) std::memset(dn_state.data(), 0, dn_state.byte_size());
        if (dn_conv_state.size()) std::memset(dn_conv_state.data(), 0, dn_conv_state.byte_size());
        std::fill(ple_conv_state.begin(), ple_conv_state.end(), 0.0f);
        token_history.clear();
        has_last_trunk_h = false;
        mtp.kv_valid_start = 0;
        if (dflash2.loaded) dflash2.reset_state();
    }

    bool enable_dflash2(const std::string &path) {
        if (!dflash2.open_and_map(path)) return false;
        capture_dflash_aux = true;
        for (int i = 0; i < DFLASH_NTGT; ++i) dflash_target_layers[i] = dflash2.target_layers[i];
        dflash_mask_emb.resize(D_MODEL);
        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);
        const int32_t mid = std::clamp(dflash2.mask_token_id, 0, vocab_size - 1);
        dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(mid) * te_rb, tok_embd_type, dflash_mask_emb.data(), D_MODEL);
        ensure_batch_verify_buffers(MAX_SNAPS);
        return true;
    }

    void dflash2_commit_batch_aux(int n_commit, int start_pos, double *ms_out = nullptr) {
        if (!dflash2.loaded || n_commit <= 0) return;
        const double t0 = now_ms();
        const std::size_t stride = static_cast<std::size_t>(DFLASH_NTGT * D_MODEL);
        std::vector<float> flat(static_cast<std::size_t>(n_commit) * stride);
        for (int i = 0; i < n_commit; ++i) {
            if (batch_dflash_aux[i].size() == stride) {
                std::memcpy(flat.data() + static_cast<std::size_t>(i) * stride, batch_dflash_aux[i].data(), stride * sizeof(float));
            }
        }
        dflash2.commit_target_hidden(flat.data(), n_commit, start_pos, num_threads);
        if (ms_out) *ms_out += (now_ms() - t0);
    }

    int dflash2_draft_block(
        int32_t anchor_tok, int anchor_pos, int max_slots,
        int32_t *out_toks, float temp, std::mt19937 *rng, double *ms_out = nullptr) {
        if (!dflash2.loaded || max_slots <= 0) return 0;
        const double t0 = now_ms();
        // DFlash2 is strictly causal (is_causal=true + causal grouped conv): running BS = min(max_slots + 1, dflash2.BS)
        // is bit-exact for slots 0..BS-1 while slashing forward_block & CandidateSelector compute proportionally!
        const int BS = std::min(max_slots + 1, dflash2.BS);
        const int n_prop = BS - 1;
        std::vector<float> blk_emb(static_cast<std::size_t>(BS) * D_MODEL);
        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);
        dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(std::clamp(anchor_tok, 0, vocab_size - 1)) * te_rb,
                         tok_embd_type, blk_emb.data(), D_MODEL);
        for (int b = 1; b < BS; ++b) {
            std::memcpy(blk_emb.data() + static_cast<std::size_t>(b) * D_MODEL, dflash_mask_emb.data(), D_MODEL * sizeof(float));
        }
        std::vector<float> out_h(static_cast<std::size_t>(BS) * D_MODEL);
        dflash2.forward_block(blk_emb.data(), BS, anchor_pos, out_h.data(), num_threads);

        const float *prop_ptrs[Qwen4DFlash2Engine::MAX_BLOCK];
        for (int e = 0; e < n_prop; ++e) prop_ptrs[e] = out_h.data() + static_cast<std::size_t>(e + 1) * D_MODEL;
        const int topk = dflash2.STOPK;
        std::vector<int32_t> cand_ids(static_cast<std::size_t>(n_prop * topk));
        std::vector<float>   unary_logits(static_cast<std::size_t>(n_prop * topk));
        auto &sieve = (use_fr_spec_draft && lm_1bit_sieve_draft.loaded) ? lm_1bit_sieve_draft : lm_1bit_sieve;
        sieve.forward_q8_0_1bit_sieve_topk_batch(output_ram.data(), prop_ptrs, n_prop,
                                                 cand_ids.data(), unary_logits.data(), topk, num_threads, 256);

        int32_t draft_buf[Qwen4DFlash2Engine::MAX_BLOCK]{};
        dflash2.select_candidates(out_h.data() + D_MODEL, cand_ids.data(), unary_logits.data(),
                                  n_prop, anchor_tok, draft_buf, temp, rng);
        for (int i = 0; i < n_prop; ++i) out_toks[i] = draft_buf[i];
        if (ms_out) *ms_out += (now_ms() - t0);
        return n_prop;
    }

    bool enable_mtp(int cap_exps = 128, const std::string &q4_cache_path = std::string()) {
        if (!gguf_ptr) return false;
        if (!mtp.load_from_gguf(*gguf_ptr, max_seq_len, rms_eps, rope_cos.data(), rope_sin.data(), num_threads, cap_exps, q4_cache_path)) {
            return false;
        }
        ensure_batch_verify_buffers();
        return true;
    }

    void ensure_batch_verify_buffers(int n_snaps = 1) {
        const int ns = std::clamp(n_snaps, 1, MAX_SNAPS);
        for (int s = 0; s < ns; ++s) {
            if (dn_state_snap[s].size() != dn_state.size()) {
                dn_state_snap[s] = AlignedBuffer<uint16_t>(dn_state.size(), false);
                dn_conv_state_snap[s] = AlignedBuffer<float>(dn_conv_state.size(), false);
                ple_conv_state_snap[s].resize(ple_conv_state.size());
            }
        }
        for (int b = 0; b < MAX_VB + 2; ++b) {
            if (batch_logits[b].size() != static_cast<std::size_t>(vocab_size)) {
                batch_logits[b].resize(static_cast<std::size_t>(vocab_size));
            }
        }
    }

    void rollback_to_snap(int snap_idx, int kept_token_count) noexcept {
        assert(snap_idx >= 0 && snap_idx < MAX_SNAPS);
        if (dn_state_snap[snap_idx].size() == dn_state.size()) {
            std::memcpy(dn_state.data(), dn_state_snap[snap_idx].data(), dn_state.byte_size());
        }
        if (dn_conv_state_snap[snap_idx].size() == dn_conv_state.size()) {
            std::memcpy(dn_conv_state.data(), dn_conv_state_snap[snap_idx].data(), dn_conv_state.byte_size());
        }
        if (ple_conv_state_snap[snap_idx].size() == ple_conv_state.size()) {
            std::memcpy(ple_conv_state.data(), ple_conv_state_snap[snap_idx].data(), ple_conv_state.size() * sizeof(float));
        }
        if (static_cast<int>(token_history.size()) > kept_token_count) {
            token_history.resize(static_cast<std::size_t>(kept_token_count));
        }
    }

    void rollback_to_b0(int kept_token_count) noexcept { rollback_to_snap(0, kept_token_count); }

    void apply_partial_rope_neox(float *x, int n_heads, int hdim, int pos) const noexcept {
        constexpr int HALF = ROPE_DIM / 2;
        if (pos < 0 || static_cast<std::size_t>(pos) * HALF >= rope_cos.size()) return;
        const float *cs = rope_cos.data() + static_cast<std::size_t>(pos) * HALF;
        const float *sn = rope_sin.data() + static_cast<std::size_t>(pos) * HALF;
        for (int h = 0; h < n_heads; ++h) {
            float *xh = x + static_cast<std::size_t>(h) * static_cast<std::size_t>(hdim);
            for (int i = 0; i < HALF; ++i) {
                const float x0 = xh[i], x1 = xh[i + HALF];
                xh[i]        = x0 * cs[i] - x1 * sn[i];
                xh[i + HALF] = x0 * sn[i] + x1 * cs[i];
            }
        }
    }

    void bind_gguf_metadata(const GgufModelFile &gguf, const std::string &engram_path, int threads, int max_seq) {
        gguf_ptr = &gguf;
        num_threads = std::clamp(threads, 1, MAX_THREADS);
        max_seq_len = max_seq;
        vocab_size = static_cast<int>(gguf.vocab.size());
        rope_theta = gguf.rope_theta;
        rms_eps = gguf.rms_eps;

        const auto &te = gguf.get_tensor("token_embd.weight");
        tok_embd_type = te.type;
        tok_embd_ptr  = gguf.tensor_ptr("token_embd.weight");

        const auto &out_td = gguf.get_tensor("output.weight");
        output_type = out_td.type;
        const std::size_t out_bytes = static_cast<std::size_t>(vocab_size) * ggml_row_bytes(output_type, D_MODEL);
        output_ram = AlignedBuffer<uint8_t>(out_bytes, true);
        pread_all_fd(gguf.fd, output_ram.data(), out_bytes, gguf.data_base + out_td.offset);

        // Build lossless Latin/PL/Code active vocab subset (~140k/248k tokens)
        // + Wave 9.2 FR-Spec compact draft subset for blk.40 MTP (~36k-48k tokens, ~10-12 MiB 1-bit sieve)
        active_vocab_ids.clear();
        active_vocab_ids.reserve(150000);
        draft_vocab_ids.clear();
        draft_vocab_ids.reserve(48000);
        for (int i = 0; i < vocab_size; ++i) {
            const std::string &tok = gguf.vocab[static_cast<std::size_t>(i)];
            if (tok.size() >= 2 && tok.front() == '<' && tok.back() == '>') {
                active_vocab_ids.push_back(i);
                draft_vocab_ids.push_back(i);
                continue;
            }
            const std::string dec = gguf.decode_token(i);
            if (is_latin_pl_code_token(dec)) {
                active_vocab_ids.push_back(i);
                bool ascii_tok = true;
                for (unsigned char ch : dec) { if (ch >= 0x80) { ascii_tok = false; break; } }
                if (i < 65536 || dec.size() <= 3 || has_polish_diacritic(dec) || ascii_tok) {
                    draft_vocab_ids.push_back(i);
                }
            }
        }

        // Final HC head weights (replaces output_norm!)
        hc_head_norm.resize(HC_DIM);
        std::memcpy(hc_head_norm.data(), gguf.tensor_ptr("output_hc_norm.weight"), HC_DIM * sizeof(float));
        {
            const auto &hd = gguf.get_tensor("output_hc_down.weight");
            t_hc_hd = hd.type;
            const std::size_t nb = static_cast<std::size_t>(HC_LR) * ggml_row_bytes(t_hc_hd, HC_DIM);
            hc_head_down_ram.resize(nb);
            std::memcpy(hc_head_down_ram.data(), gguf.tensor_ptr("output_hc_down.weight"), nb);

            const auto &hu = gguf.get_tensor("output_hc_up.weight");
            t_hc_hu = hu.type;
            const std::size_t nub = static_cast<std::size_t>(HC_DIM) * ggml_row_bytes(t_hc_hu, HC_LR);
            hc_head_up_ram.resize(nub);
            std::memcpy(hc_head_up_ram.data(), gguf.tensor_ptr("output_hc_up.weight"), nub);
        }

        // PLE / Engram configuration
        ple_cfg = Qwen4PleConfig{};
        if (!gguf.ple_layers.empty()) {
            ple_cfg.ple_layer        = gguf.ple_layers[0];
            ple_cfg.ngram_size       = gguf.ple_ngram_size;
            ple_cfg.heads_per_ngram  = gguf.ple_heads_per_ngram;
            ple_cfg.n_heads          = (gguf.ple_ngram_size - 1) * gguf.ple_heads_per_ngram;
            ple_cfg.head_dim         = gguf.ple_head_dim;
            ple_cfg.conv_kernel      = gguf.ple_conv_kernel;
            ple_cfg.eos_token_id     = static_cast<int32_t>(gguf.ple_eos_token_id);
            ple_cfg.multipliers      = gguf.ple_layer_multipliers;
            ple_cfg.head_offsets     = gguf.ple_head_offsets;
            ple_cfg.head_vocab_sizes = gguf.ple_head_vocab_sizes;
            ple_conv_state.assign(static_cast<std::size_t>(HC_DIM) * (ple_cfg.conv_kernel - 1) * ple_cfg.ngram_size, 0.0f);
            if (!engram_path.empty()) {
                engram_enabled = engram_io.open_from_gguf(engram_path, static_cast<int>(ple_cfg.n_heads), static_cast<int>(ple_cfg.head_dim));
            }
        }

        // Bind all 40 trunk layers
        layers.assign(N_LAYERS, Qwen4LayerRefs{});
        int n_dn = 0, n_gqa = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            L.is_full_attn = ((l + 1) % 4 == 0);
            L.is_ple = (!gguf.ple_layers.empty() && static_cast<uint32_t>(l) == ple_cfg.ple_layer);
            const std::string p = "blk." + std::to_string(l) + ".";

            // HC norms + 4-row scalar inject weights (pinned in RAM!)
            L.hc_attn_norm.resize(HC_DIM);
            std::memcpy(L.hc_attn_norm.data(), gguf.tensor_ptr(p + "hc_attn_norm.weight"), HC_DIM * sizeof(float));
            L.hc_ffn_norm.resize(HC_DIM);
            std::memcpy(L.hc_ffn_norm.data(),  gguf.tensor_ptr(p + "hc_ffn_norm.weight"),  HC_DIM * sizeof(float));

            const auto &td_adi = gguf.get_tensor(p + "hc_attn_down_inject.weight");
            L.hc_attn_down_inj = gguf.tensor_ptr(p + "hc_attn_down_inject.weight"); L.t_hc_adi = td_adi.type;
            const std::size_t hc_rb = ggml_row_bytes(L.t_hc_adi, HC_DIM);
            L.hc_attn_inject_q8.resize(static_cast<std::size_t>(HC_MULT) * hc_rb);
            std::memcpy(L.hc_attn_inject_q8.data(), L.hc_attn_down_inj + static_cast<std::size_t>(HC_LR) * hc_rb, L.hc_attn_inject_q8.size());

            const auto &td_fdi = gguf.get_tensor(p + "hc_ffn_down_inject.weight");
            L.hc_ffn_down_inj = gguf.tensor_ptr(p + "hc_ffn_down_inject.weight"); L.t_hc_fdi = td_fdi.type;
            const std::size_t hcf_rb = ggml_row_bytes(L.t_hc_fdi, HC_DIM);
            L.hc_ffn_inject_q8.resize(static_cast<std::size_t>(HC_MULT) * hcf_rb);
            std::memcpy(L.hc_ffn_inject_q8.data(), L.hc_ffn_down_inj + static_cast<std::size_t>(HC_LR) * hcf_rb, L.hc_ffn_inject_q8.size());

            L.hc_attn_up = gguf.tensor_ptr(p + "hc_attn_up.weight"); L.t_hc_au = gguf.get_tensor(p + "hc_attn_up.weight").type;
            L.hc_ffn_up  = gguf.tensor_ptr(p + "hc_ffn_up.weight");  L.t_hc_fu = gguf.get_tensor(p + "hc_ffn_up.weight").type;

            if (L.is_ple) {
                const auto &pk = gguf.get_tensor(p + "ple_key.weight");
                const auto &pv = gguf.get_tensor(p + "ple_value.weight");
                // Re-quantize BF16 ple_key/ple_value -> Q4_0 VNNI once at load (11.25 MiB vs 21.25 MiB Q8_0; Exp #12B: -40% ple ms/t, 0 loops, 3/3 stiga)
                const uint8_t *pkp = gguf.tensor_ptr(p + "ple_key.weight");
                const uint8_t *pvp = gguf.tensor_ptr(p + "ple_value.weight");
                L.ple_key_ram.resize(static_cast<std::size_t>(HC_DIM) * ggml_row_bytes(2, D_MODEL));
                L.ple_value_ram.resize(static_cast<std::size_t>(D_MODEL) * ggml_row_bytes(2, D_MODEL));
                convert_ggml_mat_to_q4_0(pkp, pk.type, HC_DIM, D_MODEL, L.ple_key_ram.data(), num_threads);   L.t_ple_key = 2;
                convert_ggml_mat_to_q4_0(pvp, pv.type, D_MODEL, D_MODEL, L.ple_value_ram.data(), num_threads); L.t_ple_value = 2;

                L.ple_norm_key.resize(HC_DIM);   std::memcpy(L.ple_norm_key.data(),   gguf.tensor_ptr(p + "ple_norm_key.weight"),   HC_DIM * sizeof(float));
                L.ple_norm_query.resize(HC_DIM); std::memcpy(L.ple_norm_query.data(), gguf.tensor_ptr(p + "ple_norm_query.weight"), HC_DIM * sizeof(float));
                L.ple_norm_conv.resize(HC_DIM);  std::memcpy(L.ple_norm_conv.data(),  gguf.tensor_ptr(p + "ple_norm_conv.weight"),  HC_DIM * sizeof(float));
                const auto &pc = gguf.get_tensor(p + "ple_conv1d.weight");
                const std::size_t pc_elems = static_cast<std::size_t>(HC_DIM) * ple_cfg.conv_kernel;
                L.ple_conv1d.resize(pc_elems);
                dequant_row_ggml(gguf.tensor_ptr(p + "ple_conv1d.weight"), pc.type, L.ple_conv1d.data(), static_cast<int>(pc_elems));
            }

            if (L.is_full_attn) {
                gqa_idx[static_cast<std::size_t>(l)] = n_gqa++;
                dn_idx[static_cast<std::size_t>(l)]  = -1;
                L.attn_q = gguf.tensor_ptr(p + "attn_q.weight");      L.t_q = gguf.get_tensor(p + "attn_q.weight").type;
                L.attn_k = gguf.tensor_ptr(p + "attn_k.weight");      L.t_k = gguf.get_tensor(p + "attn_k.weight").type;
                L.attn_v = gguf.tensor_ptr(p + "attn_v.weight");      L.t_v = gguf.get_tensor(p + "attn_v.weight").type;
                L.attn_o = gguf.tensor_ptr(p + "attn_output.weight"); L.t_o = gguf.get_tensor(p + "attn_output.weight").type;
                L.attn_q_norm.resize(GQA_HDIM); std::memcpy(L.attn_q_norm.data(), gguf.tensor_ptr(p + "attn_q_norm.weight"), GQA_HDIM * sizeof(float));
                L.attn_k_norm.resize(GQA_HDIM); std::memcpy(L.attn_k_norm.data(), gguf.tensor_ptr(p + "attn_k_norm.weight"), GQA_HDIM * sizeof(float));
                L.idx_q_norm.resize(QSA_IDX_DIM); std::memcpy(L.idx_q_norm.data(), gguf.tensor_ptr(p + "indexer.q_norm.weight"), QSA_IDX_DIM * sizeof(float));
                L.idx_k_norm.resize(QSA_IDX_DIM); std::memcpy(L.idx_k_norm.data(), gguf.tensor_ptr(p + "indexer.k_norm.weight"), QSA_IDX_DIM * sizeof(float));
                const auto &iq = gguf.get_tensor(p + "indexer.q_proj.weight");
                const auto &ik = gguf.get_tensor(p + "indexer.k_proj.weight");
                L.t_idx_q = iq.type; L.t_idx_k = ik.type;
                const std::size_t iqb = static_cast<std::size_t>(QSA_IDX_H * QSA_IDX_DIM) * ggml_row_bytes(iq.type, D_MODEL);
                const std::size_t ikb = static_cast<std::size_t>(QSA_IDX_DIM) * ggml_row_bytes(ik.type, D_MODEL);
                L.idx_q_proj_ram.resize(iqb); std::memcpy(L.idx_q_proj_ram.data(), gguf.tensor_ptr(p + "indexer.q_proj.weight"), iqb);
                L.idx_k_proj_ram.resize(ikb); std::memcpy(L.idx_k_proj_ram.data(), gguf.tensor_ptr(p + "indexer.k_proj.weight"), ikb);
            } else {
                dn_idx[static_cast<std::size_t>(l)]  = n_dn++;
                gqa_idx[static_cast<std::size_t>(l)] = -1;
                L.attn_qkv_gate = gguf.tensor_ptr(p + "attn_qkv_gate.weight");  L.t_qkv_gate = gguf.get_tensor(p + "attn_qkv_gate.weight").type;
                L.ssm_ba        = gguf.tensor_ptr(p + "ssm_beta_alpha.weight"); L.t_ssm_ba   = gguf.get_tensor(p + "ssm_beta_alpha.weight").type;
                L.ssm_out       = gguf.tensor_ptr(p + "ssm_out.weight");        L.t_ssm_out  = gguf.get_tensor(p + "ssm_out.weight").type;
                const std::size_t bab = static_cast<std::size_t>(2 * DN_V_HEADS) * ggml_row_bytes(L.t_ssm_ba, D_MODEL);
                L.ssm_ba_ram.resize(bab); std::memcpy(L.ssm_ba_ram.data(), L.ssm_ba, bab);

                L.ssm_conv1d.resize(4ULL * 8192ULL); std::memcpy(L.ssm_conv1d.data(), gguf.tensor_ptr(p + "ssm_conv1d.weight"), 4ULL * 8192ULL * sizeof(float));
                L.ssm_conv1d_t.resize(4ULL * 8192ULL);
                for (int c = 0; c < 8192; ++c) {
                    const float *cw = L.ssm_conv1d.data() + static_cast<std::size_t>(c) * 4ULL;
                    L.ssm_conv1d_t[0ULL * 8192ULL + static_cast<std::size_t>(c)] = cw[0];
                    L.ssm_conv1d_t[1ULL * 8192ULL + static_cast<std::size_t>(c)] = cw[1];
                    L.ssm_conv1d_t[2ULL * 8192ULL + static_cast<std::size_t>(c)] = cw[2];
                    L.ssm_conv1d_t[3ULL * 8192ULL + static_cast<std::size_t>(c)] = cw[3];
                }
                L.ssm_a.resize(DN_V_HEADS);          std::memcpy(L.ssm_a.data(),      gguf.tensor_ptr(p + "ssm_a"),             DN_V_HEADS * sizeof(float));
                L.ssm_dt_bias.resize(DN_V_HEADS);    std::memcpy(L.ssm_dt_bias.data(),gguf.tensor_ptr(p + "ssm_dt.bias"),       DN_V_HEADS * sizeof(float));
                L.ssm_norm.resize(DN_HDIM);          std::memcpy(L.ssm_norm.data(),   gguf.tensor_ptr(p + "ssm_norm.weight"),   DN_HDIM * sizeof(float));
            }

            // Router (quantized to Q8_0 once at load -> 544 KiB/layer, 4x faster!) + Shared Expert + Routed Experts
            const auto &rt = gguf.get_tensor(p + "ffn_gate_inp.weight");
            if (rt.type == 0) {
                quantize_f32_mat_to_q8_0(reinterpret_cast<const float *>(gguf.tensor_ptr(p + "ffn_gate_inp.weight")), N_EXPERTS, D_MODEL, L.router_q8);
            } else {
                std::vector<float> rf(static_cast<std::size_t>(N_EXPERTS) * D_MODEL);
                const std::size_t rrb = ggml_row_bytes(rt.type, D_MODEL);
                const uint8_t *rp = gguf.tensor_ptr(p + "ffn_gate_inp.weight");
                for (int e = 0; e < N_EXPERTS; ++e) dequant_row_ggml(rp + static_cast<std::size_t>(e) * rrb, rt.type, rf.data() + static_cast<std::size_t>(e) * D_MODEL, D_MODEL);
                quantize_f32_mat_to_q8_0(rf.data(), N_EXPERTS, D_MODEL, L.router_q8);
            }
            L.shexp_gate_w.resize(D_MODEL);
            std::memcpy(L.shexp_gate_w.data(), gguf.tensor_ptr(p + "ffn_gate_inp_shexp.weight"), D_MODEL * sizeof(float));
            L.sh_g = gguf.tensor_ptr(p + "ffn_gate_shexp.weight"); L.t_sh_g = gguf.get_tensor(p + "ffn_gate_shexp.weight").type;
            L.sh_u = gguf.tensor_ptr(p + "ffn_up_shexp.weight");   L.t_sh_u = gguf.get_tensor(p + "ffn_up_shexp.weight").type;
            L.sh_d = gguf.tensor_ptr(p + "ffn_down_shexp.weight"); L.t_sh_d = gguf.get_tensor(p + "ffn_down_shexp.weight").type;

            L.exps_g = gguf.tensor_ptr(p + "ffn_gate_exps.weight"); L.t_exps_g = gguf.get_tensor(p + "ffn_gate_exps.weight").type;
            L.exps_u = gguf.tensor_ptr(p + "ffn_up_exps.weight");   L.t_exps_u = gguf.get_tensor(p + "ffn_up_exps.weight").type;
            L.exps_d = gguf.tensor_ptr(p + "ffn_down_exps.weight"); L.t_exps_d = gguf.get_tensor(p + "ffn_down_exps.weight").type;
            L.exp_g_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(L.t_exps_g, D_MODEL);
            L.exp_u_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(L.t_exps_u, D_MODEL);
            L.exp_d_stride = static_cast<std::size_t>(D_MODEL)   * ggml_row_bytes(L.t_exps_d, MOE_INTER);
        }

        // Allocate states & scratch
        dn_state      = AlignedBuffer<uint16_t>(static_cast<std::size_t>(n_dn) * DN_V_HEADS * 16384ULL, false);
        dn_conv_state = AlignedBuffer<float>(static_cast<std::size_t>(n_dn) * 3ULL * 8192ULL, false);
        k_cache.clear(); v_cache.clear(); k_scale.clear(); v_scale.clear(); idx_k_raw.clear(); idx_k_pool.clear();
        for (int g = 0; g < n_gqa; ++g) {
            k_cache.emplace_back(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS * GQA_HDIM, false);
            v_cache.emplace_back(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS * GQA_HDIM, false);
            k_scale.emplace_back(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
            v_scale.emplace_back(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
            idx_k_raw.emplace_back(8ULL * QSA_IDX_DIM, false); // 8-slot rollback-safe ring buffer (4 KiB/layer!)
            idx_k_pool.emplace_back(static_cast<std::size_t>(max_seq_len / QSA_KPOOL + 2) * QSA_IDX_DIM, false);
        }

        res_hc   = AlignedBuffer<float>(HC_DIM, false);
        last_trunk_h = AlignedBuffer<float>(HC_DIM, false);
        for (int b = 0; b < MAX_VB; ++b) batch_h_nextn[b] = AlignedBuffer<float>(HC_DIM, false);
        mixed_x  = AlignedBuffer<float>(D_MODEL, false);
        blk_out  = AlignedBuffer<float>(D_MODEL, false);
        qkv_buf  = AlignedBuffer<float>(8192, false);
        z_buf    = AlignedBuffer<float>(4096, false);
        dn_out   = AlignedBuffer<float>(4096, false);
        q_full   = AlignedBuffer<float>(8192, false);
        k_buf    = AlignedBuffer<float>(512, false);
        v_buf    = AlignedBuffer<float>(512, false);
        attn_out = AlignedBuffer<float>(4096, false);
        moe_acc  = AlignedBuffer<float>(D_MODEL, false);
        moe_terms = AlignedBuffer<float>(static_cast<std::size_t>(MAX_VB) * (TOP_K + 1) * D_MODEL, false);
        sh_g_out = AlignedBuffer<float>(MOE_INTER, false);
        sh_u_out = AlignedBuffer<float>(MOE_INTER, false);
        sh_mid   = AlignedBuffer<float>(MOE_INTER, false);
        sh_out   = AlignedBuffer<float>(D_MODEL, false);
        ple_emb  = AlignedBuffer<float>(D_MODEL, false);
        logits   = AlignedBuffer<float>(static_cast<std::size_t>(vocab_size), false);
        thread_act_512.resize(static_cast<std::size_t>(MAX_THREADS));

        constexpr int HALF_ROPE = ROPE_DIM / 2;
        rope_cos.resize(static_cast<std::size_t>(max_seq_len) * HALF_ROPE);
        rope_sin.resize(static_cast<std::size_t>(max_seq_len) * HALF_ROPE);
        for (int pos = 0; pos < max_seq_len; ++pos) {
            for (int i = 0; i < HALF_ROPE; ++i) {
                const double inv_f = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * i) / static_cast<double>(ROPE_DIM));
                const double ang = static_cast<double>(pos) * inv_f;
                rope_cos[static_cast<std::size_t>(pos) * HALF_ROPE + i] = static_cast<float>(std::cos(ang));
                rope_sin[static_cast<std::size_t>(pos) * HALF_ROPE + i] = static_cast<float>(std::sin(ang));
            }
        }
        reset_state();
    }

    void build_1bit_lm_sieve(int build_threads = 4) {
        if (!output_ram.size()) return;
        const auto *sub = (use_latin_vocab && !active_vocab_ids.empty()) ? &active_vocab_ids : nullptr;
        lm_1bit_sieve.build_from_ggml(output_ram.data(), output_type, vocab_size, D_MODEL, sub, build_threads);
        if (use_fr_spec_draft && !draft_vocab_ids.empty() && draft_vocab_ids.size() < active_vocab_ids.size()) {
            lm_1bit_sieve_draft.build_from_ggml(output_ram.data(), output_type, vocab_size, D_MODEL, &draft_vocab_ids, build_threads);
        }
    }

    void load_native(const GgufModelFile &gguf, const std::string &engram_path, int threads = 3, int max_seq = 2048) {
        mode = Qwen4RunMode::NATIVE_GGUF;
        bind_gguf_metadata(gguf, engram_path, threads, max_seq);
    }

    void load_cache(const GgufModelFile &gguf, const std::string &engram_path, const std::string &cache_path,
                    int hot_experts = 144, int threads = 3, int max_seq = 2048) {
        mode = Qwen4RunMode::SSD_CACHE;
        bind_gguf_metadata(gguf, engram_path, threads, max_seq);
        if (!cache.open_existing(cache_path)) throw std::runtime_error("Cannot open Qwen4 SSD cache: " + cache_path);
        hot_experts_per_layer = std::clamp(hot_experts, 0, N_EXPERTS);

        // When use_exact_q8_hc is active (Q4_0 or Q8_0 HC loaded separately), skip the unused
        // A2-8L HC copies inside the on-disk cache (~122.5 MiB saved in RAM/UMA & startup I/O).
        std::array<std::size_t, N_LAYERS> dense_mem_off{};
        std::size_t dense_bytes = 0;
        if (use_exact_q8_hc) {
            for (int l = 0; l < N_LAYERS; ++l) {
                dense_mem_off[static_cast<std::size_t>(l)] = dense_bytes;
                dense_bytes += q35_align_4k(q4_dense_core_layer_bytes(l));
            }
        } else {
            for (int l = 0; l < N_LAYERS; ++l) {
                dense_mem_off[static_cast<std::size_t>(l)] = static_cast<std::size_t>(cache.hdr.dense_layer_off[l]);
            }
            dense_bytes = static_cast<std::size_t>(cache.hdr.experts_off - cache.hdr.dense_off);
        }

        uint8_t *dense_mut = nullptr;
        if (use_igpu_prefill && igpu_prefill.init(dense_bytes)) {
            dense_mut = igpu_prefill.dense_ptr();
        } else {
            dense_ram = AlignedBuffer<uint8_t>(dense_bytes, true);
            dense_mut = dense_ram.data();
        }
        if (use_exact_q8_hc) {
            for (int l = 0; l < N_LAYERS; ++l) {
                const std::size_t core_sz = q4_dense_core_layer_bytes(l);
                const std::size_t aligned_sz = q35_align_4k(core_sz);
                uint8_t *dst = dense_mut + dense_mem_off[static_cast<std::size_t>(l)];
                pread_all_fd(cache.mmap_fd, dst, core_sz, cache.hdr.dense_off + cache.hdr.dense_layer_off[l]);
                if (aligned_sz > core_sz) std::memset(dst + core_sz, 0, aligned_sz - core_sz);
            }
        } else {
            pread_all_fd(cache.mmap_fd, dense_mut, dense_bytes, cache.hdr.dense_off);
        }
        const uint8_t *dense_base = dense_mut;

        pinned_hot_ram = (hot_experts_per_layer > 0);
        if (pinned_hot_ram) {
            std::size_t tot_hot_bytes = 0;
            for (int l = 0; l < N_LAYERS; ++l) tot_hot_bytes += static_cast<std::size_t>(hot_experts_per_layer) * cache.layer_expert_bytes(l);
            const double tot_gib = static_cast<double>(tot_hot_bytes) / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr, "[PIN RAM] Preloading %d/256 Qwen4 hot experts x 40L (%.2f GiB, v%u) into Hugepage RAM...\n",
                         hot_experts_per_layer, tot_gib, cache.hdr.version);
            const double tp0 = now_ms();
            hot_exp_ram.clear();
            hot_exp_ram.reserve(N_LAYERS);
            for (int l = 0; l < N_LAYERS; ++l) {
                const std::size_t lbytes = static_cast<std::size_t>(hot_experts_per_layer) * cache.layer_expert_bytes(l);
                hot_exp_ram.emplace_back(lbytes, true);
                pread_all_fd(cache.mmap_fd, hot_exp_ram.back().data(), lbytes, cache.expert_file_offset(l, 0));
                if ((l + 1) % 10 == 0 || l == N_LAYERS - 1) {
                    std::fprintf(stderr, "\r  Pinned %d/40 layers (%.1f s)...", l + 1, (now_ms() - tp0) / 1e3);
                    std::fflush(stderr);
                }
            }
            std::fprintf(stderr, " done!\n");
        }

        std::vector<uint8_t> hc_raw_tmp;
        for (int l = 0; l < N_LAYERS; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            if (use_exact_q8_hc) {
                const std::size_t sz_adi = static_cast<std::size_t>(HC_LR + HC_MULT) * ggml_row_bytes(L.t_hc_adi, HC_DIM);
                const std::size_t sz_au  = static_cast<std::size_t>(HC_DIM) * ggml_row_bytes(L.t_hc_au, HC_LR);
                const std::size_t sz_fdi = static_cast<std::size_t>(HC_LR + HC_MULT) * ggml_row_bytes(L.t_hc_fdi, HC_DIM);
                const std::size_t sz_fu  = static_cast<std::size_t>(HC_DIM) * ggml_row_bytes(L.t_hc_fu, HC_LR);
                const std::string p = "blk." + std::to_string(l) + ".";
                if (use_q4_hc) {
                    auto load_as_q4 = [&](const std::string &name, std::size_t sz, uint32_t t, int M, int K, std::vector<uint8_t> &dst) {
                        hc_raw_tmp.resize(sz);
                        pread_all_fd(gguf.fd, hc_raw_tmp.data(), sz, gguf.data_base + gguf.get_tensor(name).offset);
                        dst.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * Q4_0_BLOCK_BYTES);
                        convert_ggml_mat_to_q4_0(hc_raw_tmp.data(), t, M, K, dst.data(), num_threads);
                    };
                    load_as_q4(p + "hc_attn_down_inject.weight", sz_adi, L.t_hc_adi, HC_LR + HC_MULT, HC_DIM, L.hc_attn_down_inj_ram);
                    load_as_q4(p + "hc_attn_up.weight",          sz_au,  L.t_hc_au,  HC_DIM,          HC_LR,  L.hc_attn_up_ram);
                    load_as_q4(p + "hc_ffn_down_inject.weight",  sz_fdi, L.t_hc_fdi, HC_LR + HC_MULT, HC_DIM, L.hc_ffn_down_inj_ram);
                    load_as_q4(p + "hc_ffn_up.weight",           sz_fu,  L.t_hc_fu,  HC_DIM,          HC_LR,  L.hc_ffn_up_ram);
                } else {
                    L.hc_attn_down_inj_ram.resize(sz_adi); pread_all_fd(gguf.fd, L.hc_attn_down_inj_ram.data(), sz_adi, gguf.data_base + gguf.get_tensor(p + "hc_attn_down_inject.weight").offset);
                    L.hc_attn_up_ram.resize(sz_au);        pread_all_fd(gguf.fd, L.hc_attn_up_ram.data(),       sz_au,  gguf.data_base + gguf.get_tensor(p + "hc_attn_up.weight").offset);
                    L.hc_ffn_down_inj_ram.resize(sz_fdi);  pread_all_fd(gguf.fd, L.hc_ffn_down_inj_ram.data(),  sz_fdi, gguf.data_base + gguf.get_tensor(p + "hc_ffn_down_inject.weight").offset);
                    L.hc_ffn_up_ram.resize(sz_fu);         pread_all_fd(gguf.fd, L.hc_ffn_up_ram.data(),        sz_fu,  gguf.data_base + gguf.get_tensor(p + "hc_ffn_up.weight").offset);
                }
            }
            const uint8_t *dp = dense_base + dense_mem_off[static_cast<std::size_t>(l)];
            if (L.is_full_attn) {
                L.c_attn_q = dp; dp += q35_a2_8l_bytes(8192, 2048);
                L.c_attn_k = dp; dp += q35_a2_8l_bytes(512,  2048);
                L.c_attn_v = dp; dp += q35_a2_8l_bytes(512,  2048);
                L.c_attn_o = dp; dp += q35_a2_8l_bytes(2048, 4096);
            } else {
                L.c_attn_qkv  = dp; dp += q35_a2_8l_bytes(8192, 2048);
                L.c_attn_gate = dp; dp += q35_a2_8l_bytes(4096, 2048);
                L.c_ssm_out   = dp; dp += q35_a2_8l_bytes(2048, 4096);
            }
            L.c_sh_g = dp; dp += q35_a2_8l_bytes(512,  2048);
            L.c_sh_u = dp; dp += q35_a2_8l_bytes(512,  2048);
            L.c_sh_d = dp; dp += q35_a2_8l_bytes(2048, 512);
            if (!use_exact_q8_hc) {
                L.c_hc_attn_down = dp; dp += q35_a2_8l_bytes(256,  8192);
                L.c_hc_attn_up   = dp; dp += q35_a2_8l_bytes(8192, 256);
                L.c_hc_ffn_down  = dp; dp += q35_a2_8l_bytes(256,  8192);
                L.c_hc_ffn_up    = dp;
            } else {
                L.c_hc_attn_down = L.c_hc_attn_up = L.c_hc_ffn_down = L.c_hc_ffn_up = nullptr;
            }

            const uint16_t *order = cache.hot_order(l);
            L.exp_to_slot.fill(-1);
            L.slot_last_used.fill(0);
            L.slot_hits.fill(0);
            L.slot_pinned.fill(0);
            L.exp_profile_hits.fill(0);
            L.lru_clock = 0;
            for (int r = 0; r < N_EXPERTS; ++r) {
                L.exp_to_rank[order[r]] = static_cast<int16_t>(r);
                if (r < hot_experts_per_layer) {
                    L.exp_to_slot[order[r]] = static_cast<int16_t>(r);
                    L.slot_to_exp[static_cast<std::size_t>(r)] = order[r];
                }
            }
        }

        cold_io = std::make_unique<DeltaIoEngine>(cache.direct_fd, 32);
        cold_rx_bufs.clear();
        const std::size_t max_eb = static_cast<std::size_t>(cache.max_expert_bytes());
        for (int i = 0; i < COLD_WAVE; ++i) cold_rx_bufs.emplace_back(max_eb, false, 4096ULL);
    }

    void promote_expert_2q_lru(Qwen4LayerRefs &L, int l, int eid, const uint8_t *src_blob) noexcept {
        if (!pinned_hot_ram || hot_experts_per_layer <= 0 || L.exp_to_slot[static_cast<std::size_t>(eid)] >= 0) return;
        int victim = -1;
        uint32_t best_sc = 0xFFFFFFFFU;
        for (int s = 0; s < hot_experts_per_layer; ++s) {
            if (L.slot_pinned[static_cast<std::size_t>(s)]) continue;
            const uint32_t sc = L.slot_last_used[static_cast<std::size_t>(s)] +
                                static_cast<uint32_t>(std::min<uint16_t>(L.slot_hits[static_cast<std::size_t>(s)], 16)) * 6U;
            if (sc < best_sc) { best_sc = sc; victim = s; }
        }
        if (victim < 0) return;
        const uint16_t evicted = L.slot_to_exp[static_cast<std::size_t>(victim)];
        L.exp_to_slot[evicted] = -1;
        L.slot_to_exp[static_cast<std::size_t>(victim)] = static_cast<uint16_t>(eid);
        L.exp_to_slot[static_cast<std::size_t>(eid)] = static_cast<int16_t>(victim);
        L.slot_last_used[static_cast<std::size_t>(victim)] = ++L.lru_clock;
        L.slot_hits[static_cast<std::size_t>(victim)] = 1;
        const std::size_t eb = static_cast<std::size_t>(cache.layer_expert_bytes(l));
        std::memcpy(hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(victim) * eb, src_blob, eb);
    }

    // Zero-copy cold ingest helpers: claim an evictable hot slot BEFORE issuing O_DIRECT so the
    // NVMe read lands directly in Hugepage hot RAM (no cold_rx_bufs -> hot slot memcpy).
    int pick_hot_victim(const Qwen4LayerRefs &L, const bool *avoid_slot) const noexcept {
        if (!pinned_hot_ram || hot_experts_per_layer <= 0) return -1;
        int victim = -1;
        uint32_t best_sc = 0xFFFFFFFFU;
        for (int s = 0; s < hot_experts_per_layer; ++s) {
            const auto us = static_cast<std::size_t>(s);
            if (L.slot_pinned[us]) continue;
            if (avoid_slot && avoid_slot[us]) continue;
            const uint32_t sc = L.slot_last_used[us] +
                                static_cast<uint32_t>(std::min<uint16_t>(L.slot_hits[us], 16)) * 6U;
            if (sc < best_sc) { best_sc = sc; victim = s; }
        }
        return victim;
    }

    void assign_hot_slot(Qwen4LayerRefs &L, int slot, int eid) noexcept {
        const auto us = static_cast<std::size_t>(slot);
        const int evicted = static_cast<int>(L.slot_to_exp[us]);
        if (evicted != eid) L.exp_to_slot[static_cast<std::size_t>(evicted)] = -1;
        L.slot_to_exp[us] = static_cast<uint16_t>(eid);
        L.exp_to_slot[static_cast<std::size_t>(eid)] = static_cast<int16_t>(slot);
        L.slot_last_used[us] = ++L.lru_clock;
        L.slot_hits[us] = 1;
    }

    // Fast A2-8L Hyper-Connection Mix in SSD_CACHE mode (10.6 ms/tok faster than Q8_0!)
    void run_hc_mix_cached(
        const float *w_norm, const uint8_t *c_down, const uint8_t *c_up,
        const uint8_t *inject_q8, uint32_t t_inj, int l, int sub_dn, int sub_up,
        float *out_mixed, float *out_inject) {
        alignas(32) float xn[HC_DIM], lo[HC_LR], gate[HC_DIM];
        for (int c = 0; c < HC_MULT; ++c) {
            q4_rms_norm_vec(res_hc.data() + c * D_MODEL, w_norm + c * D_MODEL, xn + c * D_MODEL, D_MODEL, rms_eps);
        }
        prepare_a2_4l_tile256_act(xn, HC_DIM, true, q4_layer_seed(l, sub_dn), act_8192, nullptr);
        gemv_a2_8l_tile256_raw(c_down, HC_LR, HC_DIM, act_8192, lo, num_threads);
        gemv_ggml_avx2(inject_q8, t_inj, xn, out_inject, HC_MULT, HC_DIM, 1);
        constexpr float INV_HC = 0.25f;
        for (int i = 0; i < HC_LR; ++i) lo[i] = q4_silu(lo[i] * INV_HC);
        for (int c = 0; c < HC_MULT; ++c) out_inject[c] *= INV_HC;

        prepare_a2_4l_tile256_act(lo, HC_LR, true, q4_layer_seed(l, sub_up), act_256, nullptr);
        gemv_a2_8l_tile256_raw(c_up, HC_DIM, HC_LR, act_256, gate, num_threads);

        std::memset(out_mixed, 0, D_MODEL * sizeof(float));
        for (int c = 0; c < HC_MULT; ++c) {
            const float *xnc = xn + c * D_MODEL;
            const float *gc  = gate + c * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) out_mixed[d] += xnc[d] * q4_sigmoid(gc[d]);
        }
        for (int d = 0; d < D_MODEL; ++d) out_mixed[d] *= INV_HC;
    }

    // Single-token exact forward pass (supports BOTH NATIVE_GGUF calibration & SSD_CACHE fast mode!)
    Qwen4StepStats forward_token(
        int32_t tok_id, int pos, bool compute_logits = true,
        std::vector<Qwen35LayerSmoothScales> *calib_max = nullptr,
        std::array<std::array<uint32_t, N_EXPERTS>, N_LAYERS> *calib_counts = nullptr) {
        const double t0 = now_ms();
        Qwen4StepStats st{};
        assert(pos < max_seq_len);

        if (static_cast<int>(token_history.size()) <= pos) token_history.resize(static_cast<std::size_t>(pos + 1), tok_id);
        token_history[static_cast<std::size_t>(pos)] = tok_id;

        // 1) Fire async NVMe Engram gather (+ parallel User-Engram .engram_delta io_uring!) BEFORE Layer 0 starts!
        if (engram_enabled) {
            int32_t ple_rows[32]{};
            qwen4_ple_hash_rows(ple_cfg, token_history.data(), pos, ple_rows);
            engram_io.submit_async(ple_rows);
        }
        if (user_engram_enabled) {
            const uint64_t ue_hash = user_engram_ngram_hash(token_history.data(), pos, ple_cfg.eos_token_id);
            user_engram_io.submit_async_batch(&ue_hash, 1);
        }

        // 2) Token embedding -> replicate into 4 HC streams
        alignas(32) float emb0[D_MODEL];
        dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(tok_id) * ggml_row_bytes(tok_embd_type, D_MODEL),
                         tok_embd_type, emb0, D_MODEL);
        for (int c = 0; c < HC_MULT; ++c) std::memcpy(res_hc.data() + c * D_MODEL, emb0, D_MODEL * sizeof(float));

        constexpr float DN_Q_SCALE = 1.0f / 11.3137085f;
        constexpr float GQA_SCALE  = 1.0f / 16.0f;
        float cur_engram_alpha = 0.0f;

        for (int l = 0; l < N_LAYERS; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            const Qwen35LayerSmoothScales *sq = (mode == Qwen4RunMode::SSD_CACHE) ? &cache.smooth_scales(l) : nullptr;

            // Layer 1 Engram / PLE injection (+ L2-normalized User-Engram blend BEFORE trained PLE gate!)
            if (L.is_ple && engram_enabled) {
                const double tp0 = now_ms();
                engram_io.wait_and_dequant(ple_emb.data());
                if (user_engram_enabled) {
                    const double tu0 = now_ms();
                    st.user_engram_hits += user_engram_io.wait_and_blend_batch(ple_emb.data(), 1, &st.user_engram_tries);
                    st.user_engram_io_ms += (now_ms() - tu0);
                }
                qwen4_ple_forward_token(
                    ple_emb.data(), res_hc.data(),
                    L.ple_key_ram.data(), L.t_ple_key,
                    L.ple_value_ram.data(), L.t_ple_value,
                    L.ple_norm_key.data(), L.ple_norm_query.data(), L.ple_norm_conv.data(),
                    L.ple_conv1d.data(), ple_conv_state.data(),
                    D_MODEL, HC_MULT, static_cast<int>(ple_cfg.conv_kernel), static_cast<int>(ple_cfg.ngram_size),
                    rms_eps, num_threads, &cur_engram_alpha);
                st.sum_engram_alpha += static_cast<double>(cur_engram_alpha);
                st.engram_alpha_cnt += 1;
                if (engram_prune && ep_alpha_samples.size() < 4096) ep_alpha_samples.push_back(cur_engram_alpha);
                st.ple_ms += (now_ms() - tp0);
            }

            // Pre-Attention 4-Branch Hyper-Connection Mix
            const double th0 = now_ms();
            float attn_inject[HC_MULT]{};
            if (mode == Qwen4RunMode::NATIVE_GGUF) {
                qwen4_hc_mix(res_hc.data(), L.hc_attn_norm.data(),
                             L.hc_attn_down_inj, L.t_hc_adi, nullptr, 0,
                             L.hc_attn_up, L.t_hc_au, nullptr, 0,
                             D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), attn_inject, num_threads);
            } else if (use_exact_q8_hc) {
                if (use_q4_hc) {
                    const float *pr = res_hc.data(); float *pm = mixed_x.data(); float *pi = attn_inject;
                    qwen4_hc_mix_q4_0_batch(&pr, 1, L.hc_attn_norm.data(),
                                            L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                            D_MODEL, HC_MULT, HC_LR, rms_eps, &pm, &pi, num_threads);
                } else {
                    qwen4_hc_mix(res_hc.data(), L.hc_attn_norm.data(),
                                 L.hc_attn_down_inj_ram.data(), L.t_hc_adi, nullptr, 0,
                                 L.hc_attn_up_ram.data(), L.t_hc_au, nullptr, 0,
                                 D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), attn_inject, num_threads);
                }
            } else {
                run_hc_mix_cached(L.hc_attn_norm.data(), L.c_hc_attn_down, L.c_hc_attn_up,
                                  L.hc_attn_inject_q8.data(), L.t_hc_adi, l, 5, 6, mixed_x.data(), attn_inject);
            }
            st.hc_ms += (now_ms() - th0);

            if (capture_dflash_aux && dflash_hook_mode == 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti] + 1) {
                        if (batch_dflash_aux[0].size() != static_cast<std::size_t>(DFLASH_NTGT * D_MODEL)) {
                            batch_dflash_aux[0].resize(static_cast<std::size_t>(DFLASH_NTGT * D_MODEL));
                        }
                        std::memcpy(batch_dflash_aux[0].data() + static_cast<std::size_t>(ti) * D_MODEL,
                                    mixed_x.data(), D_MODEL * sizeof(float));
                    }
                }
            }

            if (calib_max) {
                for (int i = 0; i < D_MODEL; ++i)
                    (*calib_max)[l].inv_s_attn[i] = std::max((*calib_max)[l].inv_s_attn[i], std::fabs(mixed_x[i]));
            }

            const double td0 = now_ms();
            if (!L.is_full_attn) {
                // ---- Gated DeltaNet (30 layers, Qwen4 exact sigmoid output gate!) ----
                // One persistent OpenMP team per DeltaNet layer fuses projections (cache mode),
                // conv1d, Q/K norm, recurrence and ssm_out prepare+GEMM.
                if (mode == Qwen4RunMode::NATIVE_GGUF) {
                    alignas(32) float qkvz[12288];
                    gemv_ggml_avx2(L.attn_qkv_gate, L.t_qkv_gate, mixed_x.data(), qkvz, 12288, D_MODEL, num_threads);
                    std::memcpy(qkv_buf.data(), qkvz, 8192 * sizeof(float));
                    std::memcpy(z_buf.data(), qkvz + 8192, 4096 * sizeof(float));
                }
                alignas(32) float ba_raw[64];
                gemv_ggml_avx2(L.ssm_ba_ram.data(), L.t_ssm_ba, mixed_x.data(), ba_raw, 64, D_MODEL, 1);

                const int dli = dn_idx[static_cast<std::size_t>(l)];
                float *cs0 = dn_conv_state.data() + static_cast<std::size_t>(dli) * 3ULL * 8192ULL;
                float *cs1 = cs0 + 8192;
                float *cs2 = cs0 + 16384;
                const bool fuse_cache = (mode != Qwen4RunMode::NATIVE_GGUF);
                const bool fuse_ssm = fuse_cache && (calib_max == nullptr);
                uint16_t *S_layer = dn_state.data() + static_cast<std::size_t>(dli) * DN_V_HEADS * 16384ULL;

                #pragma omp parallel num_threads(num_threads)
                {
                    if (fuse_cache) {
                        #pragma omp single
                        {
                            prepare_a2_4l_tile256_act(mixed_x.data(), D_MODEL, true, q4_layer_seed(l, 0), act_2048, sq->inv_s_attn);
                        }
                        constexpr int n_rb_qkv = 8192 / 16;
                        constexpr int n_rb_gate = 4096 / 16;
                        #pragma omp for schedule(static)
                        for (int idx = 0; idx < n_rb_qkv + n_rb_gate; ++idx) {
                            if (idx < n_rb_qkv) {
                                gemv_a2_8l_tile256_one_rb(L.c_attn_qkv, idx, n_rb_qkv, D_MODEL, act_2048, qkv_buf.data());
                            } else {
                                gemv_a2_8l_tile256_one_rb(L.c_attn_gate, idx - n_rb_qkv, n_rb_gate, D_MODEL, act_2048, z_buf.data());
                            }
                        }
                    }

                    // Parallel causal conv1d (256-channel strips) + state update
                    #pragma omp for schedule(static)
                    for (int c0 = 0; c0 < 8192; c0 += 256) {
                        alignas(32) float s0[256], s1[256], s2[256];
                        std::memcpy(s0, cs0 + c0, 256 * sizeof(float));
                        std::memcpy(s1, cs1 + c0, 256 * sizeof(float));
                        std::memcpy(s2, cs2 + c0, 256 * sizeof(float));
                        const float *tw0 = L.ssm_conv1d_t.data();
                        const float *tw1 = tw0 + 8192;
                        const float *tw2 = tw1 + 8192;
                        const float *tw3 = tw2 + 8192;
                        for (int i = 0; i < 256; i += 8) {
                            const int off = c0 + i;
                            const __m256 cur = _mm256_loadu_ps(qkv_buf.data() + off);
                            const __m256 v0 = _mm256_load_ps(s0 + i);
                            const __m256 v1 = _mm256_load_ps(s1 + i);
                            const __m256 v2 = _mm256_load_ps(s2 + i);
                            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(tw1 + off), v1);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw0 + off), v0, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw2 + off), v2, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw3 + off), cur, acc);
                            _mm256_store_ps(s0 + i, v1);
                            _mm256_store_ps(s1 + i, v2);
                            _mm256_store_ps(s2 + i, cur);
                            _mm256_storeu_ps(qkv_buf.data() + off, q4_silu_avx2(acc));
                        }
                        std::memcpy(cs0 + c0, s0, 256 * sizeof(float));
                        std::memcpy(cs1 + c0, s1, 256 * sizeof(float));
                        std::memcpy(cs2 + c0, s2, 256 * sizeof(float));
                    }

                    float *Q_base = qkv_buf.data(), *K_base = qkv_buf.data() + 2048, *V_base = qkv_buf.data() + 4096;
                    #pragma omp for schedule(static)
                    for (int h = 0; h < DN_QK_HEADS; ++h) {
                        float *qh = Q_base + h * DN_HDIM, *kh = K_base + h * DN_HDIM;
                        double nq = 0.0, nk = 0.0;
                        for (int d = 0; d < DN_HDIM; ++d) { nq += qh[d] * qh[d]; nk += kh[d] * kh[d]; }
                        const float iq = DN_Q_SCALE / static_cast<float>(std::sqrt(nq + static_cast<double>(rms_eps)));
                        const float ik = 1.0f / static_cast<float>(std::sqrt(nk + static_cast<double>(rms_eps)));
                        for (int d = 0; d < DN_HDIM; ++d) { qh[d] *= iq; kh[d] *= ik; }
                    }

                    #pragma omp for schedule(static)
                    for (int vh = 0; vh < DN_V_HEADS; ++vh) {
                        const int qkh = vh % DN_QK_HEADS;
                        const float *qh = Q_base + qkh * DN_HDIM, *kh = K_base + qkh * DN_HDIM;
                        const float *vh_p = V_base + vh * DN_HDIM, *zh = z_buf.data() + vh * DN_HDIM;
                        float *oh = dn_out.data() + vh * DN_HDIM;
                        uint16_t *S = S_layer + static_cast<std::size_t>(vh) * 16384ULL;
                        const float beta  = q4_sigmoid(ba_raw[vh]);
                        const float alpha = ba_raw[DN_V_HEADS + vh];
                        const float sp = (alpha + L.ssm_dt_bias[vh] > 20.0f) ? (alpha + L.ssm_dt_bias[vh]) : std::log1p(std::exp(alpha + L.ssm_dt_bias[vh]));
                        const float decay = std::exp(L.ssm_a[vh] * sp);
                        const __m256 vdec = _mm256_set1_ps(decay);
                        alignas(32) float sr_f[DN_HDIM];
                        for (int r = 0; r < DN_HDIM; ++r) {
                            uint16_t *Sr = S + static_cast<std::size_t>(r) * DN_HDIM;
                            __m256 mkv = _mm256_setzero_ps();
                            for (int c = 0; c < DN_HDIM; c += 8) {
                                const __m256 sv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sr + c))), vdec);
                                _mm256_store_ps(sr_f + c, sv);
                                mkv = _mm256_fmadd_ps(sv, _mm256_loadu_ps(kh + c), mkv);
                            }
                            const float delta = beta * (vh_p[r] - hsum256_ps_qk(mkv));
                            const __m256 vdel = _mm256_set1_ps(delta);
                            __m256 mo = _mm256_setzero_ps();
                            for (int c = 0; c < DN_HDIM; c += 8) {
                                const __m256 sv = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh + c), _mm256_load_ps(sr_f + c));
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr + c), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                                mo = _mm256_fmadd_ps(sv, _mm256_loadu_ps(qh + c), mo);
                            }
                            oh[r] = hsum256_ps_qk(mo);
                        }
                        // Qwen4 exact gated norm: rms_norm(oh, ssm_norm) * sigmoid(z) (NOT silu!)
                        q4_rms_norm_vec(oh, L.ssm_norm.data(), oh, DN_HDIM, rms_eps);
                        for (int r = 0; r < DN_HDIM; r += 8) {
                            _mm256_storeu_ps(oh + r, _mm256_mul_ps(_mm256_loadu_ps(oh + r), q4_sigmoid_avx2(_mm256_loadu_ps(zh + r))));
                        }
                    }

                    if (fuse_ssm) {
                        #pragma omp single
                        {
                            prepare_a2_4l_tile256_act(dn_out.data(), 4096, true, q4_layer_seed(l, 1), act_4096, sq->inv_s_out);
                        }
                        constexpr int n_rb_out = D_MODEL / 16;
                        #pragma omp for schedule(static)
                        for (int rb = 0; rb < n_rb_out; ++rb) {
                            gemv_a2_8l_tile256_one_rb(L.c_ssm_out, rb, n_rb_out, 4096, act_4096, blk_out.data());
                        }
                    }
                }

                if (calib_max) {
                    for (int i = 0; i < 4096; ++i)
                        (*calib_max)[l].inv_s_out[i] = std::max((*calib_max)[l].inv_s_out[i], std::fabs(dn_out[i]));
                }
                if (!fuse_ssm) {
                    if (mode == Qwen4RunMode::NATIVE_GGUF) {
                        gemv_ggml_avx2(L.ssm_out, L.t_ssm_out, dn_out.data(), blk_out.data(), D_MODEL, 4096, num_threads);
                    } else {
                        prepare_a2_4l_tile256_act(dn_out.data(), 4096, true, q4_layer_seed(l, 1), act_4096, sq->inv_s_out);
                        gemv_a2_8l_tile256_raw(L.c_ssm_out, D_MODEL, 4096, act_4096, blk_out.data(), num_threads);
                    }
                }
            } else {
                // ---- Qwen Sparse Attention (QSA, 10 layers) ----
                const int gqi = gqa_idx[static_cast<std::size_t>(l)];
                if (mode == Qwen4RunMode::NATIVE_GGUF) {
                    gemv_ggml_avx2(L.attn_q, L.t_q, mixed_x.data(), q_full.data(), 8192, D_MODEL, num_threads);
                    gemv_ggml_avx2(L.attn_k, L.t_k, mixed_x.data(), k_buf.data(),  512,  D_MODEL, num_threads);
                    gemv_ggml_avx2(L.attn_v, L.t_v, mixed_x.data(), v_buf.data(),  512,  D_MODEL, num_threads);
                }
                alignas(32) float q_cur[4096], g_cur[4096];
                std::vector<int> sel_pos;
                int8_t   *kc = k_cache[static_cast<std::size_t>(gqi)].data();
                int8_t   *vc = v_cache[static_cast<std::size_t>(gqi)].data();
                uint16_t *ks = k_scale[static_cast<std::size_t>(gqi)].data();
                uint16_t *vs = v_scale[static_cast<std::size_t>(gqi)].data();
                const bool fuse_qsa_proj = (mode != Qwen4RunMode::NATIVE_GGUF);
                const bool fuse_qsa_o = fuse_qsa_proj && (calib_max == nullptr);

                #pragma omp parallel num_threads(num_threads)
                {
                    if (fuse_qsa_proj) {
                        #pragma omp single
                        {
                            prepare_a2_4l_tile256_act(mixed_x.data(), D_MODEL, true, q4_layer_seed(l, 0), act_2048, sq->inv_s_attn);
                        }
                        constexpr int n_rb_q = 8192 / 16;
                        constexpr int n_rb_k = 512 / 16;
                        constexpr int n_rb_v = 512 / 16;
                        #pragma omp for schedule(static)
                        for (int idx = 0; idx < n_rb_q + n_rb_k + n_rb_v; ++idx) {
                            if (idx < n_rb_q) {
                                gemv_a2_8l_tile256_one_rb(L.c_attn_q, idx, n_rb_q, D_MODEL, act_2048, q_full.data());
                            } else if (idx < n_rb_q + n_rb_k) {
                                gemv_a2_8l_tile256_one_rb(L.c_attn_k, idx - n_rb_q, n_rb_k, D_MODEL, act_2048, k_buf.data());
                            } else {
                                gemv_a2_8l_tile256_one_rb(L.c_attn_v, idx - n_rb_q - n_rb_k, n_rb_v, D_MODEL, act_2048, v_buf.data());
                            }
                        }
                    }
                    #pragma omp single
                    {
                        for (int h = 0; h < GQA_Q_HEADS; ++h) {
                            const float *src = q_full.data() + static_cast<std::size_t>(h) * 512ULL;
                            q4_rms_norm_vec(src, L.attn_q_norm.data(), q_cur + h * GQA_HDIM, GQA_HDIM, rms_eps);
                            std::memcpy(g_cur + h * GQA_HDIM, src + GQA_HDIM, GQA_HDIM * sizeof(float));
                        }
                        for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                            float *kh = k_buf.data() + kvh * GQA_HDIM;
                            q4_rms_norm_vec(kh, L.attn_k_norm.data(), kh, GQA_HDIM, rms_eps);
                        }
                        apply_partial_rope_neox(q_cur, GQA_Q_HEADS, GQA_HDIM, pos);
                        apply_partial_rope_neox(k_buf.data(), GQA_KV_HEADS, GQA_HDIM, pos);

                        for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                            const std::size_t head_slot = static_cast<std::size_t>(pos) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                            kv_probe.observe(k_buf.data() + kvh * GQA_HDIM, GQA_HDIM);
                            q4_quantize_kv_head_i8(k_buf.data() + kvh * GQA_HDIM, kc + head_slot * GQA_HDIM, &ks[head_slot], GQA_HDIM);
                            q4_quantize_kv_head_i8(v_buf.data() + kvh * GQA_HDIM, vc + head_slot * GQA_HDIM, &vs[head_slot], GQA_HDIM);
                        }

                        if (max_seq_len > QSA_TOP_K) {
                            float    *kr = idx_k_raw[static_cast<std::size_t>(gqi)].data();
                            uint16_t *kp = idx_k_pool[static_cast<std::size_t>(gqi)].data();
                            gemv_ggml_avx2(L.idx_k_proj_ram.data(), L.t_idx_k, mixed_x.data(), kr + static_cast<std::size_t>(pos & 7) * QSA_IDX_DIM, QSA_IDX_DIM, D_MODEL, 1);
                            if ((pos + 1) % QSA_KPOOL == 0) {
                                const int blk = pos / QSA_KPOOL;
                                alignas(32) float pool_f[QSA_IDX_DIM]{};
                                for (int j = 0; j < QSA_KPOOL; ++j) {
                                    const float *s2 = kr + static_cast<std::size_t>((blk * QSA_KPOOL + j) & 7) * QSA_IDX_DIM;
                                    for (int d = 0; d < QSA_IDX_DIM; ++d) pool_f[d] += s2[d] * (1.0f / QSA_KPOOL);
                                }
                                q4_rms_norm_vec(pool_f, L.idx_k_norm.data(), pool_f, QSA_IDX_DIM, rms_eps);
                                apply_partial_rope_neox(pool_f, 1, QSA_IDX_DIM, blk * QSA_KPOOL);
                                q4_f32_to_f16_vec(pool_f, kp + static_cast<std::size_t>(blk) * QSA_IDX_DIM, QSA_IDX_DIM);
                            }
                            if (pos + 1 > QSA_TOP_K) {
                                alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];
                                gemv_ggml_avx2(L.idx_q_proj_ram.data(), L.t_idx_q, mixed_x.data(), qi, QSA_IDX_H * QSA_IDX_DIM, D_MODEL, 1);
                                for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi + h * QSA_IDX_DIM, L.idx_q_norm.data(), qi + h * QSA_IDX_DIM, QSA_IDX_DIM, rms_eps);
                                apply_partial_rope_neox(qi, QSA_IDX_H, QSA_IDX_DIM, pos);
                                qwen4_qsa_select_tokens_f16(qi, kp, pos, QSA_KPOOL, QSA_TOP_K, QSA_IDX_H, QSA_IDX_DIM, sel_pos);
                            }
                        }
                    }

                    const bool use_sparse = !sel_pos.empty();
                    const int n_att = use_sparse ? static_cast<int>(sel_pos.size()) : (pos + 1);
                    #pragma omp for schedule(static)
                    for (int grp = 0; grp < GQA_Q_HEADS / 4; ++grp) {
                        const int h0 = grp * 4;
                        const float *qhs[4], *ghs[4];
                        float *ohs[4];
                        for (int gg = 0; gg < 4; ++gg) {
                            qhs[gg] = q_cur + (h0 + gg) * GQA_HDIM;
                            ghs[gg] = g_cur + (h0 + gg) * GQA_HDIM;
                            ohs[gg] = attn_out.data() + (h0 + gg) * GQA_HDIM;
                        }
                        qwen4_qsa_f32_i8_gqa4(qhs, ghs, kc, ks, vc, vs, h0 / 8, GQA_KV_HEADS, GQA_HDIM,
                                              GQA_SCALE, use_sparse ? sel_pos.data() : nullptr, n_att, 0, ohs);
                    }

                    if (fuse_qsa_o) {
                        #pragma omp single
                        {
                            prepare_a2_4l_tile256_act(attn_out.data(), 4096, true, q4_layer_seed(l, 1), act_4096, sq->inv_s_out);
                        }
                        constexpr int n_rb_o = D_MODEL / 16;
                        #pragma omp for schedule(static)
                        for (int rb = 0; rb < n_rb_o; ++rb) {
                            gemv_a2_8l_tile256_one_rb(L.c_attn_o, rb, n_rb_o, 4096, act_4096, blk_out.data());
                        }
                    }
                }

                if (calib_max) {
                    for (int i = 0; i < 4096; ++i)
                        (*calib_max)[l].inv_s_out[i] = std::max((*calib_max)[l].inv_s_out[i], std::fabs(attn_out[i]));
                }
                if (!fuse_qsa_o) {
                    if (mode == Qwen4RunMode::NATIVE_GGUF) {
                        gemv_ggml_avx2(L.attn_o, L.t_o, attn_out.data(), blk_out.data(), D_MODEL, 4096, num_threads);
                    } else {
                        prepare_a2_4l_tile256_act(attn_out.data(), 4096, true, q4_layer_seed(l, 1), act_4096, sq->inv_s_out);
                        gemv_a2_8l_tile256_raw(L.c_attn_o, D_MODEL, 4096, act_4096, blk_out.data(), num_threads);
                    }
                }
            }
            st.dense_ms += (now_ms() - td0);

            // Post-Attention HC Combine + Pre-FFN HC Mix
            const double th1 = now_ms();
            qwen4_hc_combine(res_hc.data(), blk_out.data(), attn_inject, D_MODEL, HC_MULT);
            float ffn_inject[HC_MULT]{};
            if (mode == Qwen4RunMode::NATIVE_GGUF) {
                qwen4_hc_mix(res_hc.data(), L.hc_ffn_norm.data(),
                             L.hc_ffn_down_inj, L.t_hc_fdi, nullptr, 0,
                             L.hc_ffn_up, L.t_hc_fu, nullptr, 0,
                             D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), ffn_inject, num_threads);
            } else if (use_exact_q8_hc) {
                if (use_q4_hc) {
                    const float *pr = res_hc.data(); float *pm = mixed_x.data(); float *pi = ffn_inject;
                    qwen4_hc_mix_q4_0_batch(&pr, 1, L.hc_ffn_norm.data(),
                                            L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                            D_MODEL, HC_MULT, HC_LR, rms_eps, &pm, &pi, num_threads);
                } else {
                    qwen4_hc_mix(res_hc.data(), L.hc_ffn_norm.data(),
                                 L.hc_ffn_down_inj_ram.data(), L.t_hc_fdi, nullptr, 0,
                                 L.hc_ffn_up_ram.data(), L.t_hc_fu, nullptr, 0,
                                 D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), ffn_inject, num_threads);
                }
            } else {
                run_hc_mix_cached(L.hc_ffn_norm.data(), L.c_hc_ffn_down, L.c_hc_ffn_up,
                                  L.hc_ffn_inject_q8.data(), L.t_hc_fdi, l, 7, 8, mixed_x.data(), ffn_inject);
            }
            st.hc_ms += (now_ms() - th1);

            if (calib_max) {
                for (int i = 0; i < D_MODEL; ++i)
                    (*calib_max)[l].inv_s_moe[i] = std::max((*calib_max)[l].inv_s_moe[i], std::fabs(mixed_x[i]));
            }

            // ---- MoE FFN (256 experts: 8 routed + 1 shared) ----
            const double tm0 = now_ms();
            float rlog[N_EXPERTS];
            gemv_q8_0_vnni(L.router_q8.data(), mixed_x.data(), rlog, N_EXPERTS, D_MODEL, num_threads);
            float rmax = rlog[0];
            for (int e = 1; e < N_EXPERTS; ++e) if (rlog[e] > rmax) rmax = rlog[e];
            float rsum = 0.0f;
            for (int e = 0; e < N_EXPERTS; ++e) { rlog[e] = std::exp(rlog[e] - rmax); rsum += rlog[e]; }
            std::pair<float, int> top8[N_EXPERTS];
            for (int e = 0; e < N_EXPERTS; ++e) top8[e] = {rlog[e] / rsum, e};
            std::partial_sort(top8, top8 + TOP_K, top8 + N_EXPERTS, [](const auto &a, const auto &b) { return a.first > b.first; });
            int top_e[TOP_K]; float top_w[TOP_K];
            int k_act = select_moe_top_p(top8, top_e, top_w, calib_counts == nullptr && mode == Qwen4RunMode::SSD_CACHE);
            if (engram_prune && calib_counts == nullptr && mode == Qwen4RunMode::SSD_CACHE &&
                l >= 3 && l < N_LAYERS - 3) {
                if (k_act >= TOP_K && top_w[0] > 1e-12f && ep_w7_ratio_samples.size() < 32768) {
                    ep_w7_ratio_samples.push_back(top_w[TOP_K - 1] / top_w[0]);
                }
                k_act = apply_engram_gated_pruning(
                    top_e, top_w, k_act, L.exp_to_slot.data(), L.slot_pinned.data(),
                    cur_engram_alpha, engram_prune_alpha,
                    engram_prune_cold_ratio, engram_prune_hot_ratio, engram_prune_min_k,
                    &st.engram_pruned_cold, &st.engram_pruned_hot);
            }
            st.active_experts += k_act;
            if (calib_counts) {
                for (int k = 0; k < k_act; ++k) (*calib_counts)[l][top_e[k]]++;
            }

            float sh_dot = 0.0f;
            for (int k = 0; k < D_MODEL; ++k) sh_dot += L.shexp_gate_w[k] * mixed_x[k];
            const float sh_gate = q4_sigmoid(sh_dot);
            std::memset(moe_acc.data(), 0, D_MODEL * sizeof(float));

            if (mode == Qwen4RunMode::NATIVE_GGUF) {
                gemv_ggml_avx2(L.sh_g, L.t_sh_g, mixed_x.data(), sh_g_out.data(), MOE_INTER, D_MODEL, num_threads);
                gemv_ggml_avx2(L.sh_u, L.t_sh_u, mixed_x.data(), sh_u_out.data(), MOE_INTER, D_MODEL, num_threads);
                for (int i = 0; i < MOE_INTER; ++i) sh_mid[i] = q4_silu(sh_g_out[i]) * sh_u_out[i];
                if (calib_max) {
                    for (int i = 0; i < MOE_INTER; ++i)
                        (*calib_max)[l].inv_s_shexp_dn[i] = std::max((*calib_max)[l].inv_s_shexp_dn[i], std::fabs(sh_mid[i]));
                }
                gemv_ggml_avx2(L.sh_d, L.t_sh_d, sh_mid.data(), sh_out.data(), D_MODEL, MOE_INTER, num_threads);
                for (int i = 0; i < D_MODEL; ++i) moe_acc[i] = sh_gate * sh_out[i];

                for (int k = 0; k < TOP_K; ++k) {
                    const int eid = top_e[k];
                    gemv_ggml_avx2(L.exps_g + static_cast<std::size_t>(eid) * L.exp_g_stride, L.t_exps_g, mixed_x.data(), sh_g_out.data(), MOE_INTER, D_MODEL, num_threads);
                    gemv_ggml_avx2(L.exps_u + static_cast<std::size_t>(eid) * L.exp_u_stride, L.t_exps_u, mixed_x.data(), sh_u_out.data(), MOE_INTER, D_MODEL, num_threads);
                    for (int i = 0; i < MOE_INTER; ++i) sh_mid[i] = q4_silu(sh_g_out[i]) * sh_u_out[i];
                    if (calib_max) {
                        for (int i = 0; i < MOE_INTER; ++i)
                            (*calib_max)[l].inv_s_exp_dn[i] = std::max((*calib_max)[l].inv_s_exp_dn[i], std::fabs(sh_mid[i]));
                    }
                    gemv_ggml_avx2(L.exps_d + static_cast<std::size_t>(eid) * L.exp_d_stride, L.t_exps_d, sh_mid.data(), sh_out.data(), D_MODEL, MOE_INTER, num_threads);
                    const float w = top_w[k];
                    for (int i = 0; i < D_MODEL; ++i) moe_acc[i] += w * sh_out[i];
                }
                st.moe_cpu_ms += (now_ms() - tm0);
            } else {
                // SSD_CACHE Tiered (A2-8L edges + HYBRID_25B core) + 2Q-LRU + 1-Barrier 9-Expert Pool + Async io_uring!
                const bool is_a28_layer = cache.layer_is_a2_8l(l);
                const std::size_t layer_eb = static_cast<std::size_t>(cache.layer_expert_bytes(l));
                int hot_idx[TOP_K], cold_idx[TOP_K], n_hot = 0, n_cold = 0;
                int cold_slot[TOP_K];
                for (int k = 0; k < TOP_K; ++k) cold_slot[k] = -1;
                std::vector<IoReadReq> reqs;
                bool avoid_slot[256]{};
                for (int k = 0; k < k_act; ++k) {
                    const int eid = top_e[k];
                    L.exp_profile_hits[static_cast<std::size_t>(eid)]++;
                    const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                    if (slot >= 0) {
                        hot_idx[n_hot++] = k;
                        avoid_slot[static_cast<std::size_t>(slot)] = true;
                        st.hot_expert_hits++;
                        L.slot_last_used[static_cast<std::size_t>(slot)] = ++L.lru_clock;
                        if (L.slot_hits[static_cast<std::size_t>(slot)] < 65000) L.slot_hits[static_cast<std::size_t>(slot)]++;
                    } else {
                        cold_idx[n_cold++] = k;
                        st.cold_expert_reads++;
                    }
                }
                if (n_cold > 0) {
                    reqs.reserve(static_cast<std::size_t>(n_cold));
                    const uint8_t *hot_base = pinned_hot_ram ? hot_exp_ram[static_cast<std::size_t>(l)].data() : nullptr;
                    for (int ci = 0; ci < n_cold; ++ci) {
                        const int eid = top_e[cold_idx[ci]];
                        const int rnk = L.exp_to_rank[static_cast<std::size_t>(eid)];
                        const int slot = hot_base ? pick_hot_victim(L, avoid_slot) : -1;
                        uint8_t *dst;
                        if (slot >= 0) {
                            cold_slot[ci] = slot;
                            avoid_slot[static_cast<std::size_t>(slot)] = true;
                            assign_hot_slot(L, slot, eid);
                            dst = const_cast<uint8_t *>(hot_base) + static_cast<std::size_t>(slot) * layer_eb;
                        } else {
                            dst = cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                        }
                        reqs.push_back({cache.expert_file_offset(l, rnk), dst, layer_eb});
                    }
                    cold_io->submit_batch(reqs);
                }

                prepare_a2_4l_tile256_act(mixed_x.data(), D_MODEL, true, q4_layer_seed(l, 2), act_2048, sq->inv_s_moe);

                // Fused 1-Barrier 9-Expert Pool (1 Shared + up to 8 Hot experts in parallel across 3 cores!)
                // Canonical per-rank accumulation slots: bit-exact with batch and independent of hot/cold split/threads.
                const int n_jobs = 1 + n_hot;
                const int nt = std::clamp(num_threads, 1, MAX_THREADS);
                float *mterms = moe_terms.data();
                if (k_act < TOP_K) {
                    std::memset(mterms, 0, static_cast<std::size_t>(TOP_K + 1) * D_MODEL * sizeof(float));
                }

                #pragma omp parallel num_threads(nt) if (nt > 1 && n_jobs >= 2)
                {
                    const int tid = omp_get_thread_num();
                    auto &loc_512 = thread_act_512[static_cast<std::size_t>(tid)];
                    alignas(32) float eg[MOE_INTER], eu[MOE_INTER], em[MOE_INTER], eo[D_MODEL];
                    #pragma omp for schedule(static, 1)
                    for (int ji = 0; ji < n_jobs; ++ji) {
                        if (ji == 0) {
                            gemv_a2_8l_tile256_raw(L.c_sh_g, MOE_INTER, D_MODEL, act_2048, eg, 1);
                            gemv_a2_8l_tile256_raw(L.c_sh_u, MOE_INTER, D_MODEL, act_2048, eu, 1);
                            for (int i = 0; i < MOE_INTER; ++i) em[i] = q4_silu(eg[i]) * eu[i];
                            prepare_a2_4l_tile256_act(em, MOE_INTER, true, q4_layer_seed(l, 3), loc_512, sq->inv_s_shexp_dn);
                            gemv_a2_8l_tile256_raw(L.c_sh_d, D_MODEL, MOE_INTER, loc_512, eo, 1);
                            for (int i = 0; i < D_MODEL; ++i) mterms[i] = sh_gate * eo[i];
                        } else {
                            const int k = hot_idx[ji - 1];
                            const int slot = L.exp_to_slot[static_cast<std::size_t>(top_e[k])];
                            const uint8_t *ep = hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(slot) * layer_eb;
                            if (is_a28_layer) {
                                gemv_a2_8l_tile256_raw(ep, MOE_INTER, D_MODEL, act_2048, eg, 1);
                                gemv_a2_8l_tile256_raw(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, act_2048, eu, 1);
                            } else {
                                gemv_a2_4l_tile256_raw(ep, MOE_INTER, D_MODEL, act_2048, eg, 1);
                                gemv_a2_4l_tile256_raw(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, act_2048, eu, 1);
                            }
                            for (int i = 0; i < MOE_INTER; ++i) em[i] = q4_silu(eg[i]) * eu[i];
                            if (probe_teal) record_teal_probe(em, MOE_INTER);
                            prepare_a2_4l_tile256_act(em, MOE_INTER, true, q4_layer_seed(l, 4), loc_512, sq->inv_s_exp_dn);
                            const std::size_t dn_off = is_a28_layer
                                ? (Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES)
                                : (Q35_EXPERT_H25_GATE_BYTES   + Q35_EXPERT_H25_UP_BYTES);
                            gemv_a2_8l_tile256_raw(ep + dn_off, D_MODEL, MOE_INTER, loc_512, eo, 1);
                            const float w = top_w[k];
                            float *term = mterms + static_cast<std::size_t>(k + 1) * D_MODEL;
                            for (int i = 0; i < D_MODEL; ++i) term[i] = w * eo[i];
                        }
                    }
                }
                double io_this = 0.0;
                if (n_cold > 0) {
                    const double tw0 = now_ms();
                    cold_io->wait_batch();
                    io_this = now_ms() - tw0;
                    const std::size_t dn_off = is_a28_layer
                        ? (Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES)
                        : (Q35_EXPERT_H25_GATE_BYTES   + Q35_EXPERT_H25_UP_BYTES);
                    for (int ci = 0; ci < n_cold; ++ci) {
                        const int k = cold_idx[ci];
                        const int slot = cold_slot[ci];
                        const uint8_t *ep = (slot >= 0)
                            ? (hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(slot) * layer_eb)
                            : cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                        if (is_a28_layer) {
                            gemv_a2_8l_tile256_raw(ep, MOE_INTER, D_MODEL, act_2048, sh_g_out.data(), num_threads);
                            gemv_a2_8l_tile256_raw(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, act_2048, sh_u_out.data(), num_threads);
                        } else {
                            gemv_a2_4l_tile256_raw(ep, MOE_INTER, D_MODEL, act_2048, sh_g_out.data(), num_threads);
                            gemv_a2_4l_tile256_raw(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, act_2048, sh_u_out.data(), num_threads);
                        }
                        for (int i = 0; i < MOE_INTER; ++i) sh_mid[i] = q4_silu(sh_g_out[i]) * sh_u_out[i];
                        if (probe_teal) record_teal_probe(sh_mid.data(), MOE_INTER);
                        prepare_a2_4l_tile256_act(sh_mid.data(), MOE_INTER, true, q4_layer_seed(l, 4), act_512, sq->inv_s_exp_dn);
                        gemv_a2_8l_tile256_raw(ep + dn_off, D_MODEL, MOE_INTER, act_512, sh_out.data(), num_threads);
                        const float w = top_w[k];
                        float *term = mterms + static_cast<std::size_t>(k + 1) * D_MODEL;
                        for (int i = 0; i < D_MODEL; ++i) term[i] = w * sh_out[i];
                        if (slot < 0) promote_expert_2q_lru(L, l, top_e[k], ep);
                    }
                }
                for (int slot = 0; slot <= TOP_K; ++slot) {
                    const float *term = mterms + static_cast<std::size_t>(slot) * D_MODEL;
                    for (int i = 0; i < D_MODEL; ++i) moe_acc[i] += term[i];
                }
                st.io_wait_ms += io_this;
                st.moe_cpu_ms += (now_ms() - tm0) - io_this;
                if (pos > 0 && (pos & 63) == 0) {
                    for (int s = 0; s < hot_experts_per_layer; ++s) L.slot_hits[static_cast<std::size_t>(s)] >>= 1;
                }
            }

            // Post-FFN HC Combine
            const double th2 = now_ms();
            qwen4_hc_combine(res_hc.data(), moe_acc.data(), ffn_inject, D_MODEL, HC_MULT);
            st.hc_ms += (now_ms() - th2);

            if (capture_dflash_aux && dflash_hook_mode > 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti]) {
                        if (batch_dflash_aux[0].size() != static_cast<std::size_t>(DFLASH_NTGT * D_MODEL)) {
                            batch_dflash_aux[0].resize(static_cast<std::size_t>(DFLASH_NTGT * D_MODEL));
                        }
                        float *dst = batch_dflash_aux[0].data() + static_cast<std::size_t>(ti) * D_MODEL;
                        if (dflash_hook_mode == 2) {
                            std::memcpy(dst, res_hc.data(), D_MODEL * sizeof(float));
                        } else {
                            for (int d = 0; d < D_MODEL; ++d) {
                                dst[d] = 0.25f * (res_hc[d] + res_hc[D_MODEL + d] + res_hc[2 * D_MODEL + d] + res_hc[3 * D_MODEL + d]);
                            }
                        }
                    }
                }
            }
        }

        // Save trunk residual before final HC head mixer (exact input h for MTP blk.40!)
        std::memcpy(last_trunk_h.data(), res_hc.data(), HC_DIM * sizeof(float));
        std::memcpy(batch_h_nextn[0].data(), res_hc.data(), HC_DIM * sizeof(float));
        has_last_trunk_h = true;

        // 3) Final HC Head Mixer (replaces output_norm!) + lm_head
        if (compute_logits) {
            const double tlm0 = now_ms();
            qwen4_hc_mix(res_hc.data(), hc_head_norm.data(), nullptr, 0,
                         hc_head_down_ram.data(), t_hc_hd, hc_head_up_ram.data(), t_hc_hu,
                         nullptr, 0, D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), nullptr, num_threads);
            if (lm_single_argmax_only && output_type == 14 && use_1bit_lm_head && lm_1bit_sieve.loaded) {
                lm_single_argmax = lm_1bit_sieve.forward_q6k_1bit_sieve_argmax(output_ram.data(), mixed_x.data(), num_threads, sieve_k_cand);
            } else if (use_1bit_lm_head && lm_1bit_sieve.loaded) {
                if (output_type == 8) {
                    lm_1bit_sieve.forward_q8_0_1bit_sieve(output_ram.data(), mixed_x.data(), logits.data(), num_threads, sieve_k_cand);
                } else {
                    lm_1bit_sieve.forward_q6k_1bit_sieve(output_ram.data(), mixed_x.data(), logits.data(), num_threads, sieve_k_cand);
                }
            } else {
                gemv_ggml_avx2(output_ram.data(), output_type, mixed_x.data(), logits.data(), vocab_size, D_MODEL, num_threads);
            }
            st.lm_head_ms = now_ms() - tlm0;
        }
        st.total_ms = now_ms() - t0;
        if (prefill_prof.enabled) {
            prefill_prof.cpu_hc_ms      += st.hc_ms;
            prefill_prof.moe_io_wait_ms += st.io_wait_ms;
            prefill_prof.moe_cpu_ms     += st.moe_cpu_ms;
            prefill_prof.lm_head_ms     += st.lm_head_ms;
            prefill_prof.sample_hw();
        }
        return st;
    }

    int32_t argmax_logits_ptr(const float *lp) const noexcept {
        int32_t best = 0; float bv = lp[0];
        for (int i = 1; i < vocab_size; ++i) { if (lp[i] > bv) { bv = lp[i]; best = i; } }
        return best;
    }

    int32_t argmax_logit() const noexcept { return argmax_logits_ptr(logits.data()); }

    void run_lm_head(const float *emb, float *out_logits, int k_cand_override = 0) {
        const int kc = (k_cand_override > 0) ? k_cand_override : sieve_k_cand;
        if (use_1bit_lm_head && lm_1bit_sieve.loaded) {
            if (output_type == 8) {
                lm_1bit_sieve.forward_q8_0_1bit_sieve(output_ram.data(), emb, out_logits, num_threads, kc);
            } else {
                lm_1bit_sieve.forward_q6k_1bit_sieve(output_ram.data(), emb, out_logits, num_threads, kc);
            }
        } else {
            gemv_ggml_avx2(output_ram.data(), output_type, emb, out_logits, vocab_size, D_MODEL, num_threads);
        }
    }

    void run_lm_head_batch(const float * const *embs, int B, float * const *out_logits, int k_cand_override = 0) {
        const int kc = (k_cand_override > 0) ? k_cand_override : sieve_k_cand;
        if (B > 1 && use_1bit_lm_head && lm_1bit_sieve.loaded) {
            if (output_type == 8) {
                lm_1bit_sieve.forward_q8_0_1bit_sieve_batch(output_ram.data(), embs, B, out_logits, num_threads, kc);
                return;
            }
            if (output_type == 14) {
                lm_1bit_sieve.forward_q6k_1bit_sieve_batch(output_ram.data(), embs, B, out_logits, num_threads, kc);
                return;
            }
        }
        for (int b = 0; b < B; ++b) run_lm_head(embs[b], out_logits[b], kc);
    }

    bool draft_compact_available() const noexcept {
        return use_1bit_lm_head && output_type == 14 && lm_1bit_sieve.loaded;
    }

    int32_t run_lm_head_draft_topk(const float *emb, int k_cand_override = 256) {
        const int kc = (k_cand_override > 0) ? k_cand_override : 256;
        auto &sieve = (use_fr_spec_draft && lm_1bit_sieve_draft.loaded) ? lm_1bit_sieve_draft : lm_1bit_sieve;
        float conf = 1.0f;
        const int32_t best = sieve.forward_q6k_1bit_sieve_topk(output_ram.data(), emb, &conf, num_threads, kc);
        draft_topk_best_id = best;
        draft_topk_best_conf = conf;
        return best;
    }

    void run_lm_head_draft(const float *emb, float *out_logits, int k_cand_override = 256) {
        if (use_1bit_lm_head && use_fr_spec_draft && lm_1bit_sieve_draft.loaded) {
            const int kc = (k_cand_override > 0) ? k_cand_override : 256;
            if (output_type == 8) {
                lm_1bit_sieve_draft.forward_q8_0_1bit_sieve(output_ram.data(), emb, out_logits, num_threads, kc);
            } else {
                lm_1bit_sieve_draft.forward_q6k_1bit_sieve(output_ram.data(), emb, out_logits, num_threads, kc);
            }
            return;
        }
        run_lm_head(emb, out_logits, (k_cand_override > 0) ? k_cand_override : 512);
    }

    // Batched B-token exact forward pass (B in 1..4) in SSD_CACHE mode!
    //   - Reads ALL 40 layers of Dense (A2-8L), HC (Q8_0), Shared Expert, and Grouped Routed Experts ONCE for all B tokens!
    //   - Powers BOTH Wave 5.2A (B=2/3 lossless MTP speculative verification w/ O(1) b=0 rollback) AND Wave 5.2B (B=4 prefill)!
    Qwen4StepStats forward_tokens_batch(
        const int32_t *token_ids, int B, int start_pos,
        bool compute_logits_all, bool compute_last_logit, int save_snaps = 0) {
        assert(B >= 1 && B <= MAX_VB && start_pos + B <= max_seq_len && save_snaps >= 0 && save_snaps <= MAX_SNAPS);
        if (B == 1 || mode != Qwen4RunMode::SSD_CACHE || !use_exact_q8_hc) {
            Qwen4StepStats tot{};
            for (int b = 0; b < B; ++b) {
                const bool need_l = compute_logits_all || (compute_last_logit && b == B - 1);
                auto s = forward_token(token_ids[b], start_pos + b, need_l);
                std::memcpy(batch_h_nextn[b].data(), res_hc.data(), HC_DIM * sizeof(float));
                if (compute_logits_all && batch_logits[b].size() == static_cast<std::size_t>(vocab_size)) {
                    std::memcpy(batch_logits[b].data(), logits.data(), static_cast<std::size_t>(vocab_size) * sizeof(float));
                }
                if (b < save_snaps) {
                    ensure_batch_verify_buffers(save_snaps);
                    std::memcpy(dn_state_snap[b].data(), dn_state.data(), dn_state.byte_size());
                    std::memcpy(dn_conv_state_snap[b].data(), dn_conv_state.data(), dn_conv_state.byte_size());
                    std::memcpy(ple_conv_state_snap[b].data(), ple_conv_state.data(), ple_conv_state.size() * sizeof(float));
                }
                tot.total_ms += s.total_ms; tot.dense_ms += s.dense_ms; tot.hc_ms += s.hc_ms;
                tot.ple_ms += s.ple_ms; tot.moe_cpu_ms += s.moe_cpu_ms; tot.io_wait_ms += s.io_wait_ms;
                tot.lm_head_ms += s.lm_head_ms; tot.hot_expert_hits += s.hot_expert_hits; tot.cold_expert_reads += s.cold_expert_reads;
            }
            return tot;
        }

        const double t0 = now_ms();
        Qwen4StepStats st{};
        if (save_snaps > 0 || compute_logits_all) ensure_batch_verify_buffers(std::max(save_snaps, 1));

        // Update token_history for all B tokens so Layer 1 PLE N-gram hashes are exact
        if (static_cast<int>(token_history.size()) < start_pos + B) {
            token_history.resize(static_cast<std::size_t>(start_pos + B), 0);
        }
        for (int b = 0; b < B; ++b) token_history[static_cast<std::size_t>(start_pos + b)] = token_ids[b];

        // 1) Fire async NVMe Engram batch (+ parallel User-Engram io_uring!) hidden behind Layer 0!
        int32_t ple_rows_all[MAX_VB * 32]{};
        const int engram_b0 = std::min(B, Qwen4EngramIoReader::MAX_BATCH);
        if (engram_enabled) {
            const int nh = static_cast<int>(ple_cfg.n_heads);
            for (int b = 0; b < B; ++b) {
                qwen4_ple_hash_rows(ple_cfg, token_history.data(), start_pos + b, ple_rows_all + b * nh);
            }
            engram_io.submit_async_batch(ple_rows_all, engram_b0);
        }
        if (user_engram_enabled) {
            uint64_t ue_hashes[MAX_VB]{};
            for (int b = 0; b < B; ++b) {
                ue_hashes[b] = user_engram_ngram_hash(token_history.data(), start_pos + b, ple_cfg.eos_token_id);
            }
            user_engram_io.submit_async_batch(ue_hashes, B);
        }

        // 2) Token embeddings -> replicate into 4 HC streams for each b in 0..B-1
        alignas(32) float b_res_hc[MAX_VB][HC_DIM];
        alignas(32) float b_mixed_x[MAX_VB][D_MODEL];
        alignas(32) float b_blk_out[MAX_VB][D_MODEL];
        alignas(32) float b_attn_inj[MAX_VB][HC_MULT];
        alignas(32) float b_ffn_inj[MAX_VB][HC_MULT];
        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);
        for (int b = 0; b < B; ++b) {
            alignas(32) float emb0[D_MODEL];
            dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(token_ids[b]) * te_rb, tok_embd_type, emb0, D_MODEL);
            for (int c = 0; c < HC_MULT; ++c) std::memcpy(b_res_hc[b] + c * D_MODEL, emb0, D_MODEL * sizeof(float));
        }

        const float *pres[MAX_VB]; float *pmix[MAX_VB]; const float *cmix[MAX_VB];
        float *pblk[MAX_VB]; float *painj[MAX_VB]; float *pfinj[MAX_VB];
        alignas(32) float b_qkv[MAX_VB][8192], b_z[MAX_VB][4096], b_dn_out[MAX_VB][4096];
        alignas(32) float b_qf[MAX_VB][8192],  b_kb[MAX_VB][512], b_vb[MAX_VB][512], b_ao[MAX_VB][4096];
        alignas(32) float b_moe_acc[MAX_VB][D_MODEL];
        float *pqkv[MAX_VB], *pz[MAX_VB], *pqf[MAX_VB], *pkb[MAX_VB], *pvb[MAX_VB];
        const float *pdno[MAX_VB], *pao[MAX_VB];
        for (int b = 0; b < MAX_VB; ++b) {
            pres[b] = b_res_hc[b]; pmix[b] = b_mixed_x[b]; cmix[b] = b_mixed_x[b];
            pblk[b] = b_blk_out[b]; painj[b] = b_attn_inj[b]; pfinj[b] = b_ffn_inj[b];
            pqkv[b] = b_qkv[b]; pz[b] = b_z[b]; pqf[b] = b_qf[b]; pkb[b] = b_kb[b]; pvb[b] = b_vb[b];
            pdno[b] = b_dn_out[b]; pao[b] = b_ao[b];
        }

        constexpr float DN_Q_SCALE = 1.0f / 11.3137085f;
        constexpr float GQA_SCALE  = 1.0f / 16.0f;
        float b_engram_alpha[MAX_VB]{};

        for (int l = 0; l < N_LAYERS; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            const Qwen35LayerSmoothScales *sq = &cache.smooth_scales(l);

            // Layer 1 Engram / PLE injection (causal conv1d across b = 0..B-1)
            if (L.is_ple && engram_enabled) {
                const double tp0 = now_ms();
                alignas(32) float b_ple_emb[MAX_VB * D_MODEL];
                engram_io.wait_and_dequant_batch(b_ple_emb, engram_b0);
                if (B > engram_b0) {
                    const int nh = static_cast<int>(ple_cfg.n_heads);
                    engram_io.submit_async_batch(ple_rows_all + engram_b0 * nh, B - engram_b0);
                    engram_io.wait_and_dequant_batch(b_ple_emb + engram_b0 * D_MODEL, B - engram_b0);
                }
                if (active_ingest_builder != nullptr) {
                    for (int b = 0; b < B; ++b) {
                        const int gpos = start_pos + b;
                        if (gpos < ingest_skip_prefix) continue;
                        alignas(32) float ctx_vec[D_MODEL]{};
                        for (int c = 0; c < HC_MULT; ++c) {
                            const float *s = b_res_hc[b] + c * D_MODEL;
                            for (int d = 0; d < D_MODEL; ++d) ctx_vec[d] += 0.25f * s[d];
                        }
                        const float surp = compute_engram_surprise(ctx_vec, b_ple_emb + b * D_MODEL, D_MODEL);
                        const uint64_t nhash = user_engram_ngram_hash(token_history.data(), gpos, ple_cfg.eos_token_id);
                        active_ingest_builder->observe_token(token_ids[b], nhash, ctx_vec, surp);
                    }
                    if (ingest_stop_after_ple) {
                        st.ple_ms += (now_ms() - tp0);
                        st.total_ms = now_ms() - t0;
                        return st;
                    }
                } else if (user_engram_enabled) {
                    const double tu0 = now_ms();
                    st.user_engram_hits += user_engram_io.wait_and_blend_batch(b_ple_emb, B, &st.user_engram_tries);
                    st.user_engram_io_ms += (now_ms() - tu0);
                }
                for (int b = 0; b < B; ++b) {
                    qwen4_ple_forward_token(
                        b_ple_emb + b * D_MODEL, b_res_hc[b],
                        L.ple_key_ram.data(), L.t_ple_key,
                        L.ple_value_ram.data(), L.t_ple_value,
                        L.ple_norm_key.data(), L.ple_norm_query.data(), L.ple_norm_conv.data(),
                        L.ple_conv1d.data(), ple_conv_state.data(),
                        D_MODEL, HC_MULT, static_cast<int>(ple_cfg.conv_kernel), static_cast<int>(ple_cfg.ngram_size),
                        rms_eps, num_threads, &b_engram_alpha[b]);
                    st.sum_engram_alpha += static_cast<double>(b_engram_alpha[b]);
                    st.engram_alpha_cnt += 1;
                    if (engram_prune && ep_alpha_samples.size() < 4096) ep_alpha_samples.push_back(b_engram_alpha[b]);
                    if (b < save_snaps) {
                        std::memcpy(ple_conv_state_snap[b].data(), ple_conv_state.data(), ple_conv_state.size() * sizeof(float));
                    }
                }
                st.ple_ms += (now_ms() - tp0);
            }

            // Pre-Attention Batched HC Mix (1 DDR4 read for all B tokens!)
            const double th0 = now_ms();
            if (use_q4_hc) {
                if (B <= 4) {
                    qwen4_hc_mix_q4_0_batch(pres, B, L.hc_attn_norm.data(),
                                            L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                            D_MODEL, HC_MULT, HC_LR, rms_eps, pmix, painj, num_threads);
                } else {
                    qwen4_hc_mix_q4_0_prefill(&b_res_hc[0][0], B, L.hc_attn_norm.data(),
                                              L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                              D_MODEL, HC_MULT, HC_LR, rms_eps, &b_mixed_x[0][0], &b_attn_inj[0][0], num_threads);
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 4) {
                    qwen4_hc_mix_batch(pres + b0, std::min(4, B - b0), L.hc_attn_norm.data(),
                                       L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                       D_MODEL, HC_MULT, HC_LR, rms_eps, pmix + b0, painj + b0, num_threads);
                }
            }
            st.hc_ms += (now_ms() - th0);

            // Wave 10C: Capture pre-attention 2048-dim mixed_x at layer (target_layer + 1) for DFlash2
            if (capture_dflash_aux && dflash_hook_mode == 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti] + 1) {
                        for (int b = 0; b < B; ++b) {
                            if (batch_dflash_aux[b].size() != static_cast<std::size_t>(DFLASH_NTGT * D_MODEL)) {
                                batch_dflash_aux[b].resize(static_cast<std::size_t>(DFLASH_NTGT * D_MODEL));
                            }
                            std::memcpy(batch_dflash_aux[b].data() + static_cast<std::size_t>(ti) * D_MODEL,
                                        b_mixed_x[b], D_MODEL * sizeof(float));
                        }
                    }
                }
            }

            const double td0 = now_ms();
            double tp_s = profile_dense ? td0 : 0.0;
            const bool igpu_dec = (B >= 2 && B <= 4 && use_igpu_decode && igpu_prefill.ready);
            if (!L.is_full_attn) {
                // ---- Batched Gated DeltaNet (30 layers) ----
                if (igpu_dec) {
                    IgpuA2PrefillEngine::MatDispatch ms[2] = {
                        {L.c_attn_qkv,  8192, 0,                                8192},
                        {L.c_attn_gate, 4096, static_cast<uint32_t>(B) * 8192U, 4096}
                    };
                    igpu_prefill.run_dense_8l_decode_multi(cmix, B, D_MODEL, true, q4_layer_seed(l, 0),
                                                           sq->inv_s_attn, num_threads, ms, 2);
                    const float *gpu_qkv = igpu_prefill.y_f32_ptr();
                    const float *gpu_z   = gpu_qkv + static_cast<std::size_t>(B) * 8192ULL;
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(b_qkv[b], gpu_qkv + static_cast<std::size_t>(b) * 8192ULL, 8192 * sizeof(float));
                        std::memcpy(b_z[b],   gpu_z   + static_cast<std::size_t>(b) * 4096ULL, 4096 * sizeof(float));
                    }
                } else {
                    A2Gemm8lMatDesc dmats[2] = {
                        {L.c_attn_qkv,  8192, D_MODEL, pqkv},
                        {L.c_attn_gate, 4096, D_MODEL, pz}
                    };
                    prepare_and_gemm_a2_8l_multi(cmix, B, D_MODEL, q4_layer_seed(l, 0), sq->inv_s_attn,
                                                 bact_2048, dmats, 2, num_threads);
                }
                if (profile_dense) { const double t1 = now_ms(); st.dense_gemm_ms += (t1 - tp_s); tp_s = t1; }

                const int dli = dn_idx[static_cast<std::size_t>(l)];
                float *cs0 = dn_conv_state.data() + static_cast<std::size_t>(dli) * 3ULL * 8192ULL;
                float *cs1 = cs0 + 8192;
                float *cs2 = cs0 + 16384;
                uint16_t *S_layer = dn_state.data() + static_cast<std::size_t>(dli) * DN_V_HEADS * 16384ULL;

                // Wave 6B/9: Parallel AVX2 conv1d + q4_silu_avx2 + Q/K L2 norm + L1D-Fused DeltaNet Recurrence!
                alignas(32) float beta_b[MAX_VB][DN_V_HEADS];
                alignas(32) float decay_b[MAX_VB][DN_V_HEADS];
                alignas(32) float ba_buf[MAX_VB][64];
                if (L.t_ssm_ba == 30) {
                    const float *pxb[MAX_VB];
                    float *pyb[MAX_VB];
                    for (int b = 0; b < B; ++b) { pxb[b] = b_mixed_x[b]; pyb[b] = ba_buf[b]; }
                    for (int b0 = 0; b0 < B; b0 += 4) {
                        gemm_bf16_avx2_batch(L.ssm_ba_ram.data(), 64, D_MODEL, pxb + b0, std::min(4, B - b0), pyb + b0, num_threads);
                    }
                } else if (L.t_ssm_ba == 8) {
                    const float *pxb[MAX_VB];
                    float *pyb[MAX_VB];
                    for (int b = 0; b < B; ++b) { pxb[b] = b_mixed_x[b]; pyb[b] = ba_buf[b]; }
                    for (int b0 = 0; b0 < B; b0 += 4) {
                        gemm_q8_0_vnni_batch(L.ssm_ba_ram.data(), pxb + b0, std::min(4, B - b0), pyb + b0, 64, D_MODEL, num_threads);
                    }
                } else {
                    #pragma omp parallel for schedule(static) num_threads(std::min(num_threads, B)) if (B > 1 && num_threads > 1)
                    for (int b = 0; b < B; ++b) {
                        gemv_ggml_avx2(L.ssm_ba_ram.data(), L.t_ssm_ba, b_mixed_x[b], ba_buf[b], 64, D_MODEL, 1);
                    }
                }
                float *cs_snaps[MAX_SNAPS];
                for (int s = 0; s < MAX_SNAPS; ++s) {
                    cs_snaps[s] = (s < save_snaps) ? (dn_conv_state_snap[s].data() + static_cast<std::size_t>(dli) * 3ULL * 8192ULL) : nullptr;
                }
                const bool gpu_ssm = (igpu_dec && B == 4);
                double t_conv_norm_done = 0.0, t_rec_done = 0.0;
                #pragma omp parallel num_threads(num_threads)
                {
                // beta/decay is independent of the conv pass: overlap them, then join at the
                // conv loop's implicit barrier before the Q/K normalization pass.
                #pragma omp for schedule(static) nowait
                for (int b = 0; b < B; ++b) {
                    const float *ba_raw = ba_buf[b];
                    for (int vh = 0; vh < DN_V_HEADS; ++vh) {
                        beta_b[b][vh] = q4_sigmoid(ba_raw[vh]);
                        const float alpha = ba_raw[DN_V_HEADS + vh];
                        const float sp = (alpha + L.ssm_dt_bias[vh] > 20.0f) ? (alpha + L.ssm_dt_bias[vh]) : std::log1p(std::exp(alpha + L.ssm_dt_bias[vh]));
                        decay_b[b][vh] = std::exp(L.ssm_a[vh] * sp);
                    }
                }
                #pragma omp for schedule(static)
                for (int c0 = 0; c0 < 8192; c0 += 256) {
                    alignas(32) float s0[256], s1[256], s2[256], acc8[8];
                    std::memcpy(s0, cs0 + c0, 256 * sizeof(float));
                    std::memcpy(s1, cs1 + c0, 256 * sizeof(float));
                    std::memcpy(s2, cs2 + c0, 256 * sizeof(float));
                    const float *tw0 = L.ssm_conv1d_t.data();
                    const float *tw1 = tw0 + 8192;
                    const float *tw2 = tw1 + 8192;
                    const float *tw3 = tw2 + 8192;
                    (void)acc8;
                    for (int b = 0; b < B; ++b) {
                        float *qb = b_qkv[b] + c0;
                        for (int i = 0; i < 256; i += 8) {
                            const int off = c0 + i;
                            const __m256 cur = _mm256_loadu_ps(qb + i);
                            const __m256 v0 = _mm256_load_ps(s0 + i);
                            const __m256 v1 = _mm256_load_ps(s1 + i);
                            const __m256 v2 = _mm256_load_ps(s2 + i);
                            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(tw1 + off), v1);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw0 + off), v0, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw2 + off), v2, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw3 + off), cur, acc);
                            _mm256_store_ps(s0 + i, v1);
                            _mm256_store_ps(s1 + i, v2);
                            _mm256_store_ps(s2 + i, cur);
                            _mm256_storeu_ps(qb + i, q4_silu_avx2(acc));
                        }
                        float *sn = (b < MAX_SNAPS) ? cs_snaps[b] : nullptr;
                        if (sn) {
                            std::memcpy(sn + c0,         s0, 256 * sizeof(float));
                            std::memcpy(sn + 8192 + c0,  s1, 256 * sizeof(float));
                            std::memcpy(sn + 16384 + c0, s2, 256 * sizeof(float));
                        }
                    }
                    std::memcpy(cs0 + c0, s0, 256 * sizeof(float));
                    std::memcpy(cs1 + c0, s1, 256 * sizeof(float));
                    std::memcpy(cs2 + c0, s2, 256 * sizeof(float));
                }
                #pragma omp for schedule(static)
                for (int b = 0; b < B; ++b) {
                    float *Q_base = b_qkv[b], *K_base = b_qkv[b] + 2048;
                    for (int h = 0; h < DN_QK_HEADS; ++h) {
                        float *qh = Q_base + h * DN_HDIM, *kh = K_base + h * DN_HDIM;
                        double nq = 0.0, nk = 0.0;
                        for (int d = 0; d < DN_HDIM; ++d) { nq += qh[d] * qh[d]; nk += kh[d] * kh[d]; }
                        const float iq = DN_Q_SCALE / static_cast<float>(std::sqrt(nq + static_cast<double>(rms_eps)));
                        const float ik = 1.0f / static_cast<float>(std::sqrt(nk + static_cast<double>(rms_eps)));
                        for (int d = 0; d < DN_HDIM; ++d) { qh[d] *= iq; kh[d] *= ik; }
                    }
                }
                #pragma omp master
                { if (profile_dense) t_conv_norm_done = now_ms(); }

                #pragma omp for schedule(static)
                for (int vh = 0; vh < DN_V_HEADS; ++vh) {
                    const int qkh = vh % DN_QK_HEADS;
                    uint16_t *S = S_layer + static_cast<std::size_t>(vh) * 16384ULL;
                    uint16_t *S_snaps[MAX_SNAPS];
                    for (int s = 0; s < MAX_SNAPS; ++s) {
                        S_snaps[s] = (s < save_snaps) ? (dn_state_snap[s].data() + (static_cast<std::size_t>(dli) * DN_V_HEADS + static_cast<std::size_t>(vh)) * 16384ULL) : nullptr;
                    }
                    const float *qh_b[MAX_VB], *kh_b[MAX_VB], *vh_b[MAX_VB];
                    float *oh_b[MAX_VB];
                    for (int b = 0; b < B; ++b) {
                        qh_b[b] = b_qkv[b] + qkh * DN_HDIM;
                        kh_b[b] = b_qkv[b] + 2048 + qkh * DN_HDIM;
                        vh_b[b] = b_qkv[b] + 4096 + vh * DN_HDIM;
                        oh_b[b] = b_dn_out[b] + vh * DN_HDIM;
                    }
                    alignas(32) float sr_f[DN_HDIM];
                    alignas(32) float sr_f1[DN_HDIM];
                    static_assert((DN_HDIM % 2) == 0, "pair rows");
                    for (int r = 0; r < DN_HDIM; r += 2) {
                        uint16_t *Sr  = S + static_cast<std::size_t>(r)     * DN_HDIM;
                        uint16_t *Sr1 = S + static_cast<std::size_t>(r + 1) * DN_HDIM;
                        for (int c = 0; c < DN_HDIM; c += 8) {
                            _mm256_store_ps(sr_f  + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sr  + c))));
                            _mm256_store_ps(sr_f1 + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sr1 + c))));
                        }
                        for (int b = 0; b < B; ++b) {
                            const __m256 vdec = _mm256_set1_ps(decay_b[b][vh]);
                            const float *kh = kh_b[b];
                            const float *qh = qh_b[b];
                            __m256 mkv  = _mm256_setzero_ps();
                            __m256 mkv1 = _mm256_setzero_ps();
                            for (int c = 0; c < DN_HDIM; c += 8) {
                                const __m256 kv = _mm256_loadu_ps(kh + c);
                                const __m256 sv  = _mm256_mul_ps(_mm256_load_ps(sr_f  + c), vdec);
                                const __m256 sv1 = _mm256_mul_ps(_mm256_load_ps(sr_f1 + c), vdec);
                                _mm256_store_ps(sr_f  + c, sv);
                                _mm256_store_ps(sr_f1 + c, sv1);
                                mkv  = _mm256_fmadd_ps(sv,  kv, mkv);
                                mkv1 = _mm256_fmadd_ps(sv1, kv, mkv1);
                            }
                            const float delta  = beta_b[b][vh] * (vh_b[b][r]     - hsum256_ps_qk(mkv));
                            const float delta1 = beta_b[b][vh] * (vh_b[b][r + 1] - hsum256_ps_qk(mkv1));
                            const __m256 vdel  = _mm256_set1_ps(delta);
                            const __m256 vdel1 = _mm256_set1_ps(delta1);
                            __m256 mo  = _mm256_setzero_ps();
                            __m256 mo1 = _mm256_setzero_ps();
                            uint16_t *Sr_snap  = (b < MAX_SNAPS && S_snaps[b]) ? (S_snaps[b] + static_cast<std::size_t>(r)     * DN_HDIM) : nullptr;
                            uint16_t *Sr_snap1 = (b < MAX_SNAPS && S_snaps[b]) ? (S_snaps[b] + static_cast<std::size_t>(r + 1) * DN_HDIM) : nullptr;
                            if (Sr_snap) {
                                for (int c = 0; c < DN_HDIM; c += 8) {
                                    const __m256 kv = _mm256_loadu_ps(kh + c);
                                    const __m256 qv = _mm256_loadu_ps(qh + c);
                                    const __m256 sv  = _mm256_fmadd_ps(vdel,  kv, _mm256_load_ps(sr_f  + c));
                                    const __m256 sv1 = _mm256_fmadd_ps(vdel1, kv, _mm256_load_ps(sr_f1 + c));
                                    _mm256_store_ps(sr_f  + c, sv);
                                    _mm256_store_ps(sr_f1 + c, sv1);
                                    _mm_stream_si128(reinterpret_cast<__m128i *>(Sr_snap  + c), _mm256_cvtps_ph(sv,  _MM_FROUND_TO_NEAREST_INT));
                                    _mm_stream_si128(reinterpret_cast<__m128i *>(Sr_snap1 + c), _mm256_cvtps_ph(sv1, _MM_FROUND_TO_NEAREST_INT));
                                    mo  = _mm256_fmadd_ps(sv,  qv, mo);
                                    mo1 = _mm256_fmadd_ps(sv1, qv, mo1);
                                }
                            } else {
                                for (int c = 0; c < DN_HDIM; c += 8) {
                                    const __m256 kv = _mm256_loadu_ps(kh + c);
                                    const __m256 qv = _mm256_loadu_ps(qh + c);
                                    const __m256 sv  = _mm256_fmadd_ps(vdel,  kv, _mm256_load_ps(sr_f  + c));
                                    const __m256 sv1 = _mm256_fmadd_ps(vdel1, kv, _mm256_load_ps(sr_f1 + c));
                                    _mm256_store_ps(sr_f  + c, sv);
                                    _mm256_store_ps(sr_f1 + c, sv1);
                                    mo  = _mm256_fmadd_ps(sv,  qv, mo);
                                    mo1 = _mm256_fmadd_ps(sv1, qv, mo1);
                                }
                            }
                            oh_b[b][r]     = hsum256_ps_qk(mo);
                            oh_b[b][r + 1] = hsum256_ps_qk(mo1);
                            // Sequential decode stores/reloads the recurrent state as FP16 after each token.
                            // Round between batch tokens so B>1 matches B=1 exactly (and MTP verification is lossless).
                            if (b + 1 < B) {
                                for (int c = 0; c < DN_HDIM; c += 8) {
                                    const __m256 rnd  = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_load_ps(sr_f  + c), _MM_FROUND_TO_NEAREST_INT));
                                    const __m256 rnd1 = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_load_ps(sr_f1 + c), _MM_FROUND_TO_NEAREST_INT));
                                    _mm256_store_ps(sr_f  + c, rnd);
                                    _mm256_store_ps(sr_f1 + c, rnd1);
                                }
                            }
                        }
                        for (int c = 0; c < DN_HDIM; c += 8) {
                            _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr  + c), _mm256_cvtps_ph(_mm256_load_ps(sr_f  + c), _MM_FROUND_TO_NEAREST_INT));
                            _mm_storeu_si128(reinterpret_cast<__m128i *>(Sr1 + c), _mm256_cvtps_ph(_mm256_load_ps(sr_f1 + c), _MM_FROUND_TO_NEAREST_INT));
                        }
                    }
                    for (int b = 0; b < B; ++b) {
                        const float *zh = b_z[b] + vh * DN_HDIM;
                        q4_rms_norm_vec(oh_b[b], L.ssm_norm.data(), oh_b[b], DN_HDIM, rms_eps);
                        for (int r = 0; r < DN_HDIM; r += 8) {
                            _mm256_storeu_ps(oh_b[b] + r, _mm256_mul_ps(_mm256_loadu_ps(oh_b[b] + r), q4_sigmoid_avx2(_mm256_loadu_ps(zh + r))));
                        }
                    }
                }
                #pragma omp master
                { if (profile_dense) t_rec_done = now_ms(); }
                _mm_sfence();
                if (!gpu_ssm) {
                    // Reuse the same persistent team for the ssm_out prepare + batched GEMM.
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        prepare_a2_4l_tile256_act(pdno[b], 4096, true, q4_layer_seed(l, 1), bact_4096[b], sq->inv_s_out);
                    }
                    const A24LTile256Activation *aptrs[8];
                    for (int b = 0; b < B; ++b) aptrs[b] = &bact_4096[b];
                    gemm_a2_8l_tile256_batch_omp_for_ptrs(L.c_ssm_out, D_MODEL, 4096, aptrs, B, pblk);
                }
                }
                if (profile_dense) {
                    const double t1 = now_ms();
                    st.dense_dn_conv_ms += (t_conv_norm_done - tp_s);
                    st.dense_dn_rec_ms  += (t_rec_done - t_conv_norm_done);
                    if (!gpu_ssm) st.dense_gemm_ms += (t1 - t_rec_done);
                    tp_s = t1;
                }
                if (gpu_ssm) {
                    const float *pdn[4] = {b_dn_out[0], b_dn_out[1], b_dn_out[2], b_dn_out[3]};
                    IgpuA2PrefillEngine::MatDispatch mo = {L.c_ssm_out, D_MODEL, 0, D_MODEL};
                    igpu_prefill.run_dense_8l_decode_multi(pdn, B, 4096, true, q4_layer_seed(l, 1),
                                                           sq->inv_s_out, num_threads, &mo, 1);
                    const float *gpu_o = igpu_prefill.y_f32_ptr();
                    for (int b = 0; b < B; ++b) std::memcpy(b_blk_out[b], gpu_o + static_cast<std::size_t>(b) * D_MODEL, D_MODEL * sizeof(float));
                    if (profile_dense) { st.dense_gemm_ms += (now_ms() - tp_s); }
                }
            } else {
                // ---- Batched QSA Attention (10 layers, FP16 KV Cache!) ----
                const int gqi = gqa_idx[static_cast<std::size_t>(l)];
                if (igpu_dec) {
                    IgpuA2PrefillEngine::MatDispatch ms[3] = {
                        {L.c_attn_q, 8192, 0,                                  8192},
                        {L.c_attn_k, 512,  static_cast<uint32_t>(B) * 8192U,   512},
                        {L.c_attn_v, 512,  static_cast<uint32_t>(B) * 8704U,   512}
                    };
                    igpu_prefill.run_dense_8l_decode_multi(cmix, B, D_MODEL, true, q4_layer_seed(l, 0),
                                                           sq->inv_s_attn, num_threads, ms, 3);
                    const float *gpu_q = igpu_prefill.y_f32_ptr();
                    const float *gpu_k = gpu_q + static_cast<std::size_t>(B) * 8192ULL;
                    const float *gpu_v = gpu_q + static_cast<std::size_t>(B) * 8704ULL;
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(b_qf[b], gpu_q + static_cast<std::size_t>(b) * 8192ULL, 8192 * sizeof(float));
                        std::memcpy(b_kb[b], gpu_k + static_cast<std::size_t>(b) * 512ULL,  512  * sizeof(float));
                        std::memcpy(b_vb[b], gpu_v + static_cast<std::size_t>(b) * 512ULL,  512  * sizeof(float));
                    }
                } else {
                    A2Gemm8lMatDesc qmats[3] = {
                        {L.c_attn_q, 8192, D_MODEL, pqf},
                        {L.c_attn_k, 512,  D_MODEL, pkb},
                        {L.c_attn_v, 512,  D_MODEL, pvb}
                    };
                    prepare_and_gemm_a2_8l_multi(cmix, B, D_MODEL, q4_layer_seed(l, 0), sq->inv_s_attn,
                                                 bact_2048, qmats, 3, num_threads);
                }
                if (profile_dense) { const double t1 = now_ms(); st.dense_gemm_ms += (t1 - tp_s); tp_s = t1; }

                int8_t   *kc = k_cache[static_cast<std::size_t>(gqi)].data();
                int8_t   *vc = v_cache[static_cast<std::size_t>(gqi)].data();
                uint16_t *ks = k_scale[static_cast<std::size_t>(gqi)].data();
                uint16_t *vs = v_scale[static_cast<std::size_t>(gqi)].data();
                for (int b = 0; b < B; ++b) {
                    const int pos = start_pos + b;
                    alignas(32) float q_cur[4096], g_cur[4096];
                    for (int h = 0; h < GQA_Q_HEADS; ++h) {
                        const float *src = b_qf[b] + static_cast<std::size_t>(h) * 512ULL;
                        q4_rms_norm_vec(src, L.attn_q_norm.data(), q_cur + h * GQA_HDIM, GQA_HDIM, rms_eps);
                        std::memcpy(g_cur + h * GQA_HDIM, src + GQA_HDIM, GQA_HDIM * sizeof(float));
                    }
                    for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                        float *kh = b_kb[b] + kvh * GQA_HDIM;
                        q4_rms_norm_vec(kh, L.attn_k_norm.data(), kh, GQA_HDIM, rms_eps);
                    }
                    apply_partial_rope_neox(q_cur,   GQA_Q_HEADS,  GQA_HDIM, pos);
                    apply_partial_rope_neox(b_kb[b], GQA_KV_HEADS, GQA_HDIM, pos);

                    for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                        const std::size_t head_slot = static_cast<std::size_t>(pos) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                        q4_quantize_kv_head_i8(b_kb[b] + kvh * GQA_HDIM, kc + head_slot * GQA_HDIM, &ks[head_slot], GQA_HDIM);
                        q4_quantize_kv_head_i8(b_vb[b] + kvh * GQA_HDIM, vc + head_slot * GQA_HDIM, &vs[head_slot], GQA_HDIM);
                    }

                    std::vector<int> sel_pos;
                    if (max_seq_len > QSA_TOP_K) {
                        float    *kr = idx_k_raw[static_cast<std::size_t>(gqi)].data();
                        uint16_t *kp = idx_k_pool[static_cast<std::size_t>(gqi)].data();
                        gemv_ggml_avx2(L.idx_k_proj_ram.data(), L.t_idx_k, b_mixed_x[b], kr + static_cast<std::size_t>(pos & 7) * QSA_IDX_DIM, QSA_IDX_DIM, D_MODEL, 1);
                        if ((pos + 1) % QSA_KPOOL == 0) {
                            const int blk = pos / QSA_KPOOL;
                            alignas(32) float pool_f[QSA_IDX_DIM]{};
                            for (int j = 0; j < QSA_KPOOL; ++j) {
                                const float *s = kr + static_cast<std::size_t>((blk * QSA_KPOOL + j) & 7) * QSA_IDX_DIM;
                                for (int d = 0; d < QSA_IDX_DIM; ++d) pool_f[d] += s[d] * (1.0f / QSA_KPOOL);
                            }
                            q4_rms_norm_vec(pool_f, L.idx_k_norm.data(), pool_f, QSA_IDX_DIM, rms_eps);
                            apply_partial_rope_neox(pool_f, 1, QSA_IDX_DIM, blk * QSA_KPOOL);
                            q4_f32_to_f16_vec(pool_f, kp + static_cast<std::size_t>(blk) * QSA_IDX_DIM, QSA_IDX_DIM);
                        }
                        if (pos + 1 > QSA_TOP_K) {
                            alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];
                            gemv_ggml_avx2(L.idx_q_proj_ram.data(), L.t_idx_q, b_mixed_x[b], qi, QSA_IDX_H * QSA_IDX_DIM, D_MODEL, 1);
                            for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi + h * QSA_IDX_DIM, L.idx_q_norm.data(), qi + h * QSA_IDX_DIM, QSA_IDX_DIM, rms_eps);
                            apply_partial_rope_neox(qi, QSA_IDX_H, QSA_IDX_DIM, pos);
                            qwen4_qsa_select_tokens_f16(qi, kp, pos, QSA_KPOOL, QSA_TOP_K, QSA_IDX_H, QSA_IDX_DIM, sel_pos);
                        }
                    }

                    const bool use_sparse = !sel_pos.empty();
                    const int n_att = use_sparse ? static_cast<int>(sel_pos.size()) : (pos + 1);
                    #pragma omp parallel for schedule(static) num_threads(num_threads)
                    for (int grp = 0; grp < GQA_Q_HEADS / 4; ++grp) {
                        const int h0 = grp * 4;
                        const float *qhs[4], *ghs[4];
                        float *ohs[4];
                        for (int gg = 0; gg < 4; ++gg) {
                            qhs[gg] = q_cur + (h0 + gg) * GQA_HDIM;
                            ghs[gg] = g_cur + (h0 + gg) * GQA_HDIM;
                            ohs[gg] = b_ao[b] + (h0 + gg) * GQA_HDIM;
                        }
                        qwen4_qsa_f32_i8_gqa4(qhs, ghs, kc, ks, vc, vs, h0 / 8, GQA_KV_HEADS, GQA_HDIM,
                                              GQA_SCALE, use_sparse ? sel_pos.data() : nullptr, n_att, 0, ohs);
                    }
                }
                if (profile_dense) { const double t1 = now_ms(); st.dense_qsa_ms += (t1 - tp_s); tp_s = t1; }
                if (igpu_dec && B == 4) {
                    const float *pao[4] = {b_ao[0], b_ao[1], b_ao[2], b_ao[3]};
                    IgpuA2PrefillEngine::MatDispatch mo = {L.c_attn_o, D_MODEL, 0, D_MODEL};
                    igpu_prefill.run_dense_8l_decode_multi(pao, B, 4096, true, q4_layer_seed(l, 1),
                                                           sq->inv_s_out, num_threads, &mo, 1);
                    const float *gpu_o = igpu_prefill.y_f32_ptr();
                    for (int b = 0; b < B; ++b) std::memcpy(b_blk_out[b], gpu_o + static_cast<std::size_t>(b) * D_MODEL, D_MODEL * sizeof(float));
                    if (profile_dense) { st.dense_gemm_ms += (now_ms() - tp_s); }
                } else {
                    A2Gemm8lMatDesc omats[1] = {
                        {L.c_attn_o, D_MODEL, 4096, pblk}
                    };
                    prepare_and_gemm_a2_8l_multi(pao, B, 4096, q4_layer_seed(l, 1), sq->inv_s_out,
                                                 bact_4096, omats, 1, num_threads);
                    if (profile_dense) { st.dense_gemm_ms += (now_ms() - tp_s); }
                }
            }
            st.dense_ms += (now_ms() - td0);

            // Post-Attention HC Combine + Pre-FFN Batched HC Mix
            const double th1 = now_ms();
            for (int b = 0; b < B; ++b) qwen4_hc_combine(b_res_hc[b], b_blk_out[b], b_attn_inj[b], D_MODEL, HC_MULT);
            if (use_q4_hc) {
                if (B <= 4) {
                    qwen4_hc_mix_q4_0_batch(pres, B, L.hc_ffn_norm.data(),
                                            L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                            D_MODEL, HC_MULT, HC_LR, rms_eps, pmix, pfinj, num_threads);
                } else {
                    qwen4_hc_mix_q4_0_prefill(&b_res_hc[0][0], B, L.hc_ffn_norm.data(),
                                              L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                              D_MODEL, HC_MULT, HC_LR, rms_eps, &b_mixed_x[0][0], &b_ffn_inj[0][0], num_threads);
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 4) {
                    qwen4_hc_mix_batch(pres + b0, std::min(4, B - b0), L.hc_ffn_norm.data(),
                                       L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                       D_MODEL, HC_MULT, HC_LR, rms_eps, pmix + b0, pfinj + b0, num_threads);
                }
            }
            st.hc_ms += (now_ms() - th1);

            // ---- Batched & Grouped MoE FFN + Wave 9B MoE-Spec Budgeting ----
            const double tm0 = now_ms();
            alignas(32) float rlog[MAX_VB][N_EXPERTS];
            float *prlog[MAX_VB];
            for (int b = 0; b < MAX_VB; ++b) prlog[b] = rlog[b];
            for (int b0 = 0; b0 < B; b0 += 4) {
                gemm_q8_0_vnni_batch(L.router_q8.data(), cmix + b0, std::min(4, B - b0), prlog + b0, N_EXPERTS, D_MODEL, num_threads);
            }

            constexpr int MAX_UNIQ = MAX_VB * TOP_K; // 48
            struct BExpUse { int b; float w; int k; };
            const std::size_t tok_term_stride = static_cast<std::size_t>(TOP_K + 1) * D_MODEL;
            std::array<int, MAX_UNIQ> uniq_e{};
            std::array<int, MAX_UNIQ> uniq_cnt{};
            std::array<std::array<BExpUse, MAX_VB>, MAX_UNIQ> uniq_uses{};
            int n_uniq = 0;
            float sh_gate[MAX_VB];
            float tok_orig_wsum[MAX_VB]{};

            for (int b = 0; b < B; ++b) {
                float rmax = rlog[b][0];
                for (int e = 1; e < N_EXPERTS; ++e) if (rlog[b][e] > rmax) rmax = rlog[b][e];
                float rsum = 0.0f;
                for (int e = 0; e < N_EXPERTS; ++e) { rlog[b][e] = std::exp(rlog[b][e] - rmax); rsum += rlog[b][e]; }
                std::pair<float, int> top8[N_EXPERTS];
                for (int e = 0; e < N_EXPERTS; ++e) top8[e] = {rlog[b][e] / rsum, e};
                std::partial_sort(top8, top8 + TOP_K, top8 + N_EXPERTS, [](const auto &a, const auto &c) { return a.first > c.first; });
                int top_e[TOP_K]; float top_w[TOP_K];
                int k_act = select_moe_top_p(top8, top_e, top_w, true);
                if (engram_prune && l >= 3 && l < N_LAYERS - 3) {
                    if (k_act >= TOP_K && top_w[0] > 1e-12f && ep_w7_ratio_samples.size() < 32768) {
                        ep_w7_ratio_samples.push_back(top_w[TOP_K - 1] / top_w[0]);
                    }
                    k_act = apply_engram_gated_pruning(
                        top_e, top_w, k_act, L.exp_to_slot.data(), L.slot_pinned.data(),
                        b_engram_alpha[b], engram_prune_alpha,
                        engram_prune_cold_ratio, engram_prune_hot_ratio, engram_prune_min_k,
                        &st.engram_pruned_cold, &st.engram_pruned_hot);
                }
                st.active_experts += k_act;
                for (int k = 0; k < k_act; ++k) {
                    const int eid = top_e[k];
                    const float w = top_w[k];
                    tok_orig_wsum[b] += w;
                    int u = -1;
                    for (int i = 0; i < n_uniq; ++i) if (uniq_e[static_cast<std::size_t>(i)] == eid) { u = i; break; }
                    if (u < 0) { u = n_uniq++; uniq_e[static_cast<std::size_t>(u)] = eid; uniq_cnt[static_cast<std::size_t>(u)] = 0; }
                    uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(uniq_cnt[static_cast<std::size_t>(u)]++)] = {b, w, k};
                }
                float sd = 0.0f;
                for (int k = 0; k < D_MODEL; ++k) sd += L.shexp_gate_w[static_cast<std::size_t>(k)] * b_mixed_x[b][k];
                sh_gate[b] = q4_sigmoid(sd);
            }

            // Wave 9B: MoE-Spec Expert Budgeting for wide speculative verify (B >= 4 && save_snaps > 0).
            // Token b=0 ALWAYS keeps 100% exact Top-8 (lossless guarantee for base token!).
            // Remaining budget slots are allocated to highest router-weight-sum experts across b >= 1.
            if (B >= 4 && save_snaps > 0 && moe_spec_budget >= TOP_K && n_uniq > moe_spec_budget) {
                std::pair<float, int> u_rank[MAX_UNIQ];
                for (int u = 0; u < n_uniq; ++u) {
                    bool used_by_b0 = false;
                    float wsum = 0.0f;
                    for (int j = 0; j < uniq_cnt[static_cast<std::size_t>(u)]; ++j) {
                        if (uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].b == 0) used_by_b0 = true;
                        wsum += uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].w;
                    }
                    // Guarantee all b=0 experts always rank first!
                    u_rank[u] = {used_by_b0 ? (1e6f + wsum) : wsum, u};
                }
                std::partial_sort(u_rank, u_rank + moe_spec_budget, u_rank + n_uniq,
                                  [](const auto &a, const auto &c) { return a.first > c.first; });
                bool keep_u[MAX_UNIQ]{};
                for (int i = 0; i < moe_spec_budget; ++i) keep_u[u_rank[i].second] = true;

                // Compact uniq_e/uniq_cnt/uniq_uses to kept experts and renormalize speculative token weights (b >= 1)
                float tok_kept_wsum[MAX_VB]{};
                int new_n = 0;
                for (int u = 0; u < n_uniq; ++u) {
                    if (!keep_u[u]) continue;
                    if (new_n != u) {
                        uniq_e[static_cast<std::size_t>(new_n)] = uniq_e[static_cast<std::size_t>(u)];
                        uniq_cnt[static_cast<std::size_t>(new_n)] = uniq_cnt[static_cast<std::size_t>(u)];
                        uniq_uses[static_cast<std::size_t>(new_n)] = uniq_uses[static_cast<std::size_t>(u)];
                    }
                    for (int j = 0; j < uniq_cnt[static_cast<std::size_t>(new_n)]; ++j) {
                        const auto &use = uniq_uses[static_cast<std::size_t>(new_n)][static_cast<std::size_t>(j)];
                        tok_kept_wsum[use.b] += use.w;
                    }
                    ++new_n;
                }
                n_uniq = new_n;
                for (int u = 0; u < n_uniq; ++u) {
                    for (int j = 0; j < uniq_cnt[static_cast<std::size_t>(u)]; ++j) {
                        auto &use = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)];
                        if (use.b > 0 && tok_kept_wsum[use.b] > 1e-6f && tok_kept_wsum[use.b] < tok_orig_wsum[use.b] - 1e-5f) {
                            use.w *= (tok_orig_wsum[use.b] / tok_kept_wsum[use.b]);
                        }
                    }
                }
            }

            const bool is_a28_layer = cache.layer_is_a2_8l(l);
            const std::size_t layer_eb = static_cast<std::size_t>(cache.layer_expert_bytes(l));
            const std::size_t dn_off = is_a28_layer
                ? (Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES)
                : (Q35_EXPERT_H25_GATE_BYTES   + Q35_EXPERT_H25_UP_BYTES);

            int hot_u[MAX_UNIQ], cold_u[MAX_UNIQ], n_hot = 0, n_cold = 0;
            for (int u = 0; u < n_uniq; ++u) {
                const int eid = uniq_e[static_cast<std::size_t>(u)];
                L.exp_profile_hits[static_cast<std::size_t>(eid)] += static_cast<uint32_t>(uniq_cnt[static_cast<std::size_t>(u)]);
                const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                if (slot >= 0) {
                    hot_u[n_hot++] = u;
                    st.hot_expert_hits += uniq_cnt[static_cast<std::size_t>(u)];
                    L.slot_last_used[static_cast<std::size_t>(slot)] = ++L.lru_clock;
                    if (L.slot_hits[static_cast<std::size_t>(slot)] < 65000) L.slot_hits[static_cast<std::size_t>(slot)]++;
                } else {
                    cold_u[n_cold++] = u;
                    st.cold_expert_reads += uniq_cnt[static_cast<std::size_t>(u)];
                }
            }

            // Wave 9.3 MoE-SpeQ: Fire zero-thread async io_uring batch BEFORE prepare_a2_4l_tile256_act
            // so NVMe DMA overlaps with BOTH FWHT-256/LUT activation prep AND the Shared+Hot OpenMP pool!
            // Zero-copy: claim evictable hot slots up front (excluding this batch's hot experts) so the
            // O_DIRECT read lands directly in Hugepage hot RAM instead of cold_rx_bufs + memcpy.
            const int n_cold_wave1 = std::min(n_cold, COLD_WAVE);
            int cold_slot[MAX_UNIQ];
            for (int ci = 0; ci < MAX_UNIQ; ++ci) cold_slot[ci] = -1;
            if (n_cold_wave1 > 0) {
                std::vector<IoReadReq> reqs(static_cast<std::size_t>(n_cold_wave1));
                bool avoid_slot[256]{};
                const uint8_t *hot_base = pinned_hot_ram ? hot_exp_ram[static_cast<std::size_t>(l)].data() : nullptr;
                if (hot_base) {
                    for (int hi = 0; hi < n_hot; ++hi) {
                        const int eid = uniq_e[static_cast<std::size_t>(hot_u[hi])];
                        const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                        if (slot >= 0) avoid_slot[static_cast<std::size_t>(slot)] = true;
                    }
                }
                for (int ci = 0; ci < n_cold_wave1; ++ci) {
                    const int eid = uniq_e[static_cast<std::size_t>(cold_u[ci])];
                    const int rnk = L.exp_to_rank[static_cast<std::size_t>(eid)];
                    const int slot = hot_base ? pick_hot_victim(L, avoid_slot) : -1;
                    uint8_t *dst;
                    if (slot >= 0) {
                        cold_slot[ci] = slot;
                        avoid_slot[static_cast<std::size_t>(slot)] = true;
                        assign_hot_slot(L, slot, eid);
                        dst = const_cast<uint8_t *>(hot_base) + static_cast<std::size_t>(slot) * layer_eb;
                    } else {
                        dst = cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                    }
                    reqs[static_cast<std::size_t>(ci)] = {cache.expert_file_offset(l, rnk), dst, layer_eb};
                }
                cold_io->submit_batch(reqs);
            }

            // 1-Barrier Parallel Pool: prep + shared/hot experts in one persistent team (saves one fork/join/layer).
            // Canonical per-rank slots per token: bit-exact with B=1 decode.
            const int nt = std::clamp(num_threads, 1, MAX_THREADS);
            float *bmterms = moe_terms.data();
            {
                bool slot_written[MAX_VB][TOP_K + 1]{};
                for (int b = 0; b < B; ++b) slot_written[b][0] = true; // shared expert
                for (int u = 0; u < n_uniq; ++u) {
                    const int cnt = uniq_cnt[static_cast<std::size_t>(u)];
                    for (int j = 0; j < cnt; ++j) {
                        const auto &use = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)];
                        slot_written[use.b][use.k + 1] = true;
                    }
                }
                for (int b = 0; b < B; ++b) {
                    for (int slot = 0; slot <= TOP_K; ++slot) {
                        if (!slot_written[b][slot]) {
                            std::memset(bmterms + static_cast<std::size_t>(b) * tok_term_stride
                                        + static_cast<std::size_t>(slot) * D_MODEL,
                                        0, D_MODEL * sizeof(float));
                        }
                    }
                }
            }

            const int n_jobs = 1 + n_hot;
            #pragma omp parallel num_threads(nt) if (nt > 1 && n_jobs >= 2)
            {
                #pragma omp for schedule(static)
                for (int b = 0; b < B; ++b) {
                    prepare_a2_4l_tile256_act(b_mixed_x[b], D_MODEL, true, q4_layer_seed(l, 2), bact_2048[b], sq->inv_s_moe);
                }
                const int tid = omp_get_thread_num();
                A24LTile256Activation *loc_512 = thread_bact_512[tid];
                alignas(32) float eg[MAX_VB][MOE_INTER], eu[MAX_VB][MOE_INTER], em[MAX_VB][MOE_INTER], eo[MAX_VB][D_MODEL];
                float *peg[MAX_VB], *peu[MAX_VB], *peo[MAX_VB];
                for (int b = 0; b < MAX_VB; ++b) { peg[b] = eg[b]; peu[b] = eu[b]; peo[b] = eo[b]; }
                #pragma omp for schedule(dynamic, 1)
                for (int ji = 0; ji < n_jobs; ++ji) {
                    if (ji == 0) {
                        gemm_a2_8l_tile256_batch_raw(L.c_sh_g, MOE_INTER, D_MODEL, bact_2048, B, peg, 1);
                        gemm_a2_8l_tile256_batch_raw(L.c_sh_u, MOE_INTER, D_MODEL, bact_2048, B, peu, 1);
                        for (int b = 0; b < B; ++b) {
                            for (int i = 0; i < MOE_INTER; ++i) em[b][i] = q4_silu(eg[b][i]) * eu[b][i];
                            prepare_a2_4l_tile256_act(em[b], MOE_INTER, true, q4_layer_seed(l, 3), loc_512[b], sq->inv_s_shexp_dn);
                        }
                        gemm_a2_8l_tile256_batch_raw(L.c_sh_d, D_MODEL, MOE_INTER, loc_512, B, peo, 1);
                        for (int b = 0; b < B; ++b) {
                            float *term = bmterms + static_cast<std::size_t>(b) * tok_term_stride;
                            for (int i = 0; i < D_MODEL; ++i) term[i] = sh_gate[b] * eo[b][i];
                        }
                    } else {
                        const int u = hot_u[ji - 1];
                        const int eid = uniq_e[static_cast<std::size_t>(u)];
                        const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                        const uint8_t *ep = hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(slot) * layer_eb;
                        const int nb_g = uniq_cnt[static_cast<std::size_t>(u)];
                        const A24LTile256Activation *sub_in[MAX_VB];
                        for (int j = 0; j < nb_g; ++j) sub_in[j] = &bact_2048[uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].b];
                        if (is_a28_layer) {
                            gemm_a2_8l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                            gemm_a2_8l_tile256_batch_ptrs(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                        } else {
                            gemm_a2_4l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                            gemm_a2_4l_tile256_batch_ptrs(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                        }
                        for (int j = 0; j < nb_g; ++j) {
                            for (int i = 0; i < MOE_INTER; ++i) em[j][i] = q4_silu(eg[j][i]) * eu[j][i];
                            if (probe_teal) record_teal_probe(em[j], MOE_INTER);
                            prepare_a2_4l_tile256_act(em[j], MOE_INTER, true, q4_layer_seed(l, 4), loc_512[j], sq->inv_s_exp_dn);
                        }
                        gemm_a2_8l_tile256_batch_raw(ep + dn_off, D_MODEL, MOE_INTER, loc_512, nb_g, peo, 1);
                        for (int j = 0; j < nb_g; ++j) {
                            const auto &use = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)];
                            const int b = use.b, k = use.k;
                            const float w = use.w;
                            float *term = bmterms + static_cast<std::size_t>(b) * tok_term_stride
                                          + static_cast<std::size_t>(k + 1) * D_MODEL;
                            for (int i = 0; i < D_MODEL; ++i) term[i] = w * eo[j][i];
                        }
                    }
                }
            }
            // Drain cold expert waves (16 per wave; usually 1 wave!)
            double io_this = 0.0;
            for (int c_off = 0; c_off < n_cold; c_off += COLD_WAVE) {
                const int cw = std::min(COLD_WAVE, n_cold - c_off);
                if (c_off > 0) {
                    std::vector<IoReadReq> reqs(static_cast<std::size_t>(cw));
                    for (int ci = 0; ci < cw; ++ci) {
                        const int eid = uniq_e[static_cast<std::size_t>(cold_u[c_off + ci])];
                        const int rnk = L.exp_to_rank[static_cast<std::size_t>(eid)];
                        reqs[static_cast<std::size_t>(ci)] = {cache.expert_file_offset(l, rnk), cold_rx_bufs[static_cast<std::size_t>(ci)].data(), layer_eb};
                    }
                    cold_io->submit_batch(reqs);
                }
                const double tw0 = now_ms();
                cold_io->wait_batch();
                io_this += (now_ms() - tw0);

                A24LTile256Activation *loc_512 = thread_bact_512[0];
                alignas(32) float eg[MAX_VB][MOE_INTER], eu[MAX_VB][MOE_INTER], em[MAX_VB][MOE_INTER], eo[MAX_VB][D_MODEL];
                float *peg[MAX_VB], *peu[MAX_VB], *peo[MAX_VB];
                for (int b = 0; b < MAX_VB; ++b) { peg[b] = eg[b]; peu[b] = eu[b]; peo[b] = eo[b]; }
                for (int ci = 0; ci < cw; ++ci) {
                    const int u = cold_u[c_off + ci];
                    const int eid = uniq_e[static_cast<std::size_t>(u)];
                    const int slot = (c_off == 0) ? cold_slot[ci] : -1;
                    const uint8_t *ep = (slot >= 0)
                        ? (hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(slot) * layer_eb)
                        : cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                    const int nb_g = uniq_cnt[static_cast<std::size_t>(u)];
                    const A24LTile256Activation *sub_in[MAX_VB];
                    for (int j = 0; j < nb_g; ++j) sub_in[j] = &bact_2048[uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].b];
                    if (is_a28_layer) {
                        gemm_a2_8l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, num_threads);
                        gemm_a2_8l_tile256_batch_ptrs(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, num_threads);
                    } else {
                        gemm_a2_4l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, num_threads);
                        gemm_a2_4l_tile256_batch_ptrs(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, num_threads);
                    }
                    for (int j = 0; j < nb_g; ++j) {
                        for (int i = 0; i < MOE_INTER; ++i) em[j][i] = q4_silu(eg[j][i]) * eu[j][i];
                        if (probe_teal) record_teal_probe(em[j], MOE_INTER);
                        prepare_a2_4l_tile256_act(em[j], MOE_INTER, true, q4_layer_seed(l, 4), loc_512[j], sq->inv_s_exp_dn);
                    }
                    gemm_a2_8l_tile256_batch_raw(ep + dn_off, D_MODEL, MOE_INTER, loc_512, nb_g, peo, num_threads);
                    for (int j = 0; j < nb_g; ++j) {
                        const auto &use = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)];
                        const int b = use.b, k = use.k;
                        const float w = use.w;
                        float *term = bmterms + static_cast<std::size_t>(b) * tok_term_stride
                                      + static_cast<std::size_t>(k + 1) * D_MODEL;
                        for (int i = 0; i < D_MODEL; ++i) term[i] = w * eo[j][i];
                    }
                    if (slot < 0) promote_expert_2q_lru(L, l, eid, ep);
                }
            }
            for (int b = 0; b < B; ++b) {
                float *acc = b_moe_acc[b];
                for (int i = 0; i < D_MODEL; ++i) acc[i] = 0.0f;
                const float *base = bmterms + static_cast<std::size_t>(b) * tok_term_stride;
                for (int slot = 0; slot <= TOP_K; ++slot) {
                    const float *term = base + static_cast<std::size_t>(slot) * D_MODEL;
                    for (int i = 0; i < D_MODEL; ++i) acc[i] += term[i];
                }
            }
            st.io_wait_ms += io_this;
            st.moe_cpu_ms += (now_ms() - tm0) - io_this;
            if (((start_pos + B - 1) >> 6) != (start_pos >> 6)) {
                for (int s = 0; s < hot_experts_per_layer; ++s) L.slot_hits[static_cast<std::size_t>(s)] >>= 1;
            }

            // Post-FFN HC Combine
            const double th2 = now_ms();
            for (int b = 0; b < B; ++b) qwen4_hc_combine(b_res_hc[b], b_moe_acc[b], b_ffn_inj[b], D_MODEL, HC_MULT);
            st.hc_ms += (now_ms() - th2);

            // Wave 10C: Alternative DFlash2 hook modes (1 = mean of 4 HC streams, 2 = stream 0)
            if (capture_dflash_aux && dflash_hook_mode > 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti]) {
                        for (int b = 0; b < B; ++b) {
                            if (batch_dflash_aux[b].size() != static_cast<std::size_t>(DFLASH_NTGT * D_MODEL)) {
                                batch_dflash_aux[b].resize(static_cast<std::size_t>(DFLASH_NTGT * D_MODEL));
                            }
                            float *dst = batch_dflash_aux[b].data() + static_cast<std::size_t>(ti) * D_MODEL;
                            if (dflash_hook_mode == 2) {
                                std::memcpy(dst, b_res_hc[b], D_MODEL * sizeof(float));
                            } else {
                                for (int d = 0; d < D_MODEL; ++d) {
                                    dst[d] = 0.25f * (b_res_hc[b][d] + b_res_hc[b][D_MODEL + d] +
                                                      b_res_hc[b][2 * D_MODEL + d] + b_res_hc[b][3 * D_MODEL + d]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Save trunk residuals before final HC head mixer (exact h inputs for MTP blk.40!)
        for (int b = 0; b < B; ++b) std::memcpy(batch_h_nextn[b].data(), b_res_hc[b], HC_DIM * sizeof(float));
        std::memcpy(last_trunk_h.data(), b_res_hc[B - 1], HC_DIM * sizeof(float));
        has_last_trunk_h = true;

        // 3) Final HC Head Mixer + lm_head (all B tokens for verify, or last token only for prefill!)
        if (compute_logits_all) {
            const double tlm0 = now_ms();
            // Head output_hc_down/up are BF16 (type 30), not Q8_0; use the exact mixer with real types.
            if (B > 1 && t_hc_hd == 30 && t_hc_hu == 30) {
                const float *rhp[MAX_VB];
                float *mop[MAX_VB];
                for (int b = 0; b < B; ++b) { rhp[b] = b_res_hc[b]; mop[b] = b_mixed_x[b]; }
                qwen4_hc_mix_bf16_batch(rhp, B, hc_head_norm.data(), hc_head_down_ram.data(), hc_head_up_ram.data(),
                                        D_MODEL, HC_MULT, HC_LR, rms_eps, mop, num_threads);
            } else {
                for (int b = 0; b < B; ++b) {
                    qwen4_hc_mix(b_res_hc[b], hc_head_norm.data(), nullptr, 0,
                                 hc_head_down_ram.data(), t_hc_hd, hc_head_up_ram.data(), t_hc_hu,
                                 nullptr, 0, D_MODEL, HC_MULT, HC_LR, rms_eps, b_mixed_x[b], nullptr, num_threads);
                }
            }
            if (lm_batch_argmax_only && output_type == 14 && use_1bit_lm_head && lm_1bit_sieve.loaded) {
                lm_1bit_sieve.forward_q6k_1bit_sieve_batch_argmax(output_ram.data(), cmix, B, lm_batch_argmax, num_threads, sieve_k_cand);
            } else {
                float *blog[MAX_VB];
                for (int b = 0; b < B; ++b) blog[b] = batch_logits[b].data();
                run_lm_head_batch(cmix, B, blog);
                std::memcpy(logits.data(), batch_logits[B - 1].data(), static_cast<std::size_t>(vocab_size) * sizeof(float));
            }
            st.lm_head_ms = now_ms() - tlm0;
        } else if (compute_last_logit) {
            const double tlm0 = now_ms();
            qwen4_hc_mix(b_res_hc[B - 1], hc_head_norm.data(), nullptr, 0,
                         hc_head_down_ram.data(), t_hc_hd, hc_head_up_ram.data(), t_hc_hu,
                         nullptr, 0, D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), nullptr, num_threads);
            run_lm_head(mixed_x.data(), logits.data());
            st.lm_head_ms = now_ms() - tlm0;
        }
        st.total_ms = now_ms() - t0;
        if (prefill_prof.enabled) {
            prefill_prof.cpu_hc_ms      += st.hc_ms;
            prefill_prof.moe_io_wait_ms += st.io_wait_ms;
            prefill_prof.moe_cpu_ms     += st.moe_cpu_ms;
            prefill_prof.lm_head_ms     += st.lm_head_ms;
            prefill_prof.sample_hw();
        }
        return st;
    }

    // Minimum batch for selecting the Vulkan prefill path.
    // Default preserves the original behavior (48 tokens).
    static int igpu_min_prefill_batch() noexcept {
        static const int value = []() noexcept {
            constexpr int kDefault = 48;
            const char *raw = std::getenv("N100_IGPU_MIN_B");

            if (!raw || !*raw) {
                return kDefault;
            }

            char *end = nullptr;
            const long parsed = std::strtol(raw, &end, 10);

            if (end == raw || *end != '\0' ||
                parsed < 32 || parsed > IgpuA2PrefillEngine::MAX_B) {
                std::fprintf(
                    stderr,
                    "[iGPU-PREFILL] Invalid N100_IGPU_MIN_B='%s'; "
                    "expected 32..%d. Using default %d.\n",
                    raw, IgpuA2PrefillEngine::MAX_B, kDefault
                );
                return kDefault;
            }

            std::fprintf(
                stderr,
                "[iGPU-PREFILL] Minimum batch: %ld tokens "
                "(default: %d).\n",
                parsed, kDefault
            );

            return static_cast<int>(parsed);
        }();

        return value;
    }

    // Zero-Copy Intel UHD 24 EU Xe-LP Vulkan 1.6 DP4A Hybrid Prefill Chunk (B in 16..64)!
    //   - Offloads ALL 40 layers of dense A2-8L projections (QKV+Gate, ssm_out, Q+K+V, attn_o) to iGPU (0 extra weight RAM!)
    //   - Keeps CPU Gracemont cores cool (Thermal Decoupling -> prevents 90C PL1 throttling before decode!)
    //   - Groups MoE experts across all B=64 tokens (reads each hot/cold expert ONCE per 64 tokens -> 2x less NVMe io_wait!)
    //   - Writes exact [B x 8192] trunk residuals into `out_h_chunk` for exact blk.40 MTP KV priming!
    Qwen4StepStats forward_prefill_igpu_chunk(
        const int32_t *token_ids, int B, int start_pos, bool compute_last_logit,
        std::vector<float> &out_h_chunk, std::vector<float> *out_df_aux_chunk = nullptr,
        Qwen4PrefillPipeline *pipe = nullptr, int pipe_slot = 0) {
        assert(igpu_prefill.ready && B >= 1 && B <= IgpuA2PrefillEngine::MAX_B && start_pos + B <= max_seq_len);
        const double t0 = now_ms();
        Qwen4StepStats st{};
        auto run_gpu_capture = [&](const float *X, int K, bool fwht, uint64_t seed, const float *inv,
                                   const IgpuA2PrefillEngine::MatDispatch *ms, int n_mats) -> const float * {
            if (!pipe) {
                igpu_prefill.run_dense_8l_multi(X, B, K, fwht, seed, inv, num_threads, ms, n_mats, -1, 0);
                return igpu_prefill.y_f32_ptr(0);
            }
            std::lock_guard<std::mutex> lk(pipe->gpu_mu);
            igpu_prefill.run_dense_8l_multi(X, B, K, fwht, seed, inv, num_threads, ms, n_mats, -1, pipe_slot);
            return igpu_prefill.y_f32_ptr(pipe_slot);
        };

        if (static_cast<int>(token_history.size()) < start_pos + B) {
            token_history.resize(static_cast<std::size_t>(start_pos + B), 0);
        }
        for (int b = 0; b < B; ++b) token_history[static_cast<std::size_t>(start_pos + b)] = token_ids[b];

        out_h_chunk.resize(static_cast<std::size_t>(B) * HC_DIM);
        std::vector<float> MIXED_X(static_cast<std::size_t>(B) * D_MODEL);
        std::vector<float> DN_OUT(static_cast<std::size_t>(B) * 4096ULL);
        std::vector<float> ATTN_INJ(static_cast<std::size_t>(B) * HC_MULT);
        std::vector<float> FFN_INJ(static_cast<std::size_t>(B) * HC_MULT);
        std::vector<float> MOE_TERMS(static_cast<std::size_t>(B) * (TOP_K + 1) * D_MODEL);
        std::vector<float> SH_GATE(static_cast<std::size_t>(B));
        std::vector<float> RLOG(static_cast<std::size_t>(B) * N_EXPERTS);
        std::vector<A24LTile256Activation> all_act_2048(static_cast<std::size_t>(B));

        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);
        for (int b = 0; b < B; ++b) {
            alignas(32) float emb0[D_MODEL];
            dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(token_ids[b]) * te_rb, tok_embd_type, emb0, D_MODEL);
            float *rh = out_h_chunk.data() + static_cast<std::size_t>(b) * HC_DIM;
            for (int c = 0; c < HC_MULT; ++c) std::memcpy(rh + c * D_MODEL, emb0, D_MODEL * sizeof(float));
        }

        constexpr float DN_Q_SCALE = 1.0f / 11.3137085f;
        constexpr float GQA_SCALE  = 1.0f / 16.0f;

        // Reusable per-chunk scratch: avoids re-allocating multi-MB per-layer buffers (mmap/page-fault churn).
        std::vector<float> qkv_conv_scratch(static_cast<std::size_t>(B) * 8192ULL);
        std::vector<float> ba_all_scratch(static_cast<std::size_t>(B) * 64ULL);
        std::vector<float> Q_ALL_scratch(static_cast<std::size_t>(B) * 4096ULL);
        std::vector<float> G_ALL_scratch(static_cast<std::size_t>(B) * 4096ULL);
        std::vector<float> IDXK_ALL_scratch(max_seq_len > QSA_TOP_K ? static_cast<std::size_t>(B) * QSA_IDX_DIM : 0ULL);
        struct GExpUse { int b; float w; int k; };
        struct PrefJob { int ei; int g0; int nb; };
        std::array<std::vector<GExpUse>, N_EXPERTS> exp_groups_scratch;
        std::vector<int> hot_eids_scratch, cold_eids_scratch, cold_slot_scratch;
        std::vector<int> sel_slot_scratch, sel_ci_scratch;
        std::vector<IoReadReq> reqs_scratch;
        std::vector<int> cold_done_scratch;
        std::vector<BlockQ8_0> router_xq_scratch(static_cast<std::size_t>(B) * (D_MODEL / 32));
        std::vector<int> router_top_e_scratch(static_cast<std::size_t>(B) * TOP_K);
        std::vector<float> router_top_w_scratch(static_cast<std::size_t>(B) * TOP_K);
        std::vector<int> router_kact_scratch(static_cast<std::size_t>(B));
        std::vector<PrefJob> hot_jobs_scratch, cold_jobs_scratch;
        hot_eids_scratch.reserve(N_EXPERTS); cold_eids_scratch.reserve(N_EXPERTS);
        hot_jobs_scratch.reserve(static_cast<std::size_t>(N_EXPERTS) * 2ULL);
        cold_jobs_scratch.reserve(COLD_WAVE * 2);
        reqs_scratch.reserve(COLD_WAVE);
        cold_done_scratch.reserve(COLD_WAVE);

        auto signal_attn_state = [&](int l) {
            if (pipe && pipe_slot == 0) {
                std::lock_guard<std::mutex> lk(pipe->cv_mu);
                pipe->state_layers_a = l + 1;
                pipe->cv.notify_all();
            }
        };
        for (int l = 0; l < N_LAYERS; ++l) {
            if (pipe && pipe_slot == 1) {
                std::unique_lock<std::mutex> lk(pipe->cv_mu);
                pipe->cv.wait(lk, [&]() { return pipe->error != nullptr || pipe->state_layers_a > l; });
                if (pipe->error) return st;
            }
            auto &L = layers[static_cast<std::size_t>(l)];
            const Qwen35LayerSmoothScales *sq = &cache.smooth_scales(l);

            // Layer 1 Engram / PLE in QD=64 (4-token x 16 heads) io_uring batches!
            if (L.is_ple && engram_enabled) {
                const double tp0 = now_ms();
                const int nh = static_cast<int>(ple_cfg.n_heads);
                alignas(32) float b_ple_emb[4 * D_MODEL];
                int32_t ple_rows_flat[4 * 32]{};
                std::vector<int32_t> prof_rows;
                if (prefill_prof.enabled) prof_rows.reserve(static_cast<std::size_t>(B) * static_cast<std::size_t>(nh));
                for (int b0 = 0; b0 < B; b0 += 4) {
                    const int nb = std::min(4, B - b0);
                    for (int j = 0; j < nb; ++j) {
                        qwen4_ple_hash_rows(ple_cfg, token_history.data(), start_pos + b0 + j, ple_rows_flat + j * nh);
                        if (prefill_prof.enabled) {
                            prof_rows.insert(prof_rows.end(), ple_rows_flat + j * nh, ple_rows_flat + (j + 1) * nh);
                        }
                    }
                    const double te_io0 = prefill_prof.enabled ? now_ms() : 0.0;
                    engram_io.submit_async_batch(ple_rows_flat, nb);
                    if (user_engram_enabled && active_ingest_builder == nullptr) {
                        uint64_t ue_hashes[4]{};
                        for (int j = 0; j < nb; ++j) {
                            ue_hashes[j] = user_engram_ngram_hash(token_history.data(), start_pos + b0 + j, ple_cfg.eos_token_id);
                        }
                        user_engram_io.submit_async_batch(ue_hashes, nb);
                    }
                    engram_io.wait_and_dequant_batch(b_ple_emb, nb);
                    if (active_ingest_builder != nullptr) {
                        for (int j = 0; j < nb; ++j) {
                            const int b = b0 + j;
                            const int gpos = start_pos + b;
                            if (gpos < ingest_skip_prefix) continue;
                            alignas(32) float ctx_vec[D_MODEL]{};
                            const float *hc_b = out_h_chunk.data() + static_cast<std::size_t>(b) * HC_DIM;
                            for (int c = 0; c < HC_MULT; ++c) {
                                const float *s = hc_b + c * D_MODEL;
                                for (int d = 0; d < D_MODEL; ++d) ctx_vec[d] += 0.25f * s[d];
                            }
                            const float surp = compute_engram_surprise(ctx_vec, b_ple_emb + j * D_MODEL, D_MODEL);
                            const uint64_t nhash = user_engram_ngram_hash(token_history.data(), gpos, ple_cfg.eos_token_id);
                            active_ingest_builder->observe_token(token_ids[b], nhash, ctx_vec, surp);
                        }
                    } else if (user_engram_enabled) {
                        const double tu0 = now_ms();
                        st.user_engram_hits += user_engram_io.wait_and_blend_batch(b_ple_emb, nb, &st.user_engram_tries);
                        st.user_engram_io_ms += (now_ms() - tu0);
                    }
                    const double te_cpu0 = prefill_prof.enabled ? now_ms() : 0.0;
                    if (prefill_prof.enabled) prefill_prof.engram_io_ms += (te_cpu0 - te_io0);
                    if (!ingest_stop_after_ple) {
                        for (int j = 0; j < nb; ++j) {
                            qwen4_ple_forward_token(
                                b_ple_emb + j * D_MODEL, out_h_chunk.data() + static_cast<std::size_t>(b0 + j) * HC_DIM,
                                L.ple_key_ram.data(), L.t_ple_key,
                                L.ple_value_ram.data(), L.t_ple_value,
                                L.ple_norm_key.data(), L.ple_norm_query.data(), L.ple_norm_conv.data(),
                                L.ple_conv1d.data(), ple_conv_state.data(),
                                D_MODEL, HC_MULT, static_cast<int>(ple_cfg.conv_kernel), static_cast<int>(ple_cfg.ngram_size),
                                rms_eps, num_threads);
                        }
                    }
                    if (prefill_prof.enabled) prefill_prof.engram_cpu_ms += (now_ms() - te_cpu0);
                }
                if (prefill_prof.enabled) prefill_prof.record_engram_chunk(prof_rows);
                st.ple_ms += (now_ms() - tp0);
                if (active_ingest_builder != nullptr && ingest_stop_after_ple) {
                    st.total_ms = now_ms() - t0;
                    return st;
                }
            }

            // Pre-Attention HC Mix: Wave 8A/8C L2-pinned B_hc<=64 Q4_0 VNNI (keeps xq_dn=640 KiB inside 2 MiB L2 even at B=256!)
            const double th0 = now_ms();
            if (use_q4_hc) {
                for (int h0 = 0; h0 < B; h0 += 64) {
                    const int nb_hc = std::min(64, B - h0);
                    qwen4_hc_mix_q4_0_prefill(out_h_chunk.data() + static_cast<std::size_t>(h0) * HC_DIM, nb_hc, L.hc_attn_norm.data(),
                                              L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                              D_MODEL, HC_MULT, HC_LR, rms_eps,
                                              MIXED_X.data() + static_cast<std::size_t>(h0) * D_MODEL,
                                              ATTN_INJ.data() + static_cast<std::size_t>(h0) * HC_MULT, num_threads);
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 4) {
                    const int nb = std::min(4, B - b0);
                    const float *prh[4]; float *pmx[4], *pinj[4];
                    for (int j = 0; j < nb; ++j) {
                        prh[j]  = out_h_chunk.data() + static_cast<std::size_t>(b0 + j) * HC_DIM;
                        pmx[j]  = MIXED_X.data()     + static_cast<std::size_t>(b0 + j) * D_MODEL;
                        pinj[j] = ATTN_INJ.data()    + static_cast<std::size_t>(b0 + j) * HC_MULT;
                    }
                    qwen4_hc_mix_batch(prh, nb, L.hc_attn_norm.data(),
                                       L.hc_attn_down_inj_ram.data(), nullptr, L.hc_attn_up_ram.data(),
                                       D_MODEL, HC_MULT, HC_LR, rms_eps, pmx, pinj, num_threads);
                }
            }
            st.hc_ms += (now_ms() - th0);

            if (out_df_aux_chunk && capture_dflash_aux && dflash_hook_mode == 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti] + 1) {
                        const std::size_t stride = static_cast<std::size_t>(DFLASH_NTGT * D_MODEL);
                        if (out_df_aux_chunk->size() != static_cast<std::size_t>(B) * stride) {
                            out_df_aux_chunk->resize(static_cast<std::size_t>(B) * stride);
                        }
                        for (int b = 0; b < B; ++b) {
                            std::memcpy(out_df_aux_chunk->data() + static_cast<std::size_t>(b) * stride + static_cast<std::size_t>(ti) * D_MODEL,
                                        MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL, D_MODEL * sizeof(float));
                        }
                    }
                }
            }

            const double td0 = now_ms();
            const float *gpu_blk_out_ptr = nullptr;
            if (!L.is_full_attn) {
                // iGPU Submit #1: Fused QKV [8192x2048] + Gate [4096x2048] across all B tokens!
                IgpuA2PrefillEngine::MatDispatch ms[2] = {
                    {L.c_attn_qkv,  8192, 0,                                8192},
                    {L.c_attn_gate, 4096, static_cast<uint32_t>(B) * 8192U, 4096}
                };
                const double tg0 = prefill_prof.enabled ? now_ms() : 0.0;
                const float *gpu_base = run_gpu_capture(MIXED_X.data(), D_MODEL, true, q4_layer_seed(l, 0),
                                                        sq->inv_s_attn, ms, 2);
                const double tdn0 = prefill_prof.enabled ? now_ms() : 0.0;
                if (prefill_prof.enabled) { prefill_prof.igpu_compute_ms += (tdn0 - tg0); prefill_prof.igpu_submits++; }
                const float *gpu_qkv = gpu_base;
                const float *gpu_z   = gpu_base + static_cast<std::size_t>(B) * 8192ULL;

                const int dli = dn_idx[static_cast<std::size_t>(l)];
                float *cs0 = dn_conv_state.data() + static_cast<std::size_t>(dli) * 3ULL * 8192ULL;
                float *cs1 = cs0 + 8192;
                float *cs2 = cs0 + 16384;
                uint16_t *S_layer = dn_state.data() + static_cast<std::size_t>(dli) * DN_V_HEADS * 16384ULL;

                std::vector<float> &qkv_conv = qkv_conv_scratch;
                std::vector<float> &ba_all = ba_all_scratch;

                if (L.t_ssm_ba == 30 || L.t_ssm_ba == 8) {
                    const float *pxb[256];
                    float *pyb[256];
                    for (int b = 0; b < B; ++b) {
                        pxb[b] = MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL;
                        pyb[b] = ba_all.data() + static_cast<std::size_t>(b) * 64ULL;
                    }
                    for (int b0 = 0; b0 < B; b0 += 4) {
                        if (L.t_ssm_ba == 30) gemm_bf16_avx2_batch(L.ssm_ba_ram.data(), 64, D_MODEL, pxb + b0, std::min(4, B - b0), pyb + b0, num_threads);
                        else gemm_q8_0_vnni_batch(L.ssm_ba_ram.data(), pxb + b0, std::min(4, B - b0), pyb + b0, 64, D_MODEL, num_threads);
                    }
                } else {
                    #pragma omp parallel for schedule(static) num_threads(num_threads)
                    for (int b = 0; b < B; ++b) {
                        gemv_ggml_avx2(L.ssm_ba_ram.data(), L.t_ssm_ba, MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL,
                                       ba_all.data() + static_cast<std::size_t>(b) * 64ULL, 64, D_MODEL, 1);
                    }
                }

                // Strip-mined causal conv1d + SiLU (256-ch strips -> contiguous L1D!)
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int c0 = 0; c0 < 8192; c0 += 256) {
                    alignas(32) float s0[256], s1[256], s2[256];
                    std::memcpy(s0, cs0 + c0, 256 * sizeof(float));
                    std::memcpy(s1, cs1 + c0, 256 * sizeof(float));
                    std::memcpy(s2, cs2 + c0, 256 * sizeof(float));
                    const float *tw0 = L.ssm_conv1d_t.data();
                    const float *tw1 = tw0 + 8192;
                    const float *tw2 = tw1 + 8192;
                    const float *tw3 = tw2 + 8192;
                    for (int b = 0; b < B; ++b) {
                        const float *src = gpu_qkv + static_cast<std::size_t>(b) * 8192ULL + c0;
                        float *dst = qkv_conv.data() + static_cast<std::size_t>(b) * 8192ULL + c0;
                        for (int i = 0; i < 256; i += 8) {
                            const int off = c0 + i;
                            const __m256 cur = _mm256_loadu_ps(src + i);
                            const __m256 v0 = _mm256_load_ps(s0 + i);
                            const __m256 v1 = _mm256_load_ps(s1 + i);
                            const __m256 v2 = _mm256_load_ps(s2 + i);
                            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(tw1 + off), v1);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw0 + off), v0, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw2 + off), v2, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(tw3 + off), cur, acc);
                            _mm256_store_ps(s0 + i, v1);
                            _mm256_store_ps(s1 + i, v2);
                            _mm256_store_ps(s2 + i, cur);
                            alignas(32) float av[8];
                            _mm256_store_ps(av, acc);
                            for (int j = 0; j < 8; ++j) dst[i + j] = q4_silu(av[j]);
                        }
                    }
                    std::memcpy(cs0 + c0, s0, 256 * sizeof(float));
                    std::memcpy(cs1 + c0, s1, 256 * sizeof(float));
                    std::memcpy(cs2 + c0, s2, 256 * sizeof(float));
                }

                // Q/K L2 normalization across all B tokens
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int b = 0; b < B; ++b) {
                    float *Q_base = qkv_conv.data() + static_cast<std::size_t>(b) * 8192ULL;
                    float *K_base = Q_base + 2048;
                    for (int h = 0; h < DN_QK_HEADS; ++h) {
                        float *qh = Q_base + h * DN_HDIM, *kh = K_base + h * DN_HDIM;
                        double nq = 0.0, nk = 0.0;
                        for (int d = 0; d < DN_HDIM; ++d) { nq += qh[d] * qh[d]; nk += kh[d] * kh[d]; }
                        const float iq = DN_Q_SCALE / static_cast<float>(std::sqrt(nq + static_cast<double>(rms_eps)));
                        const float ik = 1.0f / static_cast<float>(std::sqrt(nk + static_cast<double>(rms_eps)));
                        for (int d = 0; d < DN_HDIM; ++d) { qh[d] *= iq; kh[d] *= ik; }
                    }
                }

                // L1D-Pinned 32-Head DeltaNet Recurrence across all B tokens (reads each S[vh] ONCE from RAM for all 64 tokens!)
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int vh = 0; vh < DN_V_HEADS; ++vh) {
                    const int qkh = vh % DN_QK_HEADS;
                    uint16_t *S = S_layer + static_cast<std::size_t>(vh) * 16384ULL;
                    alignas(32) float S_loc[16384];
                    for (int i = 0; i < 16384; i += 8) {
                        _mm256_store_ps(S_loc + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(S + i))));
                    }
                    for (int b = 0; b < B; ++b) {
                        const float *qb = qkv_conv.data() + static_cast<std::size_t>(b) * 8192ULL;
                        const float *qh = qb + qkh * DN_HDIM;
                        const float *kh = qb + 2048 + qkh * DN_HDIM;
                        const float *vh_p = qb + 4096 + vh * DN_HDIM;
                        const float *zh = gpu_z + static_cast<std::size_t>(b) * 4096ULL + vh * DN_HDIM;
                        float *oh = DN_OUT.data() + static_cast<std::size_t>(b) * 4096ULL + vh * DN_HDIM;
                        const float *ba = ba_all.data() + static_cast<std::size_t>(b) * 64ULL;
                        const float beta  = q4_sigmoid(ba[vh]);
                        const float alpha = ba[DN_V_HEADS + vh];
                        const float sp = (alpha + L.ssm_dt_bias[vh] > 20.0f) ? (alpha + L.ssm_dt_bias[vh]) : std::log1p(std::exp(alpha + L.ssm_dt_bias[vh]));
                        const float decay = std::exp(L.ssm_a[vh] * sp);
                        const __m256 vdec = _mm256_set1_ps(decay);
                        for (int r = 0; r < DN_HDIM; ++r) {
                            float *Sr = S_loc + static_cast<std::size_t>(r) * DN_HDIM;
                            __m256 mkv = _mm256_setzero_ps();
                            for (int c = 0; c < DN_HDIM; c += 8) {
                                const __m256 sv = _mm256_mul_ps(_mm256_load_ps(Sr + c), vdec);
                                _mm256_store_ps(Sr + c, sv);
                                mkv = _mm256_fmadd_ps(sv, _mm256_loadu_ps(kh + c), mkv);
                            }
                            const float delta = beta * (vh_p[r] - hsum256_ps_qk(mkv));
                            const __m256 vdel = _mm256_set1_ps(delta);
                            __m256 mo = _mm256_setzero_ps();
                            for (int c = 0; c < DN_HDIM; c += 8) {
                                const __m256 sv = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh + c), _mm256_load_ps(Sr + c));
                                _mm256_store_ps(Sr + c, sv);
                                mo = _mm256_fmadd_ps(sv, _mm256_loadu_ps(qh + c), mo);
                            }
                            oh[r] = hsum256_ps_qk(mo);
                        }
                        q4_rms_norm_vec(oh, L.ssm_norm.data(), oh, DN_HDIM, rms_eps);
                        for (int r = 0; r < DN_HDIM; ++r) oh[r] *= q4_sigmoid(zh[r]);
                    }
                    for (int i = 0; i < 16384; i += 8) {
                        _mm_storeu_si128(reinterpret_cast<__m128i *>(S + i), _mm256_cvtps_ph(_mm256_load_ps(S_loc + i), _MM_FROUND_TO_NEAREST_INT));
                    }
                }
                signal_attn_state(l);

                // iGPU Submit #2: ssm_out [2048x4096] across all B tokens!
                const double tg1 = prefill_prof.enabled ? now_ms() : 0.0;
                if (prefill_prof.enabled) prefill_prof.cpu_deltanet_ms += (tg1 - tdn0);
                IgpuA2PrefillEngine::MatDispatch mo = {L.c_ssm_out, D_MODEL, 0, D_MODEL};
                gpu_blk_out_ptr = run_gpu_capture(DN_OUT.data(), 4096, true, q4_layer_seed(l, 1),
                                                  sq->inv_s_out, &mo, 1);
                if (prefill_prof.enabled) { prefill_prof.igpu_compute_ms += (now_ms() - tg1); prefill_prof.igpu_submits++; }
            } else {
                // ---- QSA Attention: iGPU Submit #1 (Q [8192] + K [512] + V [512]) ----
                const int gqi = gqa_idx[static_cast<std::size_t>(l)];
                IgpuA2PrefillEngine::MatDispatch ms[3] = {
                    {L.c_attn_q, 8192, 0,                                  8192},
                    {L.c_attn_k, 512,  static_cast<uint32_t>(B) * 8192U,   512},
                    {L.c_attn_v, 512,  static_cast<uint32_t>(B) * 8704U,   512}
                };
                const double tg0 = prefill_prof.enabled ? now_ms() : 0.0;
                const float *gpu_base = run_gpu_capture(MIXED_X.data(), D_MODEL, true, q4_layer_seed(l, 0),
                                                        sq->inv_s_attn, ms, 3);
                const double tqsa0 = prefill_prof.enabled ? now_ms() : 0.0;
                if (prefill_prof.enabled) { prefill_prof.igpu_compute_ms += (tqsa0 - tg0); prefill_prof.igpu_submits++; }
                const float *gpu_q = gpu_base;
                const float *gpu_k = gpu_base + static_cast<std::size_t>(B) * 8192ULL;
                const float *gpu_v = gpu_base + static_cast<std::size_t>(B) * 8704ULL;

                int8_t   *kc = k_cache[static_cast<std::size_t>(gqi)].data();
                int8_t   *vc = v_cache[static_cast<std::size_t>(gqi)].data();
                uint16_t *ks = k_scale[static_cast<std::size_t>(gqi)].data();
                uint16_t *vs = v_scale[static_cast<std::size_t>(gqi)].data();

                // Wave 8B: Parallel Q/K norm + RoPE + INT8 KV quantize + idx_k across all B tokens
                std::vector<float> &Q_ALL = Q_ALL_scratch;
                std::vector<float> &G_ALL = G_ALL_scratch;
                std::vector<float> &IDXK_ALL = IDXK_ALL_scratch;
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int b = 0; b < B; ++b) {
                    const int pos = start_pos + b;
                    float *q_cur = Q_ALL.data() + static_cast<std::size_t>(b) * 4096ULL;
                    float *g_cur = G_ALL.data() + static_cast<std::size_t>(b) * 4096ULL;
                    alignas(32) float k_cur[512];
                    for (int h = 0; h < GQA_Q_HEADS; ++h) {
                        const float *src = gpu_q + static_cast<std::size_t>(b) * 8192ULL + static_cast<std::size_t>(h) * 512ULL;
                        q4_rms_norm_vec(src, L.attn_q_norm.data(), q_cur + h * GQA_HDIM, GQA_HDIM, rms_eps);
                        std::memcpy(g_cur + h * GQA_HDIM, src + GQA_HDIM, GQA_HDIM * sizeof(float));
                    }
                    std::memcpy(k_cur, gpu_k + static_cast<std::size_t>(b) * 512ULL, 512 * sizeof(float));
                    for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                        q4_rms_norm_vec(k_cur + kvh * GQA_HDIM, L.attn_k_norm.data(), k_cur + kvh * GQA_HDIM, GQA_HDIM, rms_eps);
                    }
                    apply_partial_rope_neox(q_cur, GQA_Q_HEADS,  GQA_HDIM, pos);
                    apply_partial_rope_neox(k_cur, GQA_KV_HEADS, GQA_HDIM, pos);

                    const float *v_cur = gpu_v + static_cast<std::size_t>(b) * 512ULL;
                    for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                        const std::size_t head_slot = static_cast<std::size_t>(pos) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                        q4_quantize_kv_head_i8(k_cur + kvh * GQA_HDIM, kc + head_slot * GQA_HDIM, &ks[head_slot], GQA_HDIM);
                        q4_quantize_kv_head_i8(v_cur + kvh * GQA_HDIM, vc + head_slot * GQA_HDIM, &vs[head_slot], GQA_HDIM);
                    }
                    if (max_seq_len > QSA_TOP_K) {
                        gemv_ggml_avx2(L.idx_k_proj_ram.data(), L.t_idx_k, MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL,
                                       IDXK_ALL.data() + static_cast<std::size_t>(b) * QSA_IDX_DIM, QSA_IDX_DIM, D_MODEL, 1);
                    }
                }

                // Update 8-slot idx_k_raw ring & FP16 idx_k_pool in exact token order
                if (max_seq_len > QSA_TOP_K) {
                    float    *kr = idx_k_raw[static_cast<std::size_t>(gqi)].data();
                    uint16_t *kp = idx_k_pool[static_cast<std::size_t>(gqi)].data();
                    for (int b = 0; b < B; ++b) {
                        const int pos = start_pos + b;
                        std::memcpy(kr + static_cast<std::size_t>(pos & 7) * QSA_IDX_DIM,
                                    IDXK_ALL.data() + static_cast<std::size_t>(b) * QSA_IDX_DIM,
                                    QSA_IDX_DIM * sizeof(float));
                        if ((pos + 1) % QSA_KPOOL == 0) {
                            const int blk = pos / QSA_KPOOL;
                            alignas(32) float pool_f[QSA_IDX_DIM]{};
                            for (int j = 0; j < QSA_KPOOL; ++j) {
                                const float *s = kr + static_cast<std::size_t>((blk * QSA_KPOOL + j) & 7) * QSA_IDX_DIM;
                                for (int d = 0; d < QSA_IDX_DIM; ++d) pool_f[d] += s[d] * (1.0f / QSA_KPOOL);
                            }
                            q4_rms_norm_vec(pool_f, L.idx_k_norm.data(), pool_f, QSA_IDX_DIM, rms_eps);
                            apply_partial_rope_neox(pool_f, 1, QSA_IDX_DIM, blk * QSA_KPOOL);
                            q4_f32_to_f16_vec(pool_f, kp + static_cast<std::size_t>(blk) * QSA_IDX_DIM, QSA_IDX_DIM);
                        }
                    }
                }

                signal_attn_state(l);

                // Wave 8B: Tiled Flash-QSA with AVX-VNNI (vpdpbusd) & Online Softmax
                if (start_pos + B <= QSA_TOP_K) {
                    // Dense causal path: B_q=8 tokens x 8 GQA heads = 64 queries per 1 KV load!
                    const int n_bg = (B + 7) / 8;
                    const int n_jobs = n_bg * GQA_KV_HEADS;
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
                    for (int job = 0; job < n_jobs; ++job) {
                        const int grp = job / GQA_KV_HEADS;
                        const int kvh = job % GQA_KV_HEADS;
                        const int b0 = grp * 8;
                        const int bq = std::min(8, B - b0);
                        const float *q_ptrs[8], *g_ptrs[8];
                        float *o_ptrs[8];
                        for (int j = 0; j < bq; ++j) {
                            q_ptrs[j] = Q_ALL.data()  + static_cast<std::size_t>(b0 + j) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM;
                            g_ptrs[j] = G_ALL.data()  + static_cast<std::size_t>(b0 + j) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM;
                            o_ptrs[j] = DN_OUT.data() + static_cast<std::size_t>(b0 + j) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM;
                        }
                        qwen4_qsa_flash_vnni_gqa8_causal_batch(q_ptrs, g_ptrs, bq, start_pos + b0,
                                                               kc, ks, vc, vs, kvh, GQA_KV_HEADS, GQA_SCALE, o_ptrs);
                    }
                } else {
                    // Sparse / transition path: parallel idx_q + QSA select, then 8-GQA-head Flash-VNNI per (b, kvh)!
                    std::vector<std::vector<int>> sel_all(static_cast<std::size_t>(B));
                    if (max_seq_len > QSA_TOP_K) {
                        const uint16_t *kp = idx_k_pool[static_cast<std::size_t>(gqi)].data();
                        #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
                        for (int b = 0; b < B; ++b) {
                            const int pos = start_pos + b;
                            if (pos + 1 > QSA_TOP_K) {
                                alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];
                                gemv_ggml_avx2(L.idx_q_proj_ram.data(), L.t_idx_q, MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL,
                                               qi, QSA_IDX_H * QSA_IDX_DIM, D_MODEL, 1);
                                for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi + h * QSA_IDX_DIM, L.idx_q_norm.data(), qi + h * QSA_IDX_DIM, QSA_IDX_DIM, rms_eps);
                                apply_partial_rope_neox(qi, QSA_IDX_H, QSA_IDX_DIM, pos);
                                qwen4_qsa_select_tokens_f16(qi, kp, pos, QSA_KPOOL, QSA_TOP_K, QSA_IDX_H, QSA_IDX_DIM, sel_all[static_cast<std::size_t>(b)]);
                            }
                        }
                    }
                    const int n_jobs = B * GQA_KV_HEADS;
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
                    for (int job = 0; job < n_jobs; ++job) {
                        const int b   = job / GQA_KV_HEADS;
                        const int kvh = job % GQA_KV_HEADS;
                        const int pos = start_pos + b;
                        const auto &sp = sel_all[static_cast<std::size_t>(b)];
                        const bool use_sp = !sp.empty();
                        const int n_att = use_sp ? static_cast<int>(sp.size()) : (pos + 1);
                        qwen4_qsa_flash_vnni_gqa8(
                            Q_ALL.data()  + static_cast<std::size_t>(b) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM,
                            G_ALL.data()  + static_cast<std::size_t>(b) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM,
                            kc, ks, vc, vs, kvh, GQA_KV_HEADS, GQA_HDIM, GQA_SCALE,
                            use_sp ? sp.data() : nullptr, n_att,
                            DN_OUT.data() + static_cast<std::size_t>(b) * 4096ULL + static_cast<std::size_t>(kvh) * 8ULL * GQA_HDIM);
                    }
                }
                // iGPU Submit #2: attn_o [2048x4096] across all B tokens!
                const double tg1 = prefill_prof.enabled ? now_ms() : 0.0;
                if (prefill_prof.enabled) prefill_prof.cpu_qsa_ms += (tg1 - tqsa0);
                IgpuA2PrefillEngine::MatDispatch mo = {L.c_attn_o, D_MODEL, 0, D_MODEL};
                gpu_blk_out_ptr = run_gpu_capture(DN_OUT.data(), 4096, true, q4_layer_seed(l, 1),
                                                  sq->inv_s_out, &mo, 1);
                if (prefill_prof.enabled) { prefill_prof.igpu_compute_ms += (now_ms() - tg1); prefill_prof.igpu_submits++; }
            }
            st.dense_ms += (now_ms() - td0);

            // Post-Attention HC Combine (directly from iGPU y_f32_ptr()!) + Pre-FFN HC Mix
            const double th1 = now_ms();
            const float *gpu_blk_out = gpu_blk_out_ptr;
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && B > 1)
            for (int b = 0; b < B; ++b) {
                qwen4_hc_combine(out_h_chunk.data() + static_cast<std::size_t>(b) * HC_DIM,
                                 gpu_blk_out + static_cast<std::size_t>(b) * D_MODEL,
                                 ATTN_INJ.data() + static_cast<std::size_t>(b) * HC_MULT, D_MODEL, HC_MULT);
            }
            if (use_q4_hc) {
                for (int h0 = 0; h0 < B; h0 += 64) {
                    const int nb_hc = std::min(64, B - h0);
                    qwen4_hc_mix_q4_0_prefill(out_h_chunk.data() + static_cast<std::size_t>(h0) * HC_DIM, nb_hc, L.hc_ffn_norm.data(),
                                              L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                              D_MODEL, HC_MULT, HC_LR, rms_eps,
                                              MIXED_X.data() + static_cast<std::size_t>(h0) * D_MODEL,
                                              FFN_INJ.data() + static_cast<std::size_t>(h0) * HC_MULT, num_threads);
                }
            } else {
                for (int b0 = 0; b0 < B; b0 += 4) {
                    const int nb = std::min(4, B - b0);
                    const float *prh[4]; float *pmx[4], *pinj[4];
                    for (int j = 0; j < nb; ++j) {
                        prh[j]  = out_h_chunk.data() + static_cast<std::size_t>(b0 + j) * HC_DIM;
                        pmx[j]  = MIXED_X.data()     + static_cast<std::size_t>(b0 + j) * D_MODEL;
                        pinj[j] = FFN_INJ.data()     + static_cast<std::size_t>(b0 + j) * HC_MULT;
                    }
                    qwen4_hc_mix_batch(prh, nb, L.hc_ffn_norm.data(),
                                       L.hc_ffn_down_inj_ram.data(), nullptr, L.hc_ffn_up_ram.data(),
                                       D_MODEL, HC_MULT, HC_LR, rms_eps, pmx, pinj, num_threads);
                }
            }
            st.hc_ms += (now_ms() - th1);

            // ---- Cross-64-Token Grouped MoE (1 DDR4/NVMe read per unique expert across ALL B=64 tokens!) ----
            const double tm0 = now_ms();
            if (pipe && pipe_slot == 1) {
                std::unique_lock<std::mutex> lk(pipe->cv_mu);
                pipe->cv.wait(lk, [&]() { return pipe->error != nullptr || pipe->done_layers_a > l; });
                if (pipe->error) return st;
            }
            std::unique_lock<std::mutex> moe_pipe_lock;
            if (pipe) moe_pipe_lock = std::unique_lock<std::mutex>(pipe->moe_mu);
            router_gemm_q8_fused(L.router_q8.data(), MIXED_X.data(), B, RLOG.data(),
                                 N_EXPERTS, D_MODEL, num_threads, router_xq_scratch.data());

            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int b = 0; b < B; ++b) {
                const float *mx = MIXED_X.data() + static_cast<std::size_t>(b) * D_MODEL;
                float sd = 0.0f;
                for (int k = 0; k < D_MODEL; ++k) sd += L.shexp_gate_w[static_cast<std::size_t>(k)] * mx[k];
                SH_GATE[static_cast<std::size_t>(b)] = q4_sigmoid(sd);
                prepare_a2_4l_tile256_act(mx, D_MODEL, true, q4_layer_seed(l, 2), all_act_2048[static_cast<std::size_t>(b)], sq->inv_s_moe);
            }

            auto &exp_groups = exp_groups_scratch;
            for (auto &eg : exp_groups) eg.clear();
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && B > 1)
            for (int b = 0; b < B; ++b) {
                float *rl = RLOG.data() + static_cast<std::size_t>(b) * N_EXPERTS;
                float rmax = rl[0];
                for (int e = 1; e < N_EXPERTS; ++e) if (rl[e] > rmax) rmax = rl[e];
                float rsum = 0.0f;
                for (int e = 0; e < N_EXPERTS; ++e) { rl[e] = std::exp(rl[e] - rmax); rsum += rl[e]; }
                std::pair<float, int> top8[N_EXPERTS];
                for (int e = 0; e < N_EXPERTS; ++e) top8[e] = {rl[e] / rsum, e};
                std::partial_sort(top8, top8 + TOP_K, top8 + N_EXPERTS, [](const auto &a, const auto &c) { return a.first > c.first; });
                int top_e[TOP_K]; float top_w[TOP_K];
                const int k_act = select_moe_top_p(top8, top_e, top_w, true);
                router_kact_scratch[static_cast<std::size_t>(b)] = k_act;
                for (int k = 0; k < k_act; ++k) {
                    router_top_e_scratch[static_cast<std::size_t>(b) * TOP_K + k] = top_e[k];
                    router_top_w_scratch[static_cast<std::size_t>(b) * TOP_K + k] = top_w[k];
                }
            }
            for (int b = 0; b < B; ++b) {
                const int k_act = router_kact_scratch[static_cast<std::size_t>(b)];
                st.active_experts += k_act;
                for (int k = 0; k < k_act; ++k) {
                    const int e = router_top_e_scratch[static_cast<std::size_t>(b) * TOP_K + k];
                    exp_groups[static_cast<std::size_t>(e)].push_back(
                        {b, router_top_w_scratch[static_cast<std::size_t>(b) * TOP_K + k], k});
                }
            }

            const bool is_a28_layer = cache.layer_is_a2_8l(l);
            const std::size_t layer_eb = static_cast<std::size_t>(cache.layer_expert_bytes(l));
            const std::size_t dn_off = is_a28_layer
                ? (Q35_EXPERT_A2_8L_GATE_BYTES + Q35_EXPERT_A2_8L_UP_BYTES)
                : (Q35_EXPERT_H25_GATE_BYTES   + Q35_EXPERT_H25_UP_BYTES);

            auto &hot_eids = hot_eids_scratch;
            auto &cold_eids = cold_eids_scratch;
            hot_eids.clear(); cold_eids.clear();
            for (int e = 0; e < N_EXPERTS; ++e) {
                if (exp_groups[static_cast<std::size_t>(e)].empty()) continue;
                const int cnt = static_cast<int>(exp_groups[static_cast<std::size_t>(e)].size());
                L.exp_profile_hits[static_cast<std::size_t>(e)] += static_cast<uint32_t>(cnt);
                const int slot = L.exp_to_slot[static_cast<std::size_t>(e)];
                if (slot >= 0) {
                    hot_eids.push_back(e);
                    st.hot_expert_hits += cnt;
                    L.slot_last_used[static_cast<std::size_t>(slot)] = ++L.lru_clock;
                    if (L.slot_hits[static_cast<std::size_t>(slot)] < 65000) L.slot_hits[static_cast<std::size_t>(slot)]++;
                } else {
                    cold_eids.push_back(e);
                    st.cold_expert_reads += cnt;
                }
            }

            // Fire first wave of up to 16 cold experts asynchronously via io_uring BEFORE running shared + hot!
            const int n_cold_tot = static_cast<int>(cold_eids.size());
            if (prefill_prof.enabled) {
                prefill_prof.moe_cold_unique_reads += static_cast<std::uint64_t>(n_cold_tot);
                prefill_prof.moe_cold_bytes        += static_cast<std::uint64_t>(n_cold_tot) * layer_eb;
                prefill_prof.moe_hot_unique_sum    += static_cast<std::uint64_t>(hot_eids.size());
                prefill_prof.moe_layer_chunks++;
            }
            // Zero-copy cold ingest: claim evictable hot slots (excluding hot experts of this batch) so the
            // O_DIRECT read lands straight in Hugepage hot RAM instead of cold_rx_bufs + memcpy promotion.
            auto &cold_slot = cold_slot_scratch;
            cold_slot.assign(static_cast<std::size_t>(n_cold_tot), -1);
            bool direct_all = false;
            if (pinned_hot_ram && hot_experts_per_layer > 0 && n_cold_tot > 0) {
                bool avoid_slot[256]{};
                for (int he : hot_eids) {
                    const int slot = L.exp_to_slot[static_cast<std::size_t>(he)];
                    if (slot >= 0) avoid_slot[static_cast<std::size_t>(slot)] = true;
                }
                auto &sel_slot = sel_slot_scratch;
                auto &sel_ci = sel_ci_scratch;
                sel_slot.clear(); sel_ci.clear();
                bool ok = true;
                for (int ci = 0; ci < n_cold_tot; ++ci) {
                    const int eid = cold_eids[static_cast<std::size_t>(ci)];
                    if (exp_groups[static_cast<std::size_t>(eid)].size() < 2) continue;
                    const int v = pick_hot_victim(L, avoid_slot);
                    if (v < 0) { ok = false; break; }
                    avoid_slot[static_cast<std::size_t>(v)] = true;
                    sel_slot.push_back(v);
                    sel_ci.push_back(ci);
                }
                if (ok) {
                    for (std::size_t k = 0; k < sel_slot.size(); ++k) {
                        const int ci = sel_ci[k];
                        assign_hot_slot(L, sel_slot[k], cold_eids[static_cast<std::size_t>(ci)]);
                        cold_slot[static_cast<std::size_t>(ci)] = sel_slot[k];
                    }
                    direct_all = true;
                }
            }
            (void)direct_all;
            const uint8_t *hot_base = pinned_hot_ram ? hot_exp_ram[static_cast<std::size_t>(l)].data() : nullptr;
            const int n_wave0 = std::min(COLD_WAVE, n_cold_tot);
            if (n_wave0 > 0) {
                auto &reqs = reqs_scratch;
                reqs.resize(static_cast<std::size_t>(n_wave0));
                for (int ci = 0; ci < n_wave0; ++ci) {
                    const int rnk = L.exp_to_rank[static_cast<std::size_t>(cold_eids[static_cast<std::size_t>(ci)])];
                    const int slot = cold_slot[static_cast<std::size_t>(ci)];
                    uint8_t *dst = (slot >= 0)
                        ? (const_cast<uint8_t *>(hot_base) + static_cast<std::size_t>(slot) * layer_eb)
                        : cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                    reqs[static_cast<std::size_t>(ci)] = {cache.expert_file_offset(l, rnk), dst, layer_eb};
                }
                cold_io->submit_batch(reqs);
            }

            // MOE_TERMS slots are all overwritten by shared/routed jobs when exact Top-8
            // routing is active; reduction into HC combine happens later in parallel.
            if (moe_top_p < 0.9999f) {
                std::memset(MOE_TERMS.data(), 0, MOE_TERMS.size() * sizeof(float));
            }

            // Shared expert in B=8 L2-hot sub-batches across threads
            #pragma omp parallel num_threads(num_threads)
            {
                const int tid = omp_get_thread_num();
                A24LTile256Activation *loc_512 = thread_bact_512[tid];
                alignas(32) float eg[8][MOE_INTER], eu[8][MOE_INTER], em[8][MOE_INTER], eo[8][D_MODEL];
                float *peg[8] = {eg[0], eg[1], eg[2], eg[3], eg[4], eg[5], eg[6], eg[7]};
                float *peu[8] = {eu[0], eu[1], eu[2], eu[3], eu[4], eu[5], eu[6], eu[7]};
                float *peo[8] = {eo[0], eo[1], eo[2], eo[3], eo[4], eo[5], eo[6], eo[7]};
                #pragma omp for schedule(static)
                for (int b0 = 0; b0 < B; b0 += 8) {
                    const int nb = std::min(8, B - b0);
                    gemm_a2_8l_tile256_batch_raw(L.c_sh_g, MOE_INTER, D_MODEL, &all_act_2048[static_cast<std::size_t>(b0)], nb, peg, 1);
                    gemm_a2_8l_tile256_batch_raw(L.c_sh_u, MOE_INTER, D_MODEL, &all_act_2048[static_cast<std::size_t>(b0)], nb, peu, 1);
                    for (int j = 0; j < nb; ++j) {
                        for (int i = 0; i < MOE_INTER; ++i) em[j][i] = q4_silu(eg[j][i]) * eu[j][i];
                        prepare_a2_4l_tile256_act(em[j], MOE_INTER, true, q4_layer_seed(l, 3), loc_512[j], sq->inv_s_shexp_dn);
                    }
                    gemm_a2_8l_tile256_batch_raw(L.c_sh_d, D_MODEL, MOE_INTER, loc_512, nb, peo, 1);
                    for (int j = 0; j < nb; ++j) {
                        const float sg = SH_GATE[static_cast<std::size_t>(b0 + j)];
                        float *dst = MOE_TERMS.data()
                                   + (static_cast<std::size_t>(b0 + j) * (TOP_K + 1)) * D_MODEL;
                        for (int i = 0; i < D_MODEL; ++i) dst[i] = sg * eo[j][i];
                    }
                }
            }

            // Hot grouped experts: flatten (expert, <=8-token group) into fine-grained jobs for
            // dynamic load balancing across threads (popular experts can span many groups).
            const int nt = std::clamp(num_threads, 1, MAX_THREADS);
            const int n_hot_e = static_cast<int>(hot_eids.size());
            auto &hot_jobs = hot_jobs_scratch;
            hot_jobs.clear();
            for (int hi = 0; hi < n_hot_e; ++hi) {
                const int eid = hot_eids[static_cast<std::size_t>(hi)];
                const int gsz = static_cast<int>(exp_groups[static_cast<std::size_t>(eid)].size());
                for (int g0 = 0; g0 < gsz; g0 += 8) {
                    hot_jobs.push_back({hi, g0, std::min(8, gsz - g0)});
                }
            }
            const int n_hot_jobs = static_cast<int>(hot_jobs.size());
            #pragma omp parallel num_threads(nt) if (nt > 1 && n_hot_jobs >= 2)
            {
                const int tid = omp_get_thread_num();
                A24LTile256Activation *loc_512 = thread_bact_512[tid];
                alignas(32) float eg[8][MOE_INTER], eu[8][MOE_INTER], em[8][MOE_INTER], eo[8][D_MODEL];
                float *peg[8] = {eg[0], eg[1], eg[2], eg[3], eg[4], eg[5], eg[6], eg[7]};
                float *peu[8] = {eu[0], eu[1], eu[2], eu[3], eu[4], eu[5], eu[6], eu[7]};
                float *peo[8] = {eo[0], eo[1], eo[2], eo[3], eo[4], eo[5], eo[6], eo[7]};
                #pragma omp for schedule(dynamic, 1)
                for (int ji = 0; ji < n_hot_jobs; ++ji) {
                    const PrefJob &job = hot_jobs[static_cast<std::size_t>(ji)];
                    const int eid = hot_eids[static_cast<std::size_t>(job.ei)];
                    const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                    const uint8_t *ep = hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(slot) * layer_eb;
                    const auto &grp = exp_groups[static_cast<std::size_t>(eid)];
                    const int g0 = job.g0, nb_g = job.nb;
                    const A24LTile256Activation *sub_in[8];
                    for (int j = 0; j < nb_g; ++j) sub_in[j] = &all_act_2048[static_cast<std::size_t>(grp[static_cast<std::size_t>(g0 + j)].b)];
                    if (is_a28_layer) {
                        gemm_a2_8l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                        gemm_a2_8l_tile256_batch_ptrs(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                    } else {
                        gemm_a2_4l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                        gemm_a2_4l_tile256_batch_ptrs(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                    }
                    for (int j = 0; j < nb_g; ++j) {
                        for (int i = 0; i < MOE_INTER; ++i) em[j][i] = q4_silu(eg[j][i]) * eu[j][i];
                        if (probe_teal) record_teal_probe(em[j], MOE_INTER);
                        prepare_a2_4l_tile256_act(em[j], MOE_INTER, true, q4_layer_seed(l, 4), loc_512[j], sq->inv_s_exp_dn);
                    }
                    gemm_a2_8l_tile256_batch_raw(ep + dn_off, D_MODEL, MOE_INTER, loc_512, nb_g, peo, 1);
                    for (int j = 0; j < nb_g; ++j) {
                        const auto &gu = grp[static_cast<std::size_t>(g0 + j)];
                        const int b = gu.b, k = gu.k;
                        const float w = gu.w;
                        float *dst = MOE_TERMS.data()
                                   + (static_cast<std::size_t>(b) * (TOP_K + 1) + static_cast<std::size_t>(k + 1)) * D_MODEL;
                        for (int i = 0; i < D_MODEL; ++i) dst[i] = w * eo[j][i];
                    }
                }
            }
            // Drain cold expert waves of 16 via io_uring + promote hottest
            double io_this = 0.0;
            for (int c_off = 0; c_off < n_cold_tot; c_off += COLD_WAVE) {
                const int cw = std::min(COLD_WAVE, n_cold_tot - c_off);
                if (c_off > 0) {
                    auto &reqs = reqs_scratch;
                    reqs.resize(static_cast<std::size_t>(cw));
                    for (int ci = 0; ci < cw; ++ci) {
                        const int gci = c_off + ci;
                        const int rnk = L.exp_to_rank[static_cast<std::size_t>(cold_eids[static_cast<std::size_t>(gci)])];
                        const int slot = cold_slot[static_cast<std::size_t>(gci)];
                        uint8_t *dst = (slot >= 0)
                            ? (const_cast<uint8_t *>(hot_base) + static_cast<std::size_t>(slot) * layer_eb)
                            : cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                        reqs[static_cast<std::size_t>(ci)] = {cache.expert_file_offset(l, rnk), dst, layer_eb};
                    }
                    cold_io->submit_batch(reqs);
                }
                // Stream cold-expert compute as io_uring reads complete: process completed
                // experts in small batches while the remaining O_DIRECT reads stay in flight.
                auto &cold_jobs = cold_jobs_scratch;
                auto &cold_done = cold_done_scratch;
                constexpr int COLD_STREAM_BATCH = 4;
                int cold_processed = 0;
                while (cold_processed < cw) {
                    const int want = std::min(COLD_STREAM_BATCH, cw - cold_processed);
                    const double tw0 = now_ms();
                    cold_io->wait_some_batch(static_cast<std::size_t>(want), cold_done);
                    io_this += (now_ms() - tw0);
                    if (cold_done.empty()) break;

                    // Flatten just-completed cold experts into fine-grained jobs, one per <=8-token group.
                    cold_jobs.clear();
                    for (int ci : cold_done) {
                        const int eid = cold_eids[static_cast<std::size_t>(c_off + ci)];
                        const int gsz = static_cast<int>(exp_groups[static_cast<std::size_t>(eid)].size());
                        for (int g0 = 0; g0 < gsz; g0 += 8) {
                            cold_jobs.push_back({ci, g0, std::min(8, gsz - g0)});
                        }
                    }
                    cold_processed += static_cast<int>(cold_done.size());
                    const int n_cold_jobs = static_cast<int>(cold_jobs.size());
                    #pragma omp parallel num_threads(nt) if (nt > 1 && n_cold_jobs >= 2)
                    {
                        const int tid = omp_get_thread_num();
                        A24LTile256Activation *loc_512 = thread_bact_512[tid];
                        alignas(32) float eg[8][MOE_INTER], eu[8][MOE_INTER], em[8][MOE_INTER], eo[8][D_MODEL];
                        float *peg[8] = {eg[0], eg[1], eg[2], eg[3], eg[4], eg[5], eg[6], eg[7]};
                        float *peu[8] = {eu[0], eu[1], eu[2], eu[3], eu[4], eu[5], eu[6], eu[7]};
                        float *peo[8] = {eo[0], eo[1], eo[2], eo[3], eo[4], eo[5], eo[6], eo[7]};
                        #pragma omp for schedule(dynamic, 1)
                        for (int ji = 0; ji < n_cold_jobs; ++ji) {
                            const PrefJob &job = cold_jobs[static_cast<std::size_t>(ji)];
                            const int ci = job.ei;
                            const int eid = cold_eids[static_cast<std::size_t>(c_off + ci)];
                            const int slot = cold_slot[static_cast<std::size_t>(c_off + ci)];
                            const uint8_t *ep = (slot >= 0)
                                ? (hot_base + static_cast<std::size_t>(slot) * layer_eb)
                                : cold_rx_bufs[static_cast<std::size_t>(ci)].data();
                            const auto &grp = exp_groups[static_cast<std::size_t>(eid)];
                            const int g0 = job.g0, nb_g = job.nb;
                            const A24LTile256Activation *sub_in[8];
                            for (int j = 0; j < nb_g; ++j) sub_in[j] = &all_act_2048[static_cast<std::size_t>(grp[static_cast<std::size_t>(g0 + j)].b)];
                            if (is_a28_layer) {
                                gemm_a2_8l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                                gemm_a2_8l_tile256_batch_ptrs(ep + Q35_EXPERT_A2_8L_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                            } else {
                                gemm_a2_4l_tile256_batch_ptrs(ep, MOE_INTER, D_MODEL, sub_in, nb_g, peg, 1);
                                gemm_a2_4l_tile256_batch_ptrs(ep + Q35_EXPERT_H25_GATE_BYTES, MOE_INTER, D_MODEL, sub_in, nb_g, peu, 1);
                            }
                            for (int j = 0; j < nb_g; ++j) {
                                for (int i = 0; i < MOE_INTER; ++i) em[j][i] = q4_silu(eg[j][i]) * eu[j][i];
                                if (probe_teal) record_teal_probe(em[j], MOE_INTER);
                                prepare_a2_4l_tile256_act(em[j], MOE_INTER, true, q4_layer_seed(l, 4), loc_512[j], sq->inv_s_exp_dn);
                            }
                            gemm_a2_8l_tile256_batch_raw(ep + dn_off, D_MODEL, MOE_INTER, loc_512, nb_g, peo, 1);
                            for (int j = 0; j < nb_g; ++j) {
                                const auto &gu = grp[static_cast<std::size_t>(g0 + j)];
                                const int b = gu.b, k = gu.k;
                                const float w = gu.w;
                                float *dst = MOE_TERMS.data()
                                           + (static_cast<std::size_t>(b) * (TOP_K + 1) + static_cast<std::size_t>(k + 1)) * D_MODEL;
                                for (int i = 0; i < D_MODEL; ++i) dst[i] = w * eo[j][i];
                            }
                        }
                    }
                }
                // Fallback promotions only for experts that could not claim a direct hot slot.
                if (!direct_all) {
                    for (int ci = 0; ci < cw; ++ci) {
                        const int eid = cold_eids[static_cast<std::size_t>(c_off + ci)];
                        const int slot = cold_slot[static_cast<std::size_t>(c_off + ci)];
                        const auto &grp = exp_groups[static_cast<std::size_t>(eid)];
                        if (slot < 0 && grp.size() >= 2) {
                            promote_expert_2q_lru(L, l, eid, cold_rx_bufs[static_cast<std::size_t>(ci)].data());
                        }
                    }
                }
            }
            st.io_wait_ms += io_this;
            st.moe_cpu_ms += (now_ms() - tm0) - io_this;
            if (pipe) moe_pipe_lock.unlock();

            // Post-FFN HC Combine fused with the exact ordered slot-sum reduction.
            // Runs after unlock and parallelizes the Top-8 term reduction across B tokens.
            const double th2 = now_ms();
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && B > 1)
            for (int b = 0; b < B; ++b) {
                alignas(32) float acc[D_MODEL];
                const float *base = MOE_TERMS.data() + static_cast<std::size_t>(b) * (TOP_K + 1) * D_MODEL;
                std::memcpy(acc, base, D_MODEL * sizeof(float));
                for (int slot = 1; slot <= TOP_K; ++slot) {
                    const float *term = base + static_cast<std::size_t>(slot) * D_MODEL;
                    for (int i = 0; i < D_MODEL; ++i) acc[i] += term[i];
                }
                qwen4_hc_combine(out_h_chunk.data() + static_cast<std::size_t>(b) * HC_DIM,
                                 acc,
                                 FFN_INJ.data() + static_cast<std::size_t>(b) * HC_MULT, D_MODEL, HC_MULT);
            }
            st.hc_ms += (now_ms() - th2);

            if (out_df_aux_chunk && capture_dflash_aux && dflash_hook_mode > 0) {
                for (int ti = 0; ti < DFLASH_NTGT; ++ti) {
                    if (l == dflash_target_layers[ti]) {
                        const std::size_t stride = static_cast<std::size_t>(DFLASH_NTGT * D_MODEL);
                        if (out_df_aux_chunk->size() != static_cast<std::size_t>(B) * stride) {
                            out_df_aux_chunk->resize(static_cast<std::size_t>(B) * stride);
                        }
                        for (int b = 0; b < B; ++b) {
                            const float *rh = out_h_chunk.data() + static_cast<std::size_t>(b) * HC_DIM;
                            float *dst = out_df_aux_chunk->data() + static_cast<std::size_t>(b) * stride + static_cast<std::size_t>(ti) * D_MODEL;
                            if (dflash_hook_mode == 2) {
                                std::memcpy(dst, rh, D_MODEL * sizeof(float));
                            } else {
                                for (int d = 0; d < D_MODEL; ++d) {
                                    dst[d] = 0.25f * (rh[d] + rh[D_MODEL + d] + rh[2 * D_MODEL + d] + rh[3 * D_MODEL + d]);
                                }
                            }
                        }
                    }
                }
            }
            if (pipe && pipe_slot == 0) {
                std::lock_guard<std::mutex> lk(pipe->cv_mu);
                pipe->done_layers_a = l + 1;
                pipe->cv.notify_all();
            }
        }

        // Save last trunk residual & compute final logits if requested
        const float *h_last = out_h_chunk.data() + static_cast<std::size_t>(B - 1) * HC_DIM;
        if (!pipe || pipe_slot == 1) {
            std::memcpy(last_trunk_h.data(), h_last, HC_DIM * sizeof(float));
            has_last_trunk_h = true;
        }

        if (compute_last_logit) {
            const double tlm0 = now_ms();
            qwen4_hc_mix(h_last, hc_head_norm.data(), nullptr, 0,
                         hc_head_down_ram.data(), t_hc_hd, hc_head_up_ram.data(), t_hc_hu,
                         nullptr, 0, D_MODEL, HC_MULT, HC_LR, rms_eps, mixed_x.data(), nullptr, num_threads);
            run_lm_head(mixed_x.data(), logits.data());
            st.lm_head_ms = now_ms() - tlm0;
        }
        st.total_ms = now_ms() - t0;
        if (prefill_prof.enabled) {
            prefill_prof.cpu_hc_ms      += st.hc_ms;
            prefill_prof.moe_io_wait_ms += st.io_wait_ms;
            prefill_prof.moe_cpu_ms     += st.moe_cpu_ms;
            prefill_prof.lm_head_ms     += st.lm_head_ms;
            prefill_prof.sample_hw();
        }
        return st;
    }

    // Computes exact token NLL = -log P(target_tok | h_ptr) using the 1-bit sieve + exact target row dot.
    // Reuses `batch_logits[0]` as scratch (0 extra RAM, ~4 ms/tok, called ONLY on Stage-1 declarative facts).
    float compute_token_nll_from_h(const float *h_ptr, int32_t target_tok) {
        if (!h_ptr || target_tok < 0 || target_tok >= vocab_size || !output_ram.data()) return 0.0f;
        alignas(32) float mx[D_MODEL];
        qwen4_hc_mix(h_ptr, hc_head_norm.data(), nullptr, 0,
                     hc_head_down_ram.data(), t_hc_hd, hc_head_up_ram.data(), t_hc_hu,
                     nullptr, 0, D_MODEL, HC_MULT, HC_LR, rms_eps, mx, nullptr, num_threads);
        if (batch_logits[0].size() != static_cast<std::size_t>(vocab_size)) {
            batch_logits[0].resize(static_cast<std::size_t>(vocab_size));
        }
        float *lp = batch_logits[0].data();
        if (use_1bit_lm_head && lm_1bit_sieve.loaded) {
            if (output_type == 8) {
                lm_1bit_sieve.forward_q8_0_1bit_sieve(output_ram.data(), mx, lp, num_threads, sieve_k_cand);
            } else {
                lm_1bit_sieve.forward_q6k_1bit_sieve(output_ram.data(), mx, lp, num_threads, sieve_k_cand);
            }
        } else {
            gemv_ggml_avx2(output_ram.data(), output_type, mx, lp, vocab_size, D_MODEL, num_threads);
        }

        float z_target = lp[target_tok];
        if (z_target <= -1e8f) {
            // Target token fell outside Top-4096 sieve (sentinel is -1e9f) -> exact single-row dot (~2 us)
            alignas(32) float row_f32[D_MODEL];
            const std::size_t out_rb = ggml_row_bytes(output_type, D_MODEL);
            dequant_row_ggml(output_ram.data() + static_cast<std::size_t>(target_tok) * out_rb,
                             output_type, row_f32, D_MODEL);
            double dot = 0.0;
            for (int d = 0; d < D_MODEL; ++d) dot += static_cast<double>(row_f32[d]) * static_cast<double>(mx[d]);
            z_target = static_cast<float>(dot);
            lp[target_tok] = z_target;
        }

        float max_z = z_target;
        for (int i = 0; i < vocab_size; ++i) {
            if (lp[i] > max_z) max_z = lp[i];
        }
        double sum_exp = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            if (lp[i] > -1e8f) {
                sum_exp += std::exp(static_cast<double>(lp[i] - max_z));
            }
        }
        const double lse = static_cast<double>(max_z) + std::log(std::max(sum_exp, 1e-12));
        return static_cast<float>(std::max(0.0, lse - static_cast<double>(z_target)));
    }

    // Fast Hybrid Prefill (Zero-Copy iGPU B<=64 when ready + CPU B=4 tail) + Automatic MTP blk.40 KV Priming!
    Qwen4StepStats prefill_tokens(
        const int32_t *toks, int n_toks, int start_pos, bool compute_last_logit = true,
        void (*progress_cb)(int done, int total, double elapsed_ms) = nullptr,
        PrefillSurpriseSlice *surprise_out = nullptr) {
        Qwen4StepStats tot{};
        const double t0 = now_ms();
        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);

        AlignedBuffer<float> prev_h(HC_DIM, false);
        bool have_prev_h = (start_pos > 0 && has_last_trunk_h);
        if (have_prev_h) std::memcpy(prev_h.data(), last_trunk_h.data(), HC_DIM * sizeof(float));

        // Wave 8C / v0.4.1: For longer prefills (> 64 tok), prime blk.40 MTP only on the last ~64 tokens.
        // Trunk always verifies losslessly, and mtp.kv_valid_start prevents blk.40 from reading uninitialized KV!
        constexpr int MTP_PRIME_WINDOW = 64;
        int mtp_skip_until = start_pos;
        if (mtp.loaded && n_toks > MTP_PRIME_WINDOW) {
            mtp_skip_until = start_pos + (((n_toks - MTP_PRIME_WINDOW) / 4) * 4);
            if (mtp_skip_until > mtp.kv_valid_start) {
                mtp.kv_valid_start = mtp_skip_until;
            }
        }

        auto prime_mtp_chunk = [&](const float *h_base, int ch, int off) {
            if (!mtp.loaded) return;
            // Fast skip if the entire chunk lies before mtp_skip_until (still keep prev_h for boundary!)
            const int chunk_last_pair = start_pos + off + ch - 2;
            if (chunk_last_pair < mtp_skip_until) {
                std::memcpy(prev_h.data(), h_base + static_cast<std::size_t>(ch - 1) * HC_DIM, HC_DIM * sizeof(float));
                have_prev_h = true;
                return;
            }
            alignas(32) float emb_buf[4][D_MODEL];
            const float *mh_in[4];
            const float *memb_in[4];
            int n_mtp = 0;
            int p_batch_start = 0;
            auto flush_mtp = [&]() {
                if (n_mtp > 0 && p_batch_start + mtp_pos_offset >= 0 && p_batch_start + mtp_pos_offset + n_mtp <= max_seq_len) {
                    mtp.forward_batch(mh_in, memb_in, n_mtp, p_batch_start + mtp_pos_offset, nullptr, num_threads);
                }
                n_mtp = 0;
            };
            auto push_pair = [&](int p_pair, const float *h_ptr, int32_t next_tok) {
                if (p_pair < mtp_skip_until) return;
                if (n_mtp == 4) flush_mtp();
                if (n_mtp == 0) p_batch_start = p_pair;
                dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(next_tok) * te_rb, tok_embd_type, emb_buf[n_mtp], D_MODEL);
                mh_in[n_mtp] = h_ptr;
                memb_in[n_mtp] = emb_buf[n_mtp];
                n_mtp++;
            };
            if (have_prev_h) {
                push_pair(start_pos + off - 1, prev_h.data(), toks[off]);
            }
            for (int j = 0; j + 1 < ch; ++j) {
                push_pair(start_pos + off + j, h_base + static_cast<std::size_t>(j) * HC_DIM, toks[off + j + 1]);
            }
            flush_mtp();
            std::memcpy(prev_h.data(), h_base + static_cast<std::size_t>(ch - 1) * HC_DIM, HC_DIM * sizeof(float));
            have_prev_h = true;
        };

        int prefill_max_b = 256; // Wave 8C default (best MoE/iGPU/NVMe; HC tiled at <=64 for L2; override via N100_PREFILL_B=64/128/256)
        if (const char *eb = std::getenv("N100_PREFILL_B")) {
            const int v = std::atoi(eb);
            if (v >= 64 && v <= IgpuA2PrefillEngine::MAX_B) prefill_max_b = v;
        }

        std::vector<float> igpu_h_chunk;
        std::vector<float> igpu_df_aux;
        const int df_prime_start = (dflash2.loaded && start_pos == 0 && n_toks > dflash2.SW) ? (n_toks - dflash2.SW) : 0;
        if (prefill_prof.enabled) {
            prefill_prof.engram_row_bytes = engram_io.row_bytes;
            prefill_prof.sample_hw();
        }
        int off = 0;
        while (off < n_toks) {
            const int rem = n_toks - off;
            // Use Zero-Copy iGPU Vulkan B=128 (or 64..256) for >= 48 tokens (keeps short chat turns on fast CPU B=4!)
            if (mode == Qwen4RunMode::SSD_CACHE && use_exact_q8_hc && igpu_prefill.ready && rem >= igpu_min_prefill_batch()) {
                const int ch = std::min(prefill_max_b, rem);
                const bool is_last = (off + ch >= n_toks);
                const bool want_df = (dflash2.loaded && (off + ch > df_prime_start));
                Qwen4StepStats s;
                const bool pipe_ok = (std::getenv("N100_NO_PIPE") == nullptr) &&
                                     !prefill_prof.enabled && active_ingest_builder == nullptr &&
                                     !want_df && ch >= 64;
                if (pipe_ok) {
                    if (static_cast<int>(token_history.size()) < start_pos + off + ch) {
                        token_history.resize(static_cast<std::size_t>(start_pos + off + ch), 0);
                    }
                    const int ba = ch / 2, bb = ch - ba;
                    Qwen4PrefillPipeline pipe;
                    std::vector<float> hA, hB;
                    Qwen4StepStats sA{}, sB{};
                    std::exception_ptr eA = nullptr, eB = nullptr;
                    auto work = [&](int slot, const int32_t *tk, int nb, int pos, bool last,
                                    std::vector<float> &h, Qwen4StepStats &st, std::exception_ptr &e) {
                        try {
                            st = forward_prefill_igpu_chunk(tk, nb, pos, last, h, nullptr, &pipe, slot);
                        } catch (...) {
                            e = std::current_exception();
                            std::lock_guard<std::mutex> lk(pipe.cv_mu);
                            if (!pipe.error) pipe.error = e;
                            pipe.cv.notify_all();
                        }
                    };
                    std::thread ta(work, 0, toks + off, ba, start_pos + off, false,
                                   std::ref(hA), std::ref(sA), std::ref(eA));
                    std::thread tb(work, 1, toks + off + ba, bb, start_pos + off + ba,
                                   compute_last_logit && is_last,
                                   std::ref(hB), std::ref(sB), std::ref(eB));
                    ta.join();
                    tb.join();
                    if (eA) std::rethrow_exception(eA);
                    if (eB) std::rethrow_exception(eB);
                    igpu_h_chunk.resize(static_cast<std::size_t>(ch) * HC_DIM);
                    if (ba > 0) std::memcpy(igpu_h_chunk.data(), hA.data(),
                                            static_cast<std::size_t>(ba) * HC_DIM * sizeof(float));
                    if (bb > 0) std::memcpy(igpu_h_chunk.data() + static_cast<std::size_t>(ba) * HC_DIM, hB.data(),
                                            static_cast<std::size_t>(bb) * HC_DIM * sizeof(float));
                    s.total_ms = sA.total_ms + sB.total_ms;
                    s.dense_ms = sA.dense_ms + sB.dense_ms;
                    s.dense_prep_ms = sA.dense_prep_ms + sB.dense_prep_ms;
                    s.dense_gemm_ms = sA.dense_gemm_ms + sB.dense_gemm_ms;
                    s.dense_dn_conv_ms = sA.dense_dn_conv_ms + sB.dense_dn_conv_ms;
                    s.dense_dn_rec_ms = sA.dense_dn_rec_ms + sB.dense_dn_rec_ms;
                    s.dense_qsa_ms = sA.dense_qsa_ms + sB.dense_qsa_ms;
                    s.hc_ms = sA.hc_ms + sB.hc_ms;
                    s.ple_ms = sA.ple_ms + sB.ple_ms;
                    s.moe_cpu_ms = sA.moe_cpu_ms + sB.moe_cpu_ms;
                    s.io_wait_ms = sA.io_wait_ms + sB.io_wait_ms;
                    s.lm_head_ms = sA.lm_head_ms + sB.lm_head_ms;
                    s.hot_expert_hits = sA.hot_expert_hits + sB.hot_expert_hits;
                    s.cold_expert_reads = sA.cold_expert_reads + sB.cold_expert_reads;
                    s.active_experts = sA.active_experts + sB.active_experts;
                    s.user_engram_hits = sA.user_engram_hits + sB.user_engram_hits;
                    s.user_engram_tries = sA.user_engram_tries + sB.user_engram_tries;
                    s.user_engram_io_ms = sA.user_engram_io_ms + sB.user_engram_io_ms;
                    s.sum_engram_alpha = sA.sum_engram_alpha + sB.sum_engram_alpha;
                    s.engram_alpha_cnt = sA.engram_alpha_cnt + sB.engram_alpha_cnt;
                    s.engram_pruned_cold = sA.engram_pruned_cold + sB.engram_pruned_cold;
                    s.engram_pruned_hot = sA.engram_pruned_hot + sB.engram_pruned_hot;
                } else {
                    s = forward_prefill_igpu_chunk(toks + off, ch, start_pos + off, compute_last_logit && is_last,
                                                   igpu_h_chunk, want_df ? &igpu_df_aux : nullptr);
                }
                tot.total_ms += s.total_ms; tot.dense_ms += s.dense_ms; tot.hc_ms += s.hc_ms;
                tot.ple_ms += s.ple_ms; tot.moe_cpu_ms += s.moe_cpu_ms; tot.io_wait_ms += s.io_wait_ms;
                tot.lm_head_ms += s.lm_head_ms; tot.hot_expert_hits += s.hot_expert_hits; tot.cold_expert_reads += s.cold_expert_reads;
                const double tmtp0 = prefill_prof.enabled ? now_ms() : 0.0;
                prime_mtp_chunk(igpu_h_chunk.data(), ch, off);
                if (want_df && !igpu_df_aux.empty()) {
                    dflash2.commit_target_hidden(igpu_df_aux.data(), ch, start_pos + off, num_threads);
                }
                if (surprise_out && surprise_out->rel_end > surprise_out->rel_start + 1 &&
                    surprise_out->count < surprise_out->max_eval_tokens) {
                    const int s_lo = std::max(off, surprise_out->rel_start);
                    const int s_hi = std::min(off + ch, surprise_out->rel_end - 1);
                    for (int idx = s_lo; idx < s_hi && surprise_out->count < surprise_out->max_eval_tokens; ++idx) {
                        const float *h_i = igpu_h_chunk.data() + static_cast<std::size_t>(idx - off) * HC_DIM;
                        const double nll = static_cast<double>(compute_token_nll_from_h(h_i, toks[idx + 1]));
                        surprise_out->sum_nll += nll;
                        if (nll > surprise_out->peak_nll) surprise_out->peak_nll = nll;
                        surprise_out->count++;
                    }
                }
                if (prefill_prof.enabled) { prefill_prof.mtp_prime_ms += (now_ms() - tmtp0); prefill_prof.n_igpu_chunks++; }
                off += ch;
            } else {
                const int step_b = (mode == Qwen4RunMode::SSD_CACHE && use_exact_q8_hc) ? 4 : 1;
                const int ch = std::min(step_b, rem);
                const bool is_last = (off + ch >= n_toks);
                auto s = forward_tokens_batch(toks + off, ch, start_pos + off, false, compute_last_logit && is_last, 0);
                tot.total_ms += s.total_ms; tot.dense_ms += s.dense_ms; tot.hc_ms += s.hc_ms;
                tot.ple_ms += s.ple_ms; tot.moe_cpu_ms += s.moe_cpu_ms; tot.io_wait_ms += s.io_wait_ms;
                tot.lm_head_ms += s.lm_head_ms; tot.hot_expert_hits += s.hot_expert_hits; tot.cold_expert_reads += s.cold_expert_reads;
                if (surprise_out && surprise_out->rel_end > surprise_out->rel_start + 1 &&
                    surprise_out->count < surprise_out->max_eval_tokens) {
                    const int s_lo = std::max(off, surprise_out->rel_start);
                    const int s_hi = std::min(off + ch, surprise_out->rel_end - 1);
                    for (int idx = s_lo; idx < s_hi && surprise_out->count < surprise_out->max_eval_tokens; ++idx) {
                        const float *h_i = batch_h_nextn[idx - off].data();
                        const double nll = static_cast<double>(compute_token_nll_from_h(h_i, toks[idx + 1]));
                        surprise_out->sum_nll += nll;
                        if (nll > surprise_out->peak_nll) surprise_out->peak_nll = nll;
                        surprise_out->count++;
                    }
                }
                if (mtp.loaded) {
                    const double tmtp0 = prefill_prof.enabled ? now_ms() : 0.0;
                    std::vector<float> tmp_h(static_cast<std::size_t>(ch) * HC_DIM);
                    for (int j = 0; j < ch; ++j) std::memcpy(tmp_h.data() + static_cast<std::size_t>(j) * HC_DIM, batch_h_nextn[j].data(), HC_DIM * sizeof(float));
                    prime_mtp_chunk(tmp_h.data(), ch, off);
                    if (prefill_prof.enabled) prefill_prof.mtp_prime_ms += (now_ms() - tmtp0);
                }
                if (dflash2.loaded && (off + ch > df_prime_start)) {
                    dflash2_commit_batch_aux(ch, start_pos + off);
                }
                if (prefill_prof.enabled) prefill_prof.n_cpu_chunks++;
                off += ch;
            }
            if (progress_cb) progress_cb(off, n_toks, now_ms() - t0);
        }
        if (prefill_prof.enabled) {
            prefill_prof.n_tokens += n_toks;
            prefill_prof.wall_ms  += (now_ms() - t0);
            prefill_prof.print_report(cold_io ? cold_io->using_io_uring : false,
                                      engram_io.io ? engram_io.io->using_io_uring : false);
            prefill_prof.release_scratch();
        }
        igpu_h_chunk.clear();
        igpu_h_chunk.shrink_to_fit();
        igpu_df_aux.clear();
        igpu_df_aux.shrink_to_fit();
#ifdef __GLIBC__
        malloc_trim(0);
#endif
        return tot;
    }

    // Streaming O(1)-RAM document ingestion into Dynamic User-Engram (.engram_delta)!
    // Slides B=256 windows with `overlap` (default 48) tokens on iGPU Vulkan, resets KV/DeltaNet
    // between windows so VmRSS never grows, and records ONLY non-overlapping tokens [skip..ch).
    void ingest_tokens_to_user_engram(
        const std::vector<int32_t> &doc_tokens,
        UserEngramBuilder &builder,
        int chunk_size = 256,
        int overlap = 48,
        void (*progress_cb)(int done_toks, int total_toks, double elapsed_ms) = nullptr) {
        const int total = static_cast<int>(doc_tokens.size());
        if (total <= 0) return;
        chunk_size = std::clamp(chunk_size, 64, std::min(IgpuA2PrefillEngine::MAX_B, max_seq_len - 1));
        overlap = std::clamp(overlap, 0, chunk_size / 2);
        const int stride = std::max(1, chunk_size - overlap);

        const double t0 = now_ms();
        const bool prev_ue = user_engram_enabled;
        user_engram_enabled = false;
        active_ingest_builder = &builder;
        ingest_stop_after_ple = true;

        std::vector<float> tmp_h;
        int off = 0;
        while (off < total) {
            const int ch = std::min(chunk_size, total - off);
            reset_state();
            ingest_skip_prefix = (off == 0) ? 0 : overlap;

            if (mode == Qwen4RunMode::SSD_CACHE && use_exact_q8_hc && igpu_prefill.ready && ch >= igpu_min_prefill_batch()) {
                forward_prefill_igpu_chunk(doc_tokens.data() + off, ch, 0, false, tmp_h, nullptr);
            } else {
                int sub = 0;
                while (sub < ch) {
                    const int sb = std::min(4, ch - sub);
                    forward_tokens_batch(doc_tokens.data() + off + sub, sb, sub, false, false, 0);
                    sub += sb;
                }
            }

            if (off + ch >= total) {
                if (progress_cb) progress_cb(total, total, now_ms() - t0);
                break;
            }
            off += stride;
            if (progress_cb) progress_cb(std::min(off + overlap, total), total, now_ms() - t0);
        }

        active_ingest_builder = nullptr;
        ingest_skip_prefix = 0;
        ingest_stop_after_ple = false;
        user_engram_enabled = prev_ue;
        reset_state();
    }

    // Unified batched MTP catch-up + draft (arbitrary n_items >= 1; chunks in <=4 batches so multi-step SAM-First bypass catches up cleanly!)
    // Writes draft logits for item `n_items - 1` into `out_logits`.
    int32_t mtp_catchup_and_draft_n(
        const float * const *hs, const int32_t *toks, int n_items,
        int start_pos, float *out_logits, double *mtp_ms_out = nullptr, bool compact_draft = false) {
        assert(n_items >= 1);
        const double t0 = now_ms();
        const std::size_t te_rb = ggml_row_bytes(tok_embd_type, D_MODEL);
        alignas(32) float embs[4][D_MODEL], out_emb[D_MODEL];
        const float *es[4];
        for (int off = 0; off < n_items; off += 4) {
            const int ch = std::min(4, n_items - off);
            const bool is_last = (off + ch == n_items);
            for (int i = 0; i < ch; ++i) {
                dequant_row_ggml(tok_embd_ptr + static_cast<std::size_t>(toks[off + i]) * te_rb, tok_embd_type, embs[i], D_MODEL);
                es[i] = embs[i];
            }
            mtp.forward_batch(hs + off, es, ch, start_pos + off + mtp_pos_offset,
                              is_last ? out_emb : nullptr, num_threads);
        }
        if (compact_draft) {
            const int32_t best = run_lm_head_draft_topk(out_emb, 256);
            if (mtp_ms_out) *mtp_ms_out += (now_ms() - t0);
            return best;
        }
        // Wave 9.2 FR-Spec: Draft head uses compact ~36K-48K 1-bit sieve -> Top-256 exact Q8_0 (~3.5x less DDR4 traffic; trunk verifies losslessly!)
        run_lm_head_draft(out_emb, out_logits, 256);
        if (mtp_ms_out) *mtp_ms_out += (now_ms() - t0);
        return argmax_logits_ptr(out_logits);
    }

    // Draft 1 token with blk.40 MTP head from (h_pos, next_tok) at pos
    int32_t mtp_draft_next(const float *h_pos, int32_t next_tok, int pos, double *mtp_ms_out = nullptr) {
        const float *hs[1] = {h_pos};
        return mtp_catchup_and_draft_n(hs, &next_tok, 1, pos, batch_logits[MAX_VB].data(), mtp_ms_out);
    }

    // Batched B=2 MTP catch-up (pos_prev) + next draft (pos_prev + 1) in ONE weight read!
    int32_t mtp_catchup_and_draft(
        const float *h_prev, int32_t tok_prev,
        const float *h_cur,  int32_t tok_cur,
        int pos_prev, double *mtp_ms_out = nullptr) {
        const float *hs[2] = {h_prev, h_cur};
        const int32_t ts[2] = {tok_prev, tok_cur};
        return mtp_catchup_and_draft_n(hs, ts, 2, pos_prev, batch_logits[MAX_VB].data(), mtp_ms_out);
    }

    // Build Precision-Tiered v2 Qwen4 SSD Cache (A2-8L edges blk.0..3,38..39 + HYBRID_25B core + 64-tok bilingual SmoothQuant!)
    static void build_cache_from_gguf(
        const GgufModelFile &gguf, const std::string &engram_path, const std::string &out_cache_path,
        float smooth_alpha = 0.80f, int build_threads = 4) {
        std::fprintf(stderr, "=== BUILDING QWEN4-35B-A3B TIERED v2 CACHE (A2-8L edges + HYBRID_25B core, SmoothQuant a=%.2f) ===\n", smooth_alpha);
        const double t_start = now_ms();

        // Step 1: 64-token diverse bilingual (PL diacritics + Math + Code + Assistant turn) SmoothQuant + Router calibration
        Qwen4MoeRuntime cal;
        cal.load_native(gguf, engram_path, build_threads, 128);
        const std::string cal_text =
            "<|im_start|>user\nStolica województwa świętokrzyskiego to Kielce. "
            "Ile wynosi liczba pi z dokładnością do 10 miejsc po przecinku? "
            "W autobusie jedzie 12 pasażerów, wysiadają 4 osoby, wsiada 3 pasażerów. "
            "Write C++20 SPSC ring buffer.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Liczba pi wynosi 3,1415926536. "
            "Krok po kroku: 12 - 4 + 3 = 11 osób.";
        auto cal_toks = gguf.encode(cal_text);
        if (cal_toks.size() > 64) cal_toks.resize(64);

        std::vector<Qwen35LayerSmoothScales> act_max(N_LAYERS);
        for (auto &s : act_max) std::memset(&s, 0, sizeof(s));
        std::array<std::array<uint32_t, N_EXPERTS>, N_LAYERS> exp_counts{};

        std::fprintf(stderr, "[1/3] Calibrating SmoothQuant + Router on %zu bilingual tokens (Engram=%s)...\n",
                     cal_toks.size(), cal.engram_enabled ? "ON" : "OFF");
        for (std::size_t i = 0; i < cal_toks.size(); ++i) {
            cal.forward_token(cal_toks[i], static_cast<int>(i), false, &act_max, &exp_counts);
            std::fprintf(stderr, "\r  Calib token %zu/%zu (%.1f s)...", i + 1, cal_toks.size(), (now_ms() - t_start) / 1e3);
            std::fflush(stderr);
        }
        std::fprintf(stderr, " done!\n");

        // Compute SmoothQuant forward scales s_k & inverse inv_s_k (with multi-expert wmax sampling!)
        std::vector<Qwen35LayerSmoothScales> fwd_s(N_LAYERS), inv_s(N_LAYERS);
        auto compute_sq = [&](const float *amax_v, int K, const uint8_t *w0, uint32_t t0, int M0,
                              std::size_t exp_stride, int n_exp_sample, float *s_out, float *inv_out) {
            std::vector<float> wmax(static_cast<std::size_t>(K), 1e-5f);
            const std::size_t rb = ggml_row_bytes(t0, K);
            std::vector<float> row(static_cast<std::size_t>(K));
            const int estep = (n_exp_sample > 1) ? std::max(1, N_EXPERTS / n_exp_sample) : 1;
            const int rstep = std::max(1, M0 / ((n_exp_sample > 1) ? 32 : 256));
            for (int ei = 0; ei < n_exp_sample; ++ei) {
                const uint8_t *wp = w0 + static_cast<std::size_t>(ei * estep) * exp_stride;
                for (int r = 0; r < M0; r += rstep) {
                    dequant_row_ggml(wp + static_cast<std::size_t>(r) * rb, t0, row.data(), K);
                    for (int k = 0; k < K; ++k) wmax[static_cast<std::size_t>(k)] = std::max(wmax[static_cast<std::size_t>(k)], std::fabs(row[static_cast<std::size_t>(k)]));
                }
            }
            for (int k = 0; k < K; ++k) {
                const float ax = std::max(amax_v[k], 1e-4f);
                const float aw = std::max(wmax[static_cast<std::size_t>(k)], 1e-4f);
                const float s = std::clamp(std::pow(ax, smooth_alpha) / std::pow(aw, 1.0f - smooth_alpha), 0.05f, 20.0f);
                s_out[k] = s;
                inv_out[k] = 1.0f / s;
            }
        };

        std::vector<std::array<uint16_t, N_EXPERTS>> hot_order(N_LAYERS);
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto &L = cal.layers[static_cast<std::size_t>(l)];
            if (L.is_full_attn) {
                compute_sq(act_max[l].inv_s_attn, D_MODEL, L.attn_q, L.t_q, 8192,    0, 1, fwd_s[l].inv_s_attn, inv_s[l].inv_s_attn);
                compute_sq(act_max[l].inv_s_out,  4096,    L.attn_o, L.t_o, D_MODEL, 0, 1, fwd_s[l].inv_s_out,  inv_s[l].inv_s_out);
            } else {
                compute_sq(act_max[l].inv_s_attn, D_MODEL, L.attn_qkv_gate, L.t_qkv_gate, 12288,   0, 1, fwd_s[l].inv_s_attn, inv_s[l].inv_s_attn);
                compute_sq(act_max[l].inv_s_out,  4096,    L.ssm_out,       L.t_ssm_out,  D_MODEL, 0, 1, fwd_s[l].inv_s_out,  inv_s[l].inv_s_out);
            }
            compute_sq(act_max[l].inv_s_moe,      D_MODEL,   L.exps_g, L.t_exps_g, MOE_INTER, L.exp_g_stride, 16, fwd_s[l].inv_s_moe,      inv_s[l].inv_s_moe);
            compute_sq(act_max[l].inv_s_shexp_dn, MOE_INTER, L.sh_d,   L.t_sh_d,   D_MODEL,   0,               1, fwd_s[l].inv_s_shexp_dn, inv_s[l].inv_s_shexp_dn);
            compute_sq(act_max[l].inv_s_exp_dn,   MOE_INTER, L.exps_d, L.t_exps_d, D_MODEL,   L.exp_d_stride, 16, fwd_s[l].inv_s_exp_dn,   inv_s[l].inv_s_exp_dn);

            std::array<std::pair<uint32_t, uint16_t>, N_EXPERTS> ord;
            for (int e = 0; e < N_EXPERTS; ++e) ord[e] = {exp_counts[l][e], static_cast<uint16_t>(e)};
            std::stable_sort(ord.begin(), ord.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            for (int r = 0; r < N_EXPERTS; ++r) hot_order[l][r] = ord[r].second;
        }

        // Step 2: Layout v2 header (blk.0..3 & blk.38..39 in 3.06 bpw A2-8L, blk.4..37 in 2.40 bpw HYBRID_25B)
        Qwen4CacheHeader hdr{};
        std::memcpy(hdr.magic, "N100Q4EC", 8);
        hdr.version = 2;
        hdr.cold_fmt = static_cast<uint32_t>(Qwen35ColdFormat::HYBRID_25B);
        hdr.n_layers = N_LAYERS;
        hdr.n_experts = N_EXPERTS;
        hdr.hc_mult = HC_MULT;
        hdr.hc_low_rank = HC_LR;
        hdr.hot_expert_bytes  = Q35_EXPERT_A2_8L_TOTAL;
        hdr.cold_expert_bytes = Q35_EXPERT_H25_TOTAL;

        uint64_t off = 4096ULL;
        hdr.smooth_table_off = off; off += q35_align_4k(N_LAYERS * sizeof(Qwen35LayerSmoothScales));
        hdr.hot_order_off    = off; off += q35_align_4k(N_LAYERS * N_EXPERTS * sizeof(uint16_t));
        hdr.dense_off        = off;
        uint64_t d_off = 0;
        for (int l = 0; l < N_LAYERS; ++l) { hdr.dense_layer_off[l] = d_off; d_off += q4_dense_layer_bytes(l); }
        off += d_off;
        hdr.experts_off = off;
        hdr.layer_expert_stride = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            const bool is_edge_a28 = (l < 4 || l >= N_LAYERS - 2);
            hdr.layer_exp_fmt[l]   = is_edge_a28 ? 1U : 0U;
            hdr.layer_exp_bytes[l] = is_edge_a28 ? Q35_EXPERT_A2_8L_TOTAL : Q35_EXPERT_H25_TOTAL;
            hdr.layer_exp_off[l]   = off;
            off += q35_align_4k(static_cast<std::size_t>(N_EXPERTS) * hdr.layer_exp_bytes[l]);
        }
        hdr.total_file_bytes = off;

        int fd = ::open(out_cache_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create Qwen4 cache file: " + out_cache_path);

        auto write_padded_4k = [&](const void *p, std::size_t len) {
            write_all_fd(fd, p, len);
            const std::size_t pad = q35_align_4k(len) - len;
            if (pad > 0) { std::vector<uint8_t> z(pad, 0); write_all_fd(fd, z.data(), pad); }
        };
        write_padded_4k(&hdr, sizeof(hdr));
        write_padded_4k(inv_s.data(), N_LAYERS * sizeof(Qwen35LayerSmoothScales));
        write_padded_4k(hot_order.data(), N_LAYERS * N_EXPERTS * sizeof(uint16_t));

        auto pack_dense_mat = [&](const uint8_t *raw, uint32_t ttype, int M, int K,
                                  const float *sm, uint64_t seed, uint8_t *dst) {
            alignas(32) float rad[256];
            fill_rademacher_256(rad, seed);
            const std::size_t src_rb = ggml_row_bytes(ttype, K);
            const std::size_t ng = static_cast<std::size_t>(K / 256);
            #pragma omp parallel num_threads(build_threads)
            {
                std::vector<float> rows16(16ULL * static_cast<std::size_t>(K));
                #pragma omp for schedule(static)
                for (int rb = 0; rb < M / 16; ++rb) {
                    for (int r = 0; r < 16; ++r) {
                        float *dr = rows16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
                        dequant_row_ggml(raw + static_cast<std::size_t>(rb * 16 + r) * src_rb, ttype, dr, K);
                        if (sm) { for (int k = 0; k < K; ++k) dr[k] *= sm[k]; }
                    }
                    quantize_pack_a2_8l_row_block_16(rows16.data(), K, true, rad,
                                                     dst + static_cast<std::size_t>(rb) * ng * A28LTile256Matrix::TILE_BYTES);
                }
            }
        };

        // Step 2: Pack 40L Dense + HC A2-8L (~663 MiB)
        std::fprintf(stderr, "[2/3] Packing 40L Dense + 4-Branch HC A2-8L (%.1f MiB)...\n",
                     static_cast<double>(d_off) / (1024.0 * 1024.0));
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto &L = cal.layers[static_cast<std::size_t>(l)];
            std::vector<uint8_t> lbuf(q4_dense_layer_bytes(l), 0);
            uint8_t *dp = lbuf.data();
            if (L.is_full_attn) {
                pack_dense_mat(L.attn_q, L.t_q, 8192, D_MODEL, fwd_s[l].inv_s_attn, q4_layer_seed(l, 0), dp); dp += q35_a2_8l_bytes(8192, D_MODEL);
                pack_dense_mat(L.attn_k, L.t_k, 512,  D_MODEL, fwd_s[l].inv_s_attn, q4_layer_seed(l, 0), dp); dp += q35_a2_8l_bytes(512,  D_MODEL);
                pack_dense_mat(L.attn_v, L.t_v, 512,  D_MODEL, fwd_s[l].inv_s_attn, q4_layer_seed(l, 0), dp); dp += q35_a2_8l_bytes(512,  D_MODEL);
                pack_dense_mat(L.attn_o, L.t_o, D_MODEL, 4096, fwd_s[l].inv_s_out,  q4_layer_seed(l, 1), dp); dp += q35_a2_8l_bytes(D_MODEL, 4096);
            } else {
                const std::size_t qkv_rb = ggml_row_bytes(L.t_qkv_gate, D_MODEL);
                pack_dense_mat(L.attn_qkv_gate,                       L.t_qkv_gate, 8192, D_MODEL, fwd_s[l].inv_s_attn, q4_layer_seed(l, 0), dp); dp += q35_a2_8l_bytes(8192, D_MODEL);
                pack_dense_mat(L.attn_qkv_gate + 8192ULL * qkv_rb,    L.t_qkv_gate, 4096, D_MODEL, fwd_s[l].inv_s_attn, q4_layer_seed(l, 0), dp); dp += q35_a2_8l_bytes(4096, D_MODEL);
                pack_dense_mat(L.ssm_out, L.t_ssm_out, D_MODEL, 4096, fwd_s[l].inv_s_out, q4_layer_seed(l, 1), dp); dp += q35_a2_8l_bytes(D_MODEL, 4096);
            }
            pack_dense_mat(L.sh_g, L.t_sh_g, MOE_INTER, D_MODEL, fwd_s[l].inv_s_moe,      q4_layer_seed(l, 2), dp); dp += q35_a2_8l_bytes(MOE_INTER, D_MODEL);
            pack_dense_mat(L.sh_u, L.t_sh_u, MOE_INTER, D_MODEL, fwd_s[l].inv_s_moe,      q4_layer_seed(l, 2), dp); dp += q35_a2_8l_bytes(MOE_INTER, D_MODEL);
            pack_dense_mat(L.sh_d, L.t_sh_d, D_MODEL, MOE_INTER, fwd_s[l].inv_s_shexp_dn, q4_layer_seed(l, 3), dp); dp += q35_a2_8l_bytes(D_MODEL, MOE_INTER);
            // Hyper-Connections low-rank down (rows 0..255 of down_inject) & up in A2-8L
            pack_dense_mat(L.hc_attn_down_inj, L.t_hc_adi, HC_LR,  HC_DIM, nullptr, q4_layer_seed(l, 5), dp); dp += q35_a2_8l_bytes(HC_LR,  HC_DIM);
            pack_dense_mat(L.hc_attn_up,       L.t_hc_au,  HC_DIM, HC_LR,  nullptr, q4_layer_seed(l, 6), dp); dp += q35_a2_8l_bytes(HC_DIM, HC_LR);
            pack_dense_mat(L.hc_ffn_down_inj,  L.t_hc_fdi, HC_LR,  HC_DIM, nullptr, q4_layer_seed(l, 7), dp); dp += q35_a2_8l_bytes(HC_LR,  HC_DIM);
            pack_dense_mat(L.hc_ffn_up,        L.t_hc_fu,  HC_DIM, HC_LR,  nullptr, q4_layer_seed(l, 8), dp);
            write_all_fd(fd, lbuf.data(), lbuf.size());
        }

        // Step 3: Pack 40L x 256 Tiered Routed Experts (6 edge layers A2-8L + 34 core layers HYBRID_25B = 9.40 GiB)
        std::fprintf(stderr, "[3/3] Packing 40L x 256 Tiered Experts (6L A2-8L edges + 34L HYBRID_25B core = 9.40 GiB)...\n");
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto &L = cal.layers[static_cast<std::size_t>(l)];
            const bool is_a28 = (hdr.layer_exp_fmt[l] == 1U);
            const std::size_t eb = static_cast<std::size_t>(hdr.layer_exp_bytes[l]);
            std::vector<uint8_t> layer_exps(q35_align_4k(static_cast<std::size_t>(N_EXPERTS) * eb), 0);
            #pragma omp parallel for schedule(static) num_threads(build_threads)
            for (int r = 0; r < N_EXPERTS; ++r) {
                const int eid = hot_order[l][r];
                if (is_a28) {
                    pack_q35_expert_a2_8l_into(
                        L.exps_g + static_cast<std::size_t>(eid) * L.exp_g_stride, L.t_exps_g,
                        L.exps_u + static_cast<std::size_t>(eid) * L.exp_u_stride, L.t_exps_u,
                        L.exps_d + static_cast<std::size_t>(eid) * L.exp_d_stride, L.t_exps_d,
                        fwd_s[l].inv_s_moe, fwd_s[l].inv_s_exp_dn,
                        q4_layer_seed(l, 2), q4_layer_seed(l, 4),
                        layer_exps.data() + static_cast<std::size_t>(r) * eb);
                } else {
                    pack_q35_expert_hybrid25_into(
                        L.exps_g + static_cast<std::size_t>(eid) * L.exp_g_stride, L.t_exps_g,
                        L.exps_u + static_cast<std::size_t>(eid) * L.exp_u_stride, L.t_exps_u,
                        L.exps_d + static_cast<std::size_t>(eid) * L.exp_d_stride, L.t_exps_d,
                        fwd_s[l].inv_s_moe, fwd_s[l].inv_s_exp_dn,
                        q4_layer_seed(l, 2), q4_layer_seed(l, 4),
                        layer_exps.data() + static_cast<std::size_t>(r) * eb);
                }
            }
            write_all_fd(fd, layer_exps.data(), layer_exps.size());
            std::fprintf(stderr, "\r  Packed layer %d/40 (%s, %.1f s)...", l + 1, is_a28 ? "A2-8L" : "H25B", (now_ms() - t_start) / 1e3);
            std::fflush(stderr);
        }
        ::close(fd);
        std::fprintf(stderr, " done! Total cache: %.2f GiB in %.1f s\n",
                     static_cast<double>(hdr.total_file_bytes) / (1024.0 * 1024.0 * 1024.0), (now_ms() - t_start) / 1e3);
    }
};

} // namespace n100
