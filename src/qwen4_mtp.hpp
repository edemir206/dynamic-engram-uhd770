#pragma once
// Built-in Qwen4-35B-A3B Multi-Token Prediction (MTP blk.40 / nextn) Draft Head for Intel N100!
//   - Follows exact upstream qwen4exp::graph_mtp specification:
//       h_norm = RMSNorm(h[8192], nextn.hnorm[8192])  [single RMS over all 8192!]
//       e_norm = RMSNorm(emb(next_tok)[2048], nextn.enorm[2048])
//       res_hc[c] = eh_proj * concat(e_norm, h_norm[c])  for c = 0..3
//       QSA Attention + MoE (8 routed + 1 shared) with 4-Branch Hyper-Connections
//       out_emb = nextn.hc_head_mix(res_hc) -> shared lm_head 1-bit FWHT sieve!
//   - All dense/HC/shared weights converted to exact Q8_0 at load (~55 MiB) for fast AVX-VNNI.
//   - Routed MoE experts (256 x 2.16 MiB Q5_K in GGUF) lazy-loaded via pread -> Q8_0 on first miss
//     into a bounded LRU RAM pool (default max 128 hot experts = 408 MiB, 0 startup penalty!).

#include "qwen4_kernels.hpp"
#include "qwen25_gguf_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>

namespace n100 {

struct Qwen4MtpQ4Header {
    char     magic[8] = {'N','1','0','0','M','T','P','4'};
    uint32_t version = 1U;
    uint32_t n_experts = 0;
    uint64_t q4_exp_bytes = 0;
    uint32_t t_g = 0, t_u = 0, t_d = 0;
    uint64_t g_stride = 0, u_stride = 0, d_stride = 0;
    uint64_t reserved[4]{};
};
static constexpr uint64_t MTP_Q4_HEADER_BYTES = 4096ULL;

struct Qwen4MtpHead {
    static constexpr int D_MODEL      = 2048;
    static constexpr int HC_MULT      = 4;
    static constexpr int HC_DIM       = D_MODEL * HC_MULT; // 8192
    static constexpr int HC_LR        = 256;
    static constexpr int N_EXPERTS    = 256;
    static constexpr int TOP_K        = 8;
    static constexpr int MOE_INTER    = 512;
    static constexpr int GQA_Q_HEADS  = 16;
    static constexpr int GQA_KV_HEADS = 2;
    static constexpr int GQA_HDIM     = 256;
    static constexpr int ROPE_DIM     = 64;
    static constexpr int QSA_KPOOL    = 4;
    static constexpr int QSA_TOP_K    = 2048;
    static constexpr int QSA_IDX_H    = 4;
    static constexpr int QSA_IDX_DIM  = 128;
    static constexpr int MAX_THREADS  = 8;

    bool loaded = false;
    int gguf_fd = -1;
    uint64_t gguf_data_base = 0;
    int max_seq_len = 2048;
    int kv_valid_start = 0; // Wave 8C: skip priming early prefix tokens while keeping blk.40 attention valid!
    float rms_eps = 1e-6f;
    const float *rope_cos = nullptr;
    const float *rope_sin = nullptr;

    // Pinned Q8_0 dense + HC + shared + router weights (~55 MiB total)
    std::vector<float>   hnorm, enorm;
    std::vector<uint8_t> eh_proj_q8; // [2048 x 4096] Q8_0

    std::vector<float>   hc_attn_norm, hc_ffn_norm, hc_head_norm;
    std::vector<uint8_t> hc_attn_di_q8, hc_attn_up_q8;
    std::vector<uint8_t> hc_ffn_di_q8,  hc_ffn_up_q8;
    std::vector<uint8_t> hc_head_dn_q8, hc_head_up_q8;

    std::vector<uint8_t> attn_q_q8, attn_k_q8, attn_v_q8, attn_o_q8;
    std::vector<float>   attn_q_norm, attn_k_norm;
    std::vector<float>   idx_q_norm, idx_k_norm;
    std::vector<uint8_t> idx_q_q8, idx_k_q8;

    std::vector<uint8_t> router_q8;
    std::vector<float>   shexp_gate_w;
    std::vector<uint8_t> sh_g_q8, sh_u_q8, sh_d_q8;

    // Wave 6B: Q4_0 AVX-VNNI for blk.40 lazy routed experts (1.69 MiB/expert vs 2.06 MiB Q5_K -> -95 MiB RAM & VNNI vpdpbusd!)
    uint64_t exp_g_off = 0, exp_u_off = 0, exp_d_off = 0;
    uint32_t t_exp_g = 13, t_exp_u = 13, t_exp_d = 13;
    std::size_t exp_g_stride = 0, exp_u_stride = 0, exp_d_stride = 0;
    static constexpr std::size_t Q4_G_BYTES = static_cast<std::size_t>(MOE_INTER) * (D_MODEL / 32) * Q4_0_BLOCK_BYTES;
    static constexpr std::size_t Q4_U_BYTES = Q4_G_BYTES;
    static constexpr std::size_t Q4_D_BYTES = static_cast<std::size_t>(D_MODEL) * (MOE_INTER / 32) * Q4_0_BLOCK_BYTES;
    static constexpr std::size_t Q4_EXP_BYTES = Q4_G_BYTES + Q4_U_BYTES + Q4_D_BYTES;

    int sidecar_fd = -1;
    const uint8_t *sidecar_map = nullptr;
    std::size_t sidecar_map_bytes = 0;
    std::string sidecar_path;
    ~Qwen4MtpHead() {
        if (sidecar_map && sidecar_map != MAP_FAILED) ::munmap(const_cast<uint8_t *>(sidecar_map), sidecar_map_bytes);
        sidecar_map = nullptr; sidecar_map_bytes = 0;
        if (sidecar_fd >= 0) { ::close(sidecar_fd); sidecar_fd = -1; }
    }
    int max_cached_exps = 256; // <= 528 MiB max in native Q5_K (zero LRU evictions!)
    std::array<int16_t, N_EXPERTS> exp_to_slot{};
    std::vector<int16_t> slot_to_exp;
    std::vector<uint32_t> slot_lru;
    std::vector<AlignedBuffer<uint8_t>> exp_pool;
    uint32_t lru_clock = 0;
    int lazy_loads = 0;
    std::vector<uint8_t> raw_exp_tmp;

    // blk.40 own INT8 QSA KV cache + 8-slot rolling indexer + FP16 pool!
    AlignedBuffer<int8_t>   k_cache, v_cache; // [max_seq * 512] INT8
    AlignedBuffer<uint16_t> k_scale, v_scale; // [max_seq * 2] FP16 per-head scales
    AlignedBuffer<float>    idx_k_raw;        // [8 * 128] rolling ring buffer (4 KiB!)
    AlignedBuffer<uint16_t> idx_k_pool;       // [max_seq/4 * 128] FP16

    // Output trunk-compatible residual for chained multi-step MTP (K >= 2)
    AlignedBuffer<float> last_h_out; // [HC_DIM]

    static void pread_exact(int fd, void *dst, std::size_t len, uint64_t off) {
        auto *p = static_cast<uint8_t *>(dst);
        std::size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
            if (n <= 0) throw std::runtime_error("pread() failed in Qwen4MtpHead");
            done += static_cast<std::size_t>(n);
        }
    }

    static void pwrite_exact_fd(int fd, const void *src, std::size_t len, uint64_t off) {
        const auto *p = static_cast<const uint8_t *>(src);
        std::size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
            if (n <= 0) throw std::runtime_error("pwrite() failed in Qwen4MtpHead");
            done += static_cast<std::size_t>(n);
        }
    }

    void setup_q4_sidecar(const std::string &path, int threads) {
        if (sidecar_fd >= 0) { ::close(sidecar_fd); sidecar_fd = -1; }
        sidecar_path = path;
        if (path.empty()) return;
        auto try_open = [&]() -> bool {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            Qwen4MtpQ4Header h{};
            try { pread_exact(fd, &h, sizeof(h), 0); } catch (...) { ::close(fd); return false; }
            if (std::memcmp(h.magic, "N100MTP4", 8) != 0 || h.version != 1U ||
                h.n_experts != static_cast<uint32_t>(N_EXPERTS) || h.q4_exp_bytes != Q4_EXP_BYTES ||
                h.t_g != t_exp_g || h.t_u != t_exp_u || h.t_d != t_exp_d ||
                h.g_stride != exp_g_stride || h.u_stride != exp_u_stride || h.d_stride != exp_d_stride) {
                ::close(fd); return false;
            }
            // Background sequential prefetch of the compact Q4 sidecar (432 MiB, reclaimable page
            // cache) overlaps with prefill/startup so lazy expert misses become fast page-cache preads.
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
            const int pfd = ::dup(fd);
            if (pfd >= 0) {
                std::thread([pfd]() {
                    const off_t end = ::lseek(pfd, 0, SEEK_END);
                    if (end > 0) {
                        std::vector<char> buf(1U << 20);
                        off_t off = 0;
                        while (off < end) {
                            const ssize_t n = ::pread(pfd, buf.data(), buf.size(), off);
                            if (n <= 0) break;
                            off += n;
                        }
                    }
                    ::close(pfd);
                }).detach();
            }
            sidecar_fd = fd; return true;
        };
        if (try_open()) return;
        const std::string tmp = path + ".tmp";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        try {
            Qwen4MtpQ4Header h{};
            h.n_experts = static_cast<uint32_t>(N_EXPERTS);
            h.q4_exp_bytes = Q4_EXP_BYTES;
            h.t_g = t_exp_g; h.t_u = t_exp_u; h.t_d = t_exp_d;
            h.g_stride = exp_g_stride; h.u_stride = exp_u_stride; h.d_stride = exp_d_stride;
            std::vector<uint8_t> hdr_buf(MTP_Q4_HEADER_BYTES, 0);
            std::memcpy(hdr_buf.data(), &h, sizeof(h));
            pwrite_exact_fd(fd, hdr_buf.data(), hdr_buf.size(), 0);
            const int nt = std::clamp(threads, 1, 8);
            const std::size_t max_raw = std::max({exp_g_stride, exp_u_stride, exp_d_stride});
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint8_t> raw(max_raw);
                std::vector<uint8_t> qbuf(Q4_EXP_BYTES);
                #pragma omp for schedule(dynamic, 1)
                for (int eid = 0; eid < N_EXPERTS; ++eid) {
                    pread_exact(gguf_fd, raw.data(), exp_g_stride, exp_g_off + static_cast<uint64_t>(eid) * exp_g_stride);
                    convert_ggml_mat_to_q4_0(raw.data(), t_exp_g, MOE_INTER, D_MODEL, qbuf.data(), 1);
                    pread_exact(gguf_fd, raw.data(), exp_u_stride, exp_u_off + static_cast<uint64_t>(eid) * exp_u_stride);
                    convert_ggml_mat_to_q4_0(raw.data(), t_exp_u, MOE_INTER, D_MODEL, qbuf.data() + Q4_G_BYTES, 1);
                    pread_exact(gguf_fd, raw.data(), exp_d_stride, exp_d_off + static_cast<uint64_t>(eid) * exp_d_stride);
                    convert_ggml_mat_to_q4_0(raw.data(), t_exp_d, D_MODEL, MOE_INTER, qbuf.data() + Q4_G_BYTES + Q4_U_BYTES, 1);
                    pwrite_exact_fd(fd, qbuf.data(), Q4_EXP_BYTES,
                                    MTP_Q4_HEADER_BYTES + static_cast<uint64_t>(eid) * Q4_EXP_BYTES);
                }
            }
            (void)::fsync(fd);
            ::close(fd);
            fd = -1;
            if (::rename(tmp.c_str(), path.c_str()) != 0) {
                ::unlink(tmp.c_str());
                return;
            }
            (void)try_open();
        } catch (...) {
            if (fd >= 0) ::close(fd);
            ::unlink(tmp.c_str());
            sidecar_fd = -1;
        }
    }

    void load_f32_tensor(const GgufModelFile &gguf, const std::string &name, std::vector<float> &dst, std::size_t n) {
        const auto &td = gguf.get_tensor(name);
        dst.resize(n);
        pread_exact(gguf.fd, dst.data(), n * sizeof(float), gguf.data_base + td.offset);
    }

    void load_as_q8_0(const GgufModelFile &gguf, const std::string &name, int M, int K, std::vector<uint8_t> &dst, int threads) {
        const auto &td = gguf.get_tensor(name);
        const std::size_t src_bytes = static_cast<std::size_t>(M) * ggml_row_bytes(td.type, K);
        std::vector<uint8_t> raw(src_bytes);
        pread_exact(gguf.fd, raw.data(), src_bytes, gguf.data_base + td.offset);
        dst.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * Q8_0_BLOCK_BYTES);
        convert_ggml_mat_to_q8_0(raw.data(), td.type, M, K, dst.data(), threads);
    }

    void load_as_q4_0(const GgufModelFile &gguf, const std::string &name, int M, int K, std::vector<uint8_t> &dst, int threads) {
        const auto &td = gguf.get_tensor(name);
        const std::size_t src_bytes = static_cast<std::size_t>(M) * ggml_row_bytes(td.type, K);
        std::vector<uint8_t> raw(src_bytes);
        pread_exact(gguf.fd, raw.data(), src_bytes, gguf.data_base + td.offset);
        dst.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * Q4_0_BLOCK_BYTES);
        convert_ggml_mat_to_q4_0(raw.data(), td.type, M, K, dst.data(), threads);
    }

    bool load_from_gguf(const GgufModelFile &gguf, int max_seq, float eps,
                        const float *rcos, const float *rsin, int threads, int cap_exps = 128,
                        const std::string &q4_cache_path = std::string()) {
        if (!gguf.tensors.count("blk.40.nextn.eh_proj.weight")) {
            loaded = false;
            return false;
        }
        gguf_fd = gguf.fd;
        gguf_data_base = gguf.data_base;
        max_seq_len = max_seq;
        rms_eps = eps;
        rope_cos = rcos;
        rope_sin = rsin;
        max_cached_exps = std::clamp(cap_exps, 16, N_EXPERTS);

        const std::string p = "blk.40.";
        load_f32_tensor(gguf, p + "nextn.hnorm.weight", hnorm, HC_DIM);
        load_f32_tensor(gguf, p + "nextn.enorm.weight", enorm, D_MODEL);
        load_as_q4_0(gguf, p + "nextn.eh_proj.weight", D_MODEL, D_MODEL * 2, eh_proj_q8, threads);

        load_f32_tensor(gguf, p + "hc_attn_norm.weight",       hc_attn_norm, HC_DIM);
        load_f32_tensor(gguf, p + "hc_ffn_norm.weight",        hc_ffn_norm,  HC_DIM);
        load_f32_tensor(gguf, p + "nextn.hc_head_norm.weight", hc_head_norm, HC_DIM);

        load_as_q4_0(gguf, p + "hc_attn_down_inject.weight", HC_LR + HC_MULT, HC_DIM, hc_attn_di_q8, threads);
        load_as_q4_0(gguf, p + "hc_attn_up.weight",          HC_DIM, HC_LR,           hc_attn_up_q8, threads);
        load_as_q4_0(gguf, p + "hc_ffn_down_inject.weight",  HC_LR + HC_MULT, HC_DIM, hc_ffn_di_q8,  threads);
        load_as_q4_0(gguf, p + "hc_ffn_up.weight",           HC_DIM, HC_LR,           hc_ffn_up_q8,  threads);
        load_as_q4_0(gguf, p + "nextn.hc_head_down.weight",  HC_LR, HC_DIM,           hc_head_dn_q8, threads);
        load_as_q4_0(gguf, p + "nextn.hc_head_up.weight",    HC_DIM, HC_LR,           hc_head_up_q8, threads);

        load_as_q4_0(gguf, p + "attn_q.weight",      8192,    D_MODEL, attn_q_q8, threads);
        load_as_q4_0(gguf, p + "attn_k.weight",      512,     D_MODEL, attn_k_q8, threads);
        load_as_q4_0(gguf, p + "attn_v.weight",      512,     D_MODEL, attn_v_q8, threads);
        load_as_q4_0(gguf, p + "attn_output.weight", D_MODEL, 4096,    attn_o_q8, threads);
        load_f32_tensor(gguf, p + "attn_q_norm.weight", attn_q_norm, GQA_HDIM);
        load_f32_tensor(gguf, p + "attn_k_norm.weight", attn_k_norm, GQA_HDIM);

        load_f32_tensor(gguf, p + "indexer.q_norm.weight", idx_q_norm, QSA_IDX_DIM);
        load_f32_tensor(gguf, p + "indexer.k_norm.weight", idx_k_norm, QSA_IDX_DIM);
        load_as_q8_0(gguf, p + "indexer.q_proj.weight", QSA_IDX_H * QSA_IDX_DIM, D_MODEL, idx_q_q8, threads);
        load_as_q8_0(gguf, p + "indexer.k_proj.weight", QSA_IDX_DIM,             D_MODEL, idx_k_q8, threads);

        load_as_q8_0(gguf, p + "ffn_gate_inp.weight", N_EXPERTS, D_MODEL, router_q8, threads);
        load_f32_tensor(gguf, p + "ffn_gate_inp_shexp.weight", shexp_gate_w, D_MODEL);
        load_as_q4_0(gguf, p + "ffn_gate_shexp.weight", MOE_INTER, D_MODEL,   sh_g_q8, threads);
        load_as_q4_0(gguf, p + "ffn_up_shexp.weight",   MOE_INTER, D_MODEL,   sh_u_q8, threads);
        load_as_q4_0(gguf, p + "ffn_down_shexp.weight", D_MODEL,   MOE_INTER, sh_d_q8, threads);

        const auto &td_eg = gguf.get_tensor(p + "ffn_gate_exps.weight");
        const auto &td_eu = gguf.get_tensor(p + "ffn_up_exps.weight");
        const auto &td_ed = gguf.get_tensor(p + "ffn_down_exps.weight");
        exp_g_off = gguf.data_base + td_eg.offset; t_exp_g = td_eg.type; exp_g_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(t_exp_g, D_MODEL);
        exp_u_off = gguf.data_base + td_eu.offset; t_exp_u = td_eu.type; exp_u_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(t_exp_u, D_MODEL);
        exp_d_off = gguf.data_base + td_ed.offset; t_exp_d = td_ed.type; exp_d_stride = static_cast<std::size_t>(D_MODEL)   * ggml_row_bytes(t_exp_d, MOE_INTER);
        raw_exp_tmp.resize(std::max({exp_g_stride, exp_u_stride, exp_d_stride}));
        if (!q4_cache_path.empty()) setup_q4_sidecar(q4_cache_path, threads);
        sidecar_map = nullptr; sidecar_map_bytes = 0;
        if (sidecar_fd >= 0 && max_cached_exps >= 128) {
            struct stat st{};
            if (::fstat(sidecar_fd, &st) == 0 && st.st_size >= static_cast<off_t>(MTP_Q4_HEADER_BYTES)) {
                const std::size_t need = MTP_Q4_HEADER_BYTES + static_cast<std::size_t>(N_EXPERTS) * Q4_EXP_BYTES;
                if (static_cast<std::size_t>(st.st_size) >= need) {
                    void *mp = ::mmap(nullptr, need, PROT_READ, MAP_SHARED, sidecar_fd, 0);
                    if (mp != MAP_FAILED) {
                        sidecar_map = static_cast<const uint8_t *>(mp);
                        sidecar_map_bytes = need;
                    }
                }
            }
        }

        exp_to_slot.fill(-1);
        slot_to_exp.assign(static_cast<std::size_t>(max_cached_exps), -1);
        slot_lru.assign(static_cast<std::size_t>(max_cached_exps), 0);
        exp_pool.clear();
        if (!sidecar_map) {
            exp_pool.resize(static_cast<std::size_t>(max_cached_exps));
            if (sidecar_fd >= 0) {
                // Preallocate and fault the Q4 expert pool pages at startup so lazy decode misses
                // never pay allocation/page-fault latency inside the token loop.
                for (int s = 0; s < max_cached_exps; ++s) {
                    exp_pool[static_cast<std::size_t>(s)] = AlignedBuffer<uint8_t>(Q4_EXP_BYTES, false);
                    std::memset(exp_pool[static_cast<std::size_t>(s)].data(), 0, Q4_EXP_BYTES);
                }
            }
        }
        lru_clock = 0;
        lazy_loads = 0;

        k_cache = AlignedBuffer<int8_t>(static_cast<std::size_t>(max_seq_len) * 512ULL, false);
        v_cache = AlignedBuffer<int8_t>(static_cast<std::size_t>(max_seq_len) * 512ULL, false);
        k_scale = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
        v_scale = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
        // Always allocate: session-state (.n100state) save/load serializes these buffers whenever MTP is loaded.
        idx_k_raw  = AlignedBuffer<float>(8ULL * QSA_IDX_DIM, false);
        idx_k_pool = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len / QSA_KPOOL + 2) * QSA_IDX_DIM, false);
        last_h_out = AlignedBuffer<float>(HC_DIM, false);
        loaded = true;
        return true;
    }

    // Load up to 32 unique experts for one forward_batch call. Existing cached slots are reused;
    // missing experts are pread+converted in parallel so NVMe I/O of one expert overlaps CPU
    // Q4_K->Q4_0 conversion of the others (instead of 3 blocking preads + 3 tiny OpenMP teams each).
    void get_experts_batch(const int *eids, const uint8_t **out_ptrs, int n, int threads) {
        if (n <= 0) return;
        if (sidecar_map) {
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                out_ptrs[i] = sidecar_map + MTP_Q4_HEADER_BYTES +
                              static_cast<std::size_t>(eid) * Q4_EXP_BYTES;
            }
            return;
        }
        bool needed[N_EXPERTS]{};
        int missing_eids[32];
        int missing_out[32];
        int missing_slots[32];
        int n_missing = 0;
        for (int i = 0; i < n; ++i) {
            const int eid = eids[i];
            needed[static_cast<std::size_t>(eid)] = true;
            int slot = exp_to_slot[static_cast<std::size_t>(eid)];
            if (slot >= 0) {
                slot_lru[static_cast<std::size_t>(slot)] = ++lru_clock;
                continue;
            }
            missing_eids[n_missing] = eid;
            missing_out[n_missing] = i;
            missing_slots[n_missing] = -1;
            ++n_missing;
        }
        if (n_missing > 0) {
            // Pick free slots first, then LRU slots not needed by this call.
            int cand[256];
            uint32_t cand_lru[256];
            int n_cand = 0;
            for (int s = 0; s < max_cached_exps; ++s) {
                const int se = slot_to_exp[static_cast<std::size_t>(s)];
                if (se >= 0 && needed[static_cast<std::size_t>(se)]) continue;
                cand[n_cand] = s;
                cand_lru[n_cand] = (se < 0) ? 0U : slot_lru[static_cast<std::size_t>(s)];
                ++n_cand;
            }
            // m <= 32 and cap >= 128, so n_cand >= n_missing in practice; guard anyway.
            if (n_cand < n_missing) {
                throw std::runtime_error("Qwen4MtpHead expert pool too small for batch");
            }
            // Select n_missing victims with smallest LRU (free slots have lru 0).
            for (int k = 0; k < n_missing; ++k) {
                int best = k;
                for (int j = k + 1; j < n_cand; ++j) {
                    if (cand_lru[j] < cand_lru[best]) best = j;
                }
                std::swap(cand[k], cand[best]);
                std::swap(cand_lru[k], cand_lru[best]);
                const int slot = cand[k];
                const int old_e = slot_to_exp[static_cast<std::size_t>(slot)];
                if (old_e >= 0) exp_to_slot[static_cast<std::size_t>(old_e)] = -1;
                const int eid = missing_eids[k];
                exp_to_slot[static_cast<std::size_t>(eid)] = static_cast<int16_t>(slot);
                slot_to_exp[static_cast<std::size_t>(slot)] = static_cast<int16_t>(eid);
                slot_lru[static_cast<std::size_t>(slot)] = ++lru_clock;
                missing_slots[k] = slot;
            }

            const int nt = std::max(1, threads);
            if (sidecar_fd >= 0) {
                for (int mi = 0; mi < n_missing; ++mi) {
                    auto &buf = exp_pool[static_cast<std::size_t>(missing_slots[mi])];
                    if (buf.size() != Q4_EXP_BYTES) buf = AlignedBuffer<uint8_t>(Q4_EXP_BYTES, false);
                }
                // Split large sidecar preads across threads so even a single 1.77 MiB miss uses all cores.
                const int n_parts = (n_missing >= nt) ? 1 : std::min(4, std::max(2, (nt + n_missing - 1) / n_missing));
                const std::size_t part_bytes = (Q4_EXP_BYTES + static_cast<std::size_t>(n_parts) - 1) / static_cast<std::size_t>(n_parts);
                #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
                for (int task = 0; task < n_missing * n_parts; ++task) {
                    const int mi = task / n_parts;
                    const int pi = task % n_parts;
                    const int eid = missing_eids[mi];
                    const int slot = missing_slots[mi];
                    auto &buf = exp_pool[static_cast<std::size_t>(slot)];
                    const std::size_t off = static_cast<std::size_t>(pi) * part_bytes;
                    if (off >= Q4_EXP_BYTES) continue;
                    const std::size_t len = std::min(part_bytes, static_cast<std::size_t>(Q4_EXP_BYTES) - off);
                    pread_exact(sidecar_fd, buf.data() + off, len,
                                MTP_Q4_HEADER_BYTES + static_cast<uint64_t>(eid) * Q4_EXP_BYTES + off);
                }
            } else {
                const std::size_t max_raw = std::max({exp_g_stride, exp_u_stride, exp_d_stride});
                #pragma omp parallel num_threads(nt) if (nt > 1 && n_missing >= 2)
                {
                    std::vector<uint8_t> raw(max_raw);
                    #pragma omp for schedule(dynamic, 1)
                    for (int mi = 0; mi < n_missing; ++mi) {
                        const int eid = missing_eids[mi];
                        const int slot = missing_slots[mi];
                        auto &buf = exp_pool[static_cast<std::size_t>(slot)];
                        if (buf.size() != Q4_EXP_BYTES) buf = AlignedBuffer<uint8_t>(Q4_EXP_BYTES, false);
                        pread_exact(gguf_fd, raw.data(), exp_g_stride, exp_g_off + static_cast<uint64_t>(eid) * exp_g_stride);
                        convert_ggml_mat_to_q4_0(raw.data(), t_exp_g, MOE_INTER, D_MODEL, buf.data(), 1);
                        pread_exact(gguf_fd, raw.data(), exp_u_stride, exp_u_off + static_cast<uint64_t>(eid) * exp_u_stride);
                        convert_ggml_mat_to_q4_0(raw.data(), t_exp_u, MOE_INTER, D_MODEL, buf.data() + Q4_G_BYTES, 1);
                        pread_exact(gguf_fd, raw.data(), exp_d_stride, exp_d_off + static_cast<uint64_t>(eid) * exp_d_stride);
                        convert_ggml_mat_to_q4_0(raw.data(), t_exp_d, D_MODEL, MOE_INTER, buf.data() + Q4_G_BYTES + Q4_U_BYTES, 1);
                    }
                }
            }
            for (int mi = 0; mi < n_missing; ++mi) {
                const int slot = missing_slots[mi];
                out_ptrs[missing_out[mi]] = exp_pool[static_cast<std::size_t>(slot)].data();
            }
            lazy_loads += n_missing;
        }
        for (int i = 0; i < n; ++i) {
            const int eid = eids[i];
            const int slot = exp_to_slot[static_cast<std::size_t>(eid)];
            if (slot >= 0 && out_ptrs[i] == nullptr) out_ptrs[i] = exp_pool[static_cast<std::size_t>(slot)].data();
        }
    }

    void apply_rope(float *x, int n_heads, int hdim, int pos) const noexcept {
        constexpr int HALF = ROPE_DIM / 2;
        const float *cs = rope_cos + static_cast<std::size_t>(pos) * HALF;
        const float *sn = rope_sin + static_cast<std::size_t>(pos) * HALF;
        for (int h = 0; h < n_heads; ++h) {
            float *xh = x + static_cast<std::size_t>(h) * static_cast<std::size_t>(hdim);
            for (int i = 0; i < HALF; ++i) {
                const float x0 = xh[i], x1 = xh[i + HALF];
                xh[i]        = x0 * cs[i] - x1 * sn[i];
                xh[i + HALF] = x0 * sn[i] + x1 * cs[i];
            }
        }
    }

    // Forward B tokens (B in 1..4) through blk.40!
    //   h_in[b]     : [8192] trunk residual (or previous MTP last_h_out for chained K>=2)
    //   emb_in[b]   : [2048] token embedding of the next token
    //   start_pos   : position of b=0 (b uses start_pos + b)
    //   out_emb_last: if non-null, writes final head_mix output [2048] for token b = B-1 (ready for lm_head!)
    void forward_batch(
        const float * const *h_in, const float * const *emb_in, int B, int start_pos,
        float *out_emb_last, int num_threads) {
        assert(loaded && B >= 1 && B <= 4);
        const float GQA_SCALE = 1.0f / std::sqrt(static_cast<float>(GQA_HDIM));

        alignas(32) float res_hc[4][HC_DIM];
        alignas(32) float mixed_x[4][D_MODEL];
        alignas(32) float blk_out[4][D_MODEL];
        alignas(32) float attn_inj[4][HC_MULT];
        alignas(32) float ffn_inj[4][HC_MULT];

        // 1) hnorm (single RMS over 8192) + enorm (2048) + eh_proj [2048 x 4096] across all B*4 HC streams
        //    in one unpacked-weight pass (each eh_proj weight row read once per call instead of once per token).
        //    B=1 path shares the identical [en|hn_*] first-half projection across the 4 HC streams.
        alignas(32) float hn[HC_DIM], en[D_MODEL];
        if (B == 1) {
            q4_rms_norm_vec(h_in[0],   hnorm.data(), hn, HC_DIM,  rms_eps);
            q4_rms_norm_vec(emb_in[0], enorm.data(), en, D_MODEL, rms_eps);
            float *eh_out[HC_MULT];
            for (int c = 0; c < HC_MULT; ++c) eh_out[c] = res_hc[0] + c * D_MODEL;
            gemm_q4_0_vnni_split4_half(eh_proj_q8.data(), en, hn, D_MODEL, eh_out, D_MODEL, num_threads);
        } else {
            alignas(32) float eh_in[4][HC_MULT][D_MODEL * 2];
            const float *eh_xs[16];
            float *eh_ys[16];
            for (int b = 0; b < B; ++b) {
                q4_rms_norm_vec(h_in[b],   hnorm.data(), hn, HC_DIM,  rms_eps);
                q4_rms_norm_vec(emb_in[b], enorm.data(), en, D_MODEL, rms_eps);
                for (int c = 0; c < HC_MULT; ++c) {
                    std::memcpy(eh_in[b][c],           en,               D_MODEL * sizeof(float));
                    std::memcpy(eh_in[b][c] + D_MODEL, hn + c * D_MODEL, D_MODEL * sizeof(float));
                    eh_xs[b * HC_MULT + c] = eh_in[b][c];
                    eh_ys[b * HC_MULT + c] = res_hc[b] + c * D_MODEL;
                }
            }
            gemm_q4_0_vnni_multi_streams(eh_proj_q8.data(), D_MODEL, D_MODEL * 2, eh_xs, B * HC_MULT, eh_ys, num_threads);
        }

        const float *pres[4] = {res_hc[0], res_hc[1], res_hc[2], res_hc[3]};
        float *pmix[4]       = {mixed_x[0], mixed_x[1], mixed_x[2], mixed_x[3]};
        float *painj[4]      = {attn_inj[0], attn_inj[1], attn_inj[2], attn_inj[3]};
        float *pfinj[4]      = {ffn_inj[0], ffn_inj[1], ffn_inj[2], ffn_inj[3]};

        // 2) Pre-Attention HC Mix (Q4_0 VNNI!)
        qwen4_hc_mix_q4_0_batch(pres, B, hc_attn_norm.data(), hc_attn_di_q8.data(), nullptr, hc_attn_up_q8.data(),
                                D_MODEL, HC_MULT, HC_LR, rms_eps, pmix, painj, num_threads);

        // 3) Batched QSA Projections (Q4_0 VNNI, 1 DDR4 read for all B tokens!)
        alignas(32) float q_full[4][8192], k_buf[4][512], v_buf[4][512], attn_o_in[4][4096];
        const float *cmix[4] = {mixed_x[0], mixed_x[1], mixed_x[2], mixed_x[3]};
        float *pq[4] = {q_full[0], q_full[1], q_full[2], q_full[3]};
        float *pk[4] = {k_buf[0],  k_buf[1],  k_buf[2],  k_buf[3]};
        float *pv[4] = {v_buf[0],  v_buf[1],  v_buf[2],  v_buf[3]};
        const bool need_full_last = (out_emb_last != nullptr);
        if (need_full_last) {
            const float *cm_last = cmix[B - 1];
            float *pq_last = pq[B - 1];
            gemm_q4_0_vnni_batch(attn_q_q8.data(), &cm_last, 1, &pq_last, 8192, D_MODEL, num_threads);
        }
        gemm_q4_0_vnni_batch(attn_k_q8.data(), cmix, B, pk, 512,  D_MODEL, num_threads);
        gemm_q4_0_vnni_batch(attn_v_q8.data(), cmix, B, pv, 512,  D_MODEL, num_threads);

        for (int b = 0; b < B; ++b) {
            const int pos = start_pos + b;
            const bool full_token = need_full_last && (b == B - 1);
            alignas(32) float q_cur[4096], g_cur[4096];
            if (full_token) {
                for (int h = 0; h < GQA_Q_HEADS; ++h) {
                    const float *src = q_full[b] + static_cast<std::size_t>(h) * 512ULL;
                    q4_rms_norm_vec(src, attn_q_norm.data(), q_cur + h * GQA_HDIM, GQA_HDIM, rms_eps);
                    std::memcpy(g_cur + h * GQA_HDIM, src + GQA_HDIM, GQA_HDIM * sizeof(float));
                }
            }
            for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                float *kh = k_buf[b] + kvh * GQA_HDIM;
                q4_rms_norm_vec(kh, attn_k_norm.data(), kh, GQA_HDIM, rms_eps);
            }
            if (full_token) apply_rope(q_cur, GQA_Q_HEADS, GQA_HDIM, pos);
            apply_rope(k_buf[b], GQA_KV_HEADS, GQA_HDIM, pos);

            for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                const std::size_t hs = static_cast<std::size_t>(pos) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                q4_quantize_kv_head_i8(k_buf[b] + kvh * GQA_HDIM, k_cache.data() + hs * GQA_HDIM, &k_scale[hs], GQA_HDIM);
                q4_quantize_kv_head_i8(v_buf[b] + kvh * GQA_HDIM, v_cache.data() + hs * GQA_HDIM, &v_scale[hs], GQA_HDIM);
            }

            std::vector<int> sel_pos;
            if (max_seq_len > QSA_TOP_K) {
                float    *kr = idx_k_raw.data();
                uint16_t *kp = idx_k_pool.data();
                gemv_q8_0_vnni(idx_k_q8.data(), mixed_x[b], kr + static_cast<std::size_t>(pos & 7) * QSA_IDX_DIM, QSA_IDX_DIM, D_MODEL, 1);
                if ((pos + 1) % QSA_KPOOL == 0) {
                    const int blk = pos / QSA_KPOOL;
                    alignas(32) float pool_f[QSA_IDX_DIM]{};
                    for (int j = 0; j < QSA_KPOOL; ++j) {
                        const float *s = kr + static_cast<std::size_t>((blk * QSA_KPOOL + j) & 7) * QSA_IDX_DIM;
                        for (int d = 0; d < QSA_IDX_DIM; ++d) pool_f[d] += s[d] * (1.0f / QSA_KPOOL);
                    }
                    q4_rms_norm_vec(pool_f, idx_k_norm.data(), pool_f, QSA_IDX_DIM, rms_eps);
                    apply_rope(pool_f, 1, QSA_IDX_DIM, blk * QSA_KPOOL);
                    q4_f32_to_f16_vec(pool_f, kp + static_cast<std::size_t>(blk) * QSA_IDX_DIM, QSA_IDX_DIM);
                }
                if (full_token && pos - kv_valid_start + 1 > QSA_TOP_K) {
                    alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];
                    gemv_q8_0_vnni(idx_q_q8.data(), mixed_x[b], qi, QSA_IDX_H * QSA_IDX_DIM, D_MODEL, 1);
                    for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi + h * QSA_IDX_DIM, idx_q_norm.data(), qi + h * QSA_IDX_DIM, QSA_IDX_DIM, rms_eps);
                    apply_rope(qi, QSA_IDX_H, QSA_IDX_DIM, pos);
                    qwen4_qsa_select_tokens_f16(qi, kp, pos, QSA_KPOOL, QSA_TOP_K, QSA_IDX_H, QSA_IDX_DIM, sel_pos);
                    if (kv_valid_start > 0) {
                        sel_pos.erase(std::remove_if(sel_pos.begin(), sel_pos.end(),
                                                     [this](int t) { return t < kv_valid_start; }),
                                      sel_pos.end());
                    }
                }
            }

            if (!full_token) continue;
            const bool use_sparse = !sel_pos.empty();
            const int dense_start = std::min(kv_valid_start, pos);
            const int n_att = use_sparse ? static_cast<int>(sel_pos.size()) : (pos - dense_start + 1);
            const int8_t   *kc = k_cache.data();
            const int8_t   *vc = v_cache.data();
            const uint16_t *ks = k_scale.data();
            const uint16_t *vs = v_scale.data();
            // 4-way GQA groups: reuse each K/V INT8 load+convert across 4 query heads
            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int grp = 0; grp < GQA_Q_HEADS / 4; ++grp) {
                const int h0 = grp * 4;
                const float *qhs[4], *ghs[4];
                float *ohs[4];
                for (int gg = 0; gg < 4; ++gg) {
                    qhs[gg] = q_cur + (h0 + gg) * GQA_HDIM;
                    ghs[gg] = g_cur + (h0 + gg) * GQA_HDIM;
                    ohs[gg] = attn_o_in[b] + (h0 + gg) * GQA_HDIM;
                }
                qwen4_qsa_f32_i8_gqa4(qhs, ghs, kc, ks, vc, vs, h0 / 8, GQA_KV_HEADS, GQA_HDIM,
                                      GQA_SCALE, use_sparse ? sel_pos.data() : nullptr,
                                      n_att, dense_start, ohs);
            }
        }
        // KV-only fast path (MTP priming / intermediate catch-up chunks): KV cache is complete,
        // skip attention output, MoE and residual head computation entirely.
        if (!need_full_last) return;

        const int lb = B - 1;
        {
            const float *paoin1 = attn_o_in[lb];
            float *pblk1 = blk_out[lb];
            gemm_q4_0_vnni_batch(attn_o_q8.data(), &paoin1, 1, &pblk1, D_MODEL, 4096, num_threads);
            qwen4_hc_combine(res_hc[lb], blk_out[lb], attn_inj[lb], D_MODEL, HC_MULT);
            const float *pr1 = res_hc[lb];
            float *pm1 = mixed_x[lb];
            float *pf1 = ffn_inj[lb];
            qwen4_hc_mix_q4_0_batch(&pr1, 1, hc_ffn_norm.data(), hc_ffn_di_q8.data(), nullptr, hc_ffn_up_q8.data(),
                                    D_MODEL, HC_MULT, HC_LR, rms_eps, &pm1, &pf1, num_threads);
        }

        // 5) Single-token last MoE (only the final token needs residual/logit output)
        alignas(32) float rlog1[N_EXPERTS];
        {
            const float *cm1 = mixed_x[lb];
            float *pr1 = rlog1;
            gemm_q8_0_vnni_batch(router_q8.data(), &cm1, 1, &pr1, N_EXPERTS, D_MODEL, num_threads);
        }
        std::array<int, TOP_K> uniq_e{};
        std::array<float, TOP_K> uniq_w{};
        int n_uniq = TOP_K;
        float rmax = rlog1[0];
        for (int e = 1; e < N_EXPERTS; ++e) if (rlog1[e] > rmax) rmax = rlog1[e];
        float rsum = 0.0f;
        for (int e = 0; e < N_EXPERTS; ++e) { rlog1[e] = std::exp(rlog1[e] - rmax); rsum += rlog1[e]; }
        std::pair<float, int> top8[N_EXPERTS];
        for (int e = 0; e < N_EXPERTS; ++e) top8[e] = {rlog1[e] / rsum, e};
        std::partial_sort(top8, top8 + TOP_K, top8 + N_EXPERTS, [](const auto &a, const auto &c) { return a.first > c.first; });
        float tsum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) tsum += top8[k].first;
        for (int k = 0; k < TOP_K; ++k) {
            uniq_e[static_cast<std::size_t>(k)] = top8[k].second;
            uniq_w[static_cast<std::size_t>(k)] = top8[k].first / tsum;
        }
        float sd = 0.0f;
        for (int k = 0; k < D_MODEL; ++k) sd += shexp_gate_w[static_cast<std::size_t>(k)] * mixed_x[lb][k];
        const float sh_gate1 = q4_sigmoid(sd);

        const uint8_t *exp_ptrs[32]{};
        get_experts_batch(uniq_e.data(), exp_ptrs, n_uniq, num_threads);

        alignas(32) BlockQ8_0 xq_moe1[D_MODEL / 32];
        quantize_row_q8_0_fast(mixed_x[lb], xq_moe1, D_MODEL);

        const int nt = std::clamp(num_threads, 1, MAX_THREADS);
        alignas(32) float thr_acc[MAX_THREADS][D_MODEL];
        for (int t = 0; t < nt; ++t) std::memset(thr_acc[t], 0, D_MODEL * sizeof(float));
        const int n_jobs = 1 + n_uniq;
        #pragma omp parallel num_threads(nt) if (nt > 1 && n_jobs >= 2)
        {
            const int tid = omp_get_thread_num();
            alignas(32) float em[4][MOE_INTER];
            alignas(32) BlockQ8_0 xq_mid[4][MOE_INTER / 32];
            #pragma omp for schedule(dynamic, 1)
            for (int ji = 0; ji < n_jobs; ++ji) {
                const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
                int nb_g = 1;
                int b_map[1] = {0};
                float w_map[1];
                if (ji == 0) {
                    wg = sh_g_q8.data(); wu = sh_u_q8.data(); wd = sh_d_q8.data();
                    w_map[0] = sh_gate1;
                } else {
                    const int u = ji - 1;
                    wg = exp_ptrs[u]; wu = wg + Q4_G_BYTES; wd = wu + Q4_U_BYTES;
                    w_map[0] = uniq_w[static_cast<std::size_t>(u)];
                }
                const BlockQ8_0 *pxin[1] = {xq_moe1};
                const BlockQ8_0 *pxmid[1] = {xq_mid[0]};
                constexpr std::size_t RB_2048 = (D_MODEL / 32) * Q4_0_BLOCK_BYTES;
                constexpr std::size_t RB_512  = (MOE_INTER / 32) * Q4_0_BLOCK_BYTES;
                for (int m = 0; m < MOE_INTER; ++m) {
                    float tg[1], tu[1];
                    vec_dot_q4_0_q8_0_vnni_batch(wg + static_cast<std::size_t>(m) * RB_2048, pxin, nb_g, D_MODEL, tg);
                    vec_dot_q4_0_q8_0_vnni_batch(wu + static_cast<std::size_t>(m) * RB_2048, pxin, nb_g, D_MODEL, tu);
                    em[0][m] = q4_silu(tg[0]) * tu[0];
                }
                quantize_row_q8_0_fast(em[0], xq_mid[0], MOE_INTER);
                for (int m = 0; m < D_MODEL; ++m) {
                    float to[1];
                    vec_dot_q4_0_q8_0_vnni_batch(wd + static_cast<std::size_t>(m) * RB_512, pxmid, nb_g, MOE_INTER, to);
                    thr_acc[tid][m] += w_map[0] * to[0];
                }
                (void)b_map;
            }
        }
        alignas(32) float moe_acc1[D_MODEL];
        for (int m = 0; m < D_MODEL; ++m) {
            float acc = 0.0f;
            for (int t = 0; t < nt; ++t) acc += thr_acc[t][m];
            moe_acc1[m] = acc;
        }
        qwen4_hc_combine(res_hc[lb], moe_acc1, ffn_inj[lb], D_MODEL, HC_MULT);
        std::memcpy(last_h_out.data(), res_hc[lb], HC_DIM * sizeof(float));

        // 6) Final MTP HC Head Mix for the last token
        {
            const float *pr = res_hc[lb];
            float *pm = out_emb_last;
            qwen4_hc_mix_q4_0_batch(&pr, 1, hc_head_norm.data(), nullptr,
                                    hc_head_dn_q8.data(), hc_head_up_q8.data(),
                                    D_MODEL, HC_MULT, HC_LR, rms_eps, &pm, nullptr, num_threads);
        }
    }
};

} // namespace n100
