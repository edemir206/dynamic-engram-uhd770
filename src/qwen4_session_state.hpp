#pragma once
// Wave 11A: Bit-Exact Persistent Session Snapshot (.n100state) for Qwen4-35B-A3B on NVMe
// Saves/restores 30L DeltaNet FP16 + 10L QSA INT8 KV (active [0..pos) only!) + PLE conv + token_history
// + blk.40 MTP KV + optional DFlash2 ring KV in < 0.5 s (replacing 15-50 min of 8K-32K prefill!).

#include "qwen4_moe_runtime.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace n100 {

struct __attribute__((packed)) Qwen4SessionHeader {
    uint32_t magic;              // 0x31545351 ("QST1")
    uint32_t version;            // 4 (invalidates states built before O_DIRECT Engram + batch A2/DeltaNet/MoE fixes)
    uint32_t pos;                // Active sequence position (tokens in KV/history)
    uint32_t vocab_size;
    uint32_t n_gqa;              // 10
    uint32_t n_dn;               // 30
    uint32_t has_last_trunk_h;
    uint32_t has_mtp;
    uint32_t mtp_kv_valid_start;
    uint32_t has_dflash2;
    uint32_t dflash2_kv_len;
    uint32_t ple_conv_elems;
    uint32_t dn_state_elems;
    uint32_t dn_conv_elems;
    uint32_t tok_hist_elems;
    uint32_t reserved;
};

inline std::string resolve_session_state_path(const std::string &arg, bool restrict_to_dir = false) {
    if (arg.empty()) return "";
    if (!restrict_to_dir && (arg.find('/') != std::string::npos || arg.find('\\') != std::string::npos)) {
        return arg;
    }
    const char *home = std::getenv("HOME");
    std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-sessions")
                                     : std::filesystem::path("/tmp/n100-sessions");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string fname = restrict_to_dir ? std::filesystem::path(arg).filename().string() : arg;
    if (fname.empty() || fname == "." || fname == ".." || fname.find('/') != std::string::npos || fname.find('\\') != std::string::npos) {
        return "";
    }
    if (fname.size() < 10 || fname.substr(fname.size() - 10) != ".n100state") fname += ".n100state";
    return (dir / fname).string();
}

inline bool save_qwen4_session_state(
    const Qwen4MoeRuntime &rt, int cur_pos, const std::string &path,
    std::size_t *bytes_written_out = nullptr, std::string *err_out = nullptr) {
    if (path.empty() || cur_pos < 0 || cur_pos > rt.max_seq_len) {
        if (err_out) *err_out = "Invalid session position";
        return false;
    }
    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (err_out) *err_out = "Cannot open file for writing: " + tmp_path;
        return false;
    }

    auto write_raw = [&](const void *p, std::size_t nb) -> bool {
        if (nb == 0) return true;
        f.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(nb));
        return static_cast<bool>(f);
    };

    const int n_gqa = static_cast<int>(rt.k_cache.size());
    const int n_blocks = (cur_pos + Qwen4MoeRuntime::QSA_KPOOL - 1) / Qwen4MoeRuntime::QSA_KPOOL;
    const uint32_t tok_n = static_cast<uint32_t>(std::min<std::size_t>(rt.token_history.size(), static_cast<std::size_t>(cur_pos)));

    Qwen4SessionHeader hdr{};
    hdr.magic              = 0x31545351U; // "QST1"
    hdr.version            = 4U;
    hdr.pos                = static_cast<uint32_t>(cur_pos);
    hdr.vocab_size         = static_cast<uint32_t>(rt.vocab_size);
    hdr.n_gqa              = static_cast<uint32_t>(n_gqa);
    hdr.n_dn               = 30U;
    hdr.has_last_trunk_h   = rt.has_last_trunk_h ? 1U : 0U;
    hdr.has_mtp            = rt.mtp.loaded ? 1U : 0U;
    hdr.mtp_kv_valid_start = static_cast<uint32_t>(rt.mtp.kv_valid_start);
    hdr.has_dflash2        = rt.dflash2.loaded ? 1U : 0U;
    hdr.dflash2_kv_len     = static_cast<uint32_t>(rt.dflash2.kv_len);
    hdr.ple_conv_elems     = static_cast<uint32_t>(rt.ple_conv_state.size());
    hdr.dn_state_elems     = static_cast<uint32_t>(rt.dn_state.size());
    hdr.dn_conv_elems      = static_cast<uint32_t>(rt.dn_conv_state.size());
    hdr.tok_hist_elems     = tok_n;

    bool ok = write_raw(&hdr, sizeof(hdr));
    ok = ok && write_raw(rt.dn_state.data(), rt.dn_state.byte_size());
    ok = ok && write_raw(rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
    ok = ok && write_raw(rt.ple_conv_state.data(), rt.ple_conv_state.size() * sizeof(float));
    if (hdr.has_last_trunk_h) {
        ok = ok && write_raw(rt.last_trunk_h.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
    }
    ok = ok && write_raw(rt.token_history.data(), static_cast<std::size_t>(tok_n) * sizeof(int32_t));

    // Active [0..cur_pos) INT8 KV + FP16 scales + 8-slot idx_k_raw + FP16 idx_k_pool for each trunk QSA layer
    const std::size_t kv_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * Qwen4MoeRuntime::GQA_HDIM;
    const std::size_t sc_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * sizeof(uint16_t);
    const std::size_t raw_bytes  = 8ULL * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(float);
    const std::size_t pool_bytes = static_cast<std::size_t>(n_blocks) * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(uint16_t);
    for (int gi = 0; ok && gi < n_gqa; ++gi) {
        ok = ok && write_raw(rt.k_cache[static_cast<std::size_t>(gi)].data(), kv_bytes);
        ok = ok && write_raw(rt.v_cache[static_cast<std::size_t>(gi)].data(), kv_bytes);
        ok = ok && write_raw(rt.k_scale[static_cast<std::size_t>(gi)].data(), sc_bytes);
        ok = ok && write_raw(rt.v_scale[static_cast<std::size_t>(gi)].data(), sc_bytes);
        ok = ok && write_raw(rt.idx_k_raw[static_cast<std::size_t>(gi)].data(), raw_bytes);
        ok = ok && write_raw(rt.idx_k_pool[static_cast<std::size_t>(gi)].data(), pool_bytes);
    }

    // Optional blk.40 MTP INT8 KV + indexer + last_h_out
    if (ok && hdr.has_mtp) {
        ok = ok && write_raw(rt.mtp.k_cache.data(), kv_bytes);
        ok = ok && write_raw(rt.mtp.v_cache.data(), kv_bytes);
        ok = ok && write_raw(rt.mtp.k_scale.data(), sc_bytes);
        ok = ok && write_raw(rt.mtp.v_scale.data(), sc_bytes);
        ok = ok && write_raw(rt.mtp.idx_k_raw.data(), raw_bytes);
        ok = ok && write_raw(rt.mtp.idx_k_pool.data(), pool_bytes);
        ok = ok && write_raw(rt.mtp.last_h_out.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
    }

    // Optional DFlash2 5-layer ring KV
    if (ok && hdr.has_dflash2) {
        for (int l = 0; ok && l < rt.dflash2.L; ++l) {
            const auto &kr = rt.dflash2.k_ring[static_cast<std::size_t>(l)];
            const auto &vr = rt.dflash2.v_ring[static_cast<std::size_t>(l)];
            ok = ok && write_raw(kr.data(), kr.size() * sizeof(uint16_t));
            ok = ok && write_raw(vr.data(), vr.size() * sizeof(uint16_t));
        }
    }

    const std::size_t total_b = ok ? static_cast<std::size_t>(f.tellp()) : 0;
    f.close();
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        if (err_out) *err_out = "Write error while saving session state";
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        if (err_out) *err_out = "Rename failed: " + ec.message();
        return false;
    }
    if (bytes_written_out) *bytes_written_out = total_b;
    return true;
}

inline bool load_qwen4_session_state(
    Qwen4MoeRuntime &rt, const std::string &path, int &out_pos,
    std::size_t *bytes_read_out = nullptr, std::string *err_out = nullptr) {
    if (path.empty()) {
        if (err_out) *err_out = "Invalid empty session path";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "Cannot open session state: " + path;
        return false;
    }
    auto read_raw = [&](void *p, std::size_t nb) -> bool {
        if (nb == 0) return true;
        f.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(nb));
        return static_cast<bool>(f);
    };

    Qwen4SessionHeader hdr{};
    if (!read_raw(&hdr, sizeof(hdr))) {
        if (err_out) *err_out = "Truncated session header";
        return false;
    }
    if (hdr.magic != 0x31545351U || hdr.version != 4U) {
        if (err_out) *err_out = "Invalid session magic/version";
        return false;
    }
    if (rt.max_seq_len < 0 ||
        hdr.pos > static_cast<uint32_t>(rt.max_seq_len) ||
        hdr.tok_hist_elems > hdr.pos ||
        hdr.mtp_kv_valid_start > hdr.pos) {
        if (err_out) *err_out = "Invalid session header bounds (pos=" + std::to_string(hdr.pos) + ", max_seq=" + std::to_string(rt.max_seq_len) + ")";
        return false;
    }
    if (hdr.dn_state_elems != rt.dn_state.size() || hdr.dn_conv_elems != rt.dn_conv_state.size() ||
        hdr.ple_conv_elems != rt.ple_conv_state.size() || hdr.n_gqa != rt.k_cache.size()) {
        if (err_out) *err_out = "Model geometry mismatch between runtime and saved session";
        return false;
    }

    rt.reset_state();
    bool ok = true;
    ok = ok && read_raw(rt.dn_state.data(), rt.dn_state.byte_size());
    ok = ok && read_raw(rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
    ok = ok && read_raw(rt.ple_conv_state.data(), rt.ple_conv_state.size() * sizeof(float));
    rt.has_last_trunk_h = (hdr.has_last_trunk_h != 0);
    if (rt.has_last_trunk_h) {
        ok = ok && read_raw(rt.last_trunk_h.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
    }
    rt.token_history.resize(hdr.tok_hist_elems);
    ok = ok && read_raw(rt.token_history.data(), static_cast<std::size_t>(hdr.tok_hist_elems) * sizeof(int32_t));

    const int cur_pos = static_cast<int>(hdr.pos);
    const int n_blocks = (cur_pos + Qwen4MoeRuntime::QSA_KPOOL - 1) / Qwen4MoeRuntime::QSA_KPOOL;
    const std::size_t kv_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * Qwen4MoeRuntime::GQA_HDIM;
    const std::size_t sc_bytes   = static_cast<std::size_t>(cur_pos) * Qwen4MoeRuntime::GQA_KV_HEADS * sizeof(uint16_t);
    const std::size_t raw_bytes  = 8ULL * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(float);
    const std::size_t pool_bytes = static_cast<std::size_t>(n_blocks) * Qwen4MoeRuntime::QSA_IDX_DIM * sizeof(uint16_t);

    for (uint32_t gi = 0; ok && gi < hdr.n_gqa; ++gi) {
        ok = ok && read_raw(rt.k_cache[gi].data(), kv_bytes);
        ok = ok && read_raw(rt.v_cache[gi].data(), kv_bytes);
        ok = ok && read_raw(rt.k_scale[gi].data(), sc_bytes);
        ok = ok && read_raw(rt.v_scale[gi].data(), sc_bytes);
        ok = ok && read_raw(rt.idx_k_raw[gi].data(), raw_bytes);
        ok = ok && read_raw(rt.idx_k_pool[gi].data(), pool_bytes);
    }

    if (ok && hdr.has_mtp) {
        const std::size_t mtp_total = 2 * kv_bytes + 2 * sc_bytes + raw_bytes + pool_bytes +
                                      static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float);
        if (rt.mtp.loaded) {
            rt.mtp.kv_valid_start = static_cast<int>(hdr.mtp_kv_valid_start);
            ok = ok && read_raw(rt.mtp.k_cache.data(), kv_bytes);
            ok = ok && read_raw(rt.mtp.v_cache.data(), kv_bytes);
            ok = ok && read_raw(rt.mtp.k_scale.data(), sc_bytes);
            ok = ok && read_raw(rt.mtp.v_scale.data(), sc_bytes);
            ok = ok && read_raw(rt.mtp.idx_k_raw.data(), raw_bytes);
            ok = ok && read_raw(rt.mtp.idx_k_pool.data(), pool_bytes);
            ok = ok && read_raw(rt.mtp.last_h_out.data(), static_cast<std::size_t>(Qwen4MoeRuntime::HC_DIM) * sizeof(float));
        } else {
            f.seekg(static_cast<std::streamoff>(mtp_total), std::ios::cur);
            ok = static_cast<bool>(f);
        }
    } else if (rt.mtp.loaded) {
        // Saved without MTP: start blk.40 valid window at cur_pos so it never reads zeroed KV!
        rt.mtp.kv_valid_start = cur_pos;
    }

    if (ok && hdr.has_dflash2) {
        if (rt.dflash2.loaded) {
            rt.dflash2.kv_len = static_cast<int>(hdr.dflash2_kv_len);
            for (int l = 0; ok && l < rt.dflash2.L; ++l) {
                auto &kr = rt.dflash2.k_ring[static_cast<std::size_t>(l)];
                auto &vr = rt.dflash2.v_ring[static_cast<std::size_t>(l)];
                ok = ok && read_raw(kr.data(), kr.size() * sizeof(uint16_t));
                ok = ok && read_raw(vr.data(), vr.size() * sizeof(uint16_t));
            }
        }
    }

    if (!ok) {
        rt.reset_state();
        if (err_out) *err_out = "Truncated or corrupted session file: " + path;
        return false;
    }
    out_pos = cur_pos;
    if (bytes_read_out) *bytes_read_out = static_cast<std::size_t>(f.tellg());
    return true;
}

} // namespace n100
