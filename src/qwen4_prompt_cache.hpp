#pragma once
// Persistent system/tools prompt-prefix cache for --json-chat (OpenAI + Anthropic harnesses).
//
// Each entry stores a token-exact prefix (e.g. the ChatML system/tools region before
// the first user message) and the corresponding bit-exact runtime state snapshot.
// New conversations with the same harness system prompt restore the snapshot and
// only prefill the new user suffix. A pre-tail entry (~512 tokens before the end
// of the system region) survives volatile date/cwd/env tails, and shared-prefix
// anchors are learned automatically when a second system variant is seen.

#include "qwen4_session_state.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace n100 {

class Qwen4PromptCache {
public:
    struct Entry {
        std::string state_path;
        std::string toks_path;
        std::vector<int32_t> toks;
        std::filesystem::file_time_type mtime{};
        std::uintmax_t bytes = 0;
    };

    Qwen4PromptCache(std::string base_dir, std::string fingerprint,
                     int max_entries = 8, int max_mib = 1024, bool verbose = true)
        : base_dir_(std::move(base_dir)), fingerprint_(std::move(fingerprint)),
          max_entries_(max_entries), max_mib_(max_mib), verbose_(verbose) {
        dir_ = (std::filesystem::path(base_dir_) / ("fp_" + fingerprint_)).string();
        scan();
    }

    const std::string &dir() const noexcept { return dir_; }
    const std::string &fingerprint() const noexcept { return fingerprint_; }
    int entry_count() const noexcept { return static_cast<int>(entries_.size()); }
    std::size_t total_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto &e : entries_) b += static_cast<std::size_t>(e.bytes);
        return b;
    }

    void scan() {
        entries_.clear();
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec) || !std::filesystem::is_directory(dir_, ec)) return;
        for (const auto &de : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            if (!de.is_regular_file(ec) || ec) continue;
            const std::string name = de.path().filename().string();
            static const std::string kSuffix = ".state";
            if (name.size() <= kSuffix.size() ||
                name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
            const std::string base = de.path().string().substr(0, de.path().string().size() - kSuffix.size());
            const std::string toks_path = base + ".toks";
            if (!std::filesystem::exists(toks_path, ec) || ec) continue;
            Entry e;
            e.state_path = de.path().string();
            e.toks_path = toks_path;
            if (!read_tokens(toks_path, e.toks) || e.toks.empty()) continue;
            e.mtime = std::filesystem::last_write_time(e.state_path, ec);
            if (ec) e.mtime = std::filesystem::file_time_type::min();
            const auto ss = std::filesystem::file_size(e.state_path, ec);
            const std::uintmax_t sb = ec ? 0 : ss;
            const auto ts = std::filesystem::file_size(e.toks_path, ec);
            const std::uintmax_t tb = ec ? 0 : ts;
            e.bytes = sb + tb;
            entries_.push_back(std::move(e));
        }
    }

    // Find the longest cached token prefix that is a prefix of prompt_toks.
    // Loads its state into rt and returns the restored position (0 on miss).
    int load_best_prefix(Qwen4MoeRuntime &rt, const std::vector<int32_t> &prompt_toks) {
        if (prompt_toks.empty()) return 0;
        scan();
        std::vector<std::size_t> order(entries_.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (entries_[a].toks.size() != entries_[b].toks.size())
                return entries_[a].toks.size() > entries_[b].toks.size();
            return entries_[a].mtime > entries_[b].mtime;
        });

        for (std::size_t idx : order) {
            Entry &e = entries_[idx];
            if (e.toks.empty() || e.toks.size() >= prompt_toks.size()) continue;
            if (!std::equal(e.toks.begin(), e.toks.end(), prompt_toks.begin())) continue;

            int loaded_pos = -1;
            std::size_t nbytes = 0;
            std::string err;
            const double t0 = Qwen4MoeRuntime::now_ms();
            const bool ok = load_qwen4_session_state(rt, e.state_path, loaded_pos, &nbytes, &err);
            if (ok && loaded_pos == static_cast<int>(e.toks.size())) {
                std::error_code ec;
                const auto now = std::filesystem::file_time_type::clock::now();
                std::filesystem::last_write_time(e.state_path, now, ec);
                if (!ec) e.mtime = now;
                if (verbose_) {
                    std::fprintf(stderr,
                                 "[PROMPT-CACHE] Loaded %d tok prefix in %.1f ms (%.1f MiB) <- %s\n",
                                 loaded_pos, Qwen4MoeRuntime::now_ms() - t0,
                                 static_cast<double>(nbytes) / (1024.0 * 1024.0),
                                 std::filesystem::path(e.state_path).filename().c_str());
                }
                return loaded_pos;
            }
            // Corrupt/incompatible snapshot: drop it so the next attempt can replace it.
            std::error_code ec;
            std::filesystem::remove(e.state_path, ec);
            std::filesystem::remove(e.toks_path, ec);
            std::fprintf(stderr, "[PROMPT-CACHE] Ignored invalid state %s (%s)\n",
                         std::filesystem::path(e.state_path).filename().c_str(),
                         err.empty() ? "prefix mismatch" : err.c_str());
        }
        return 0;
    }

    bool has_prefix(const std::vector<int32_t> &toks, int n) const {
        if (n <= 0 || n > static_cast<int>(toks.size())) return false;
        for (const auto &e : entries_) {
            if (static_cast<int>(e.toks.size()) != n) continue;
            if (std::equal(e.toks.begin(), e.toks.end(), toks.begin())) return true;
        }
        return false;
    }

    // Longest common prefix between prompt_toks and any stored prefix (for learning anchors).
    int longest_common_prefix(const std::vector<int32_t> &prompt_toks) const {
        int best = 0;
        for (const auto &e : entries_) {
            const int lim = static_cast<int>(std::min(e.toks.size(), prompt_toks.size()));
            int n = 0;
            while (n < lim && e.toks[static_cast<std::size_t>(n)] == prompt_toks[static_cast<std::size_t>(n)]) ++n;
            if (n > best) best = n;
        }
        return best;
    }

    // Save rt state at cur_pos whose token prefix is toks[0..cur_pos).
    bool save(Qwen4MoeRuntime &rt, int cur_pos, const std::vector<int32_t> &toks) {
        if (cur_pos <= 0 || cur_pos > rt.max_seq_len || cur_pos > static_cast<int>(toks.size())) return false;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            std::fprintf(stderr, "[PROMPT-CACHE] Cannot create dir %s: %s\n", dir_.c_str(), ec.message().c_str());
            return false;
        }
        scan();
        for (auto &e : entries_) {
            if (static_cast<int>(e.toks.size()) != cur_pos) continue;
            if (!std::equal(e.toks.begin(), e.toks.end(), toks.begin())) continue;
            const auto now = std::filesystem::file_time_type::clock::now();
            std::filesystem::last_write_time(e.state_path, now, ec);
            if (!ec) e.mtime = now;
            return true; // already cached
        }

        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i < cur_pos; ++i) {
            const uint32_t v = static_cast<uint32_t>(toks[static_cast<std::size_t>(i)]);
            for (int b = 0; b < 4; ++b) {
                h ^= static_cast<uint8_t>((v >> (b * 8)) & 0xFFU);
                h *= 1099511628211ULL;
            }
        }
        char hbuf[32];
        std::snprintf(hbuf, sizeof(hbuf), "%016llx", static_cast<unsigned long long>(h));
        std::string stem = "pc_" + std::to_string(cur_pos) + "_" + hbuf;
        std::string state_path = (std::filesystem::path(dir_) / (stem + ".state")).string();
        std::string toks_path = (std::filesystem::path(dir_) / (stem + ".toks")).string();
        // Extremely unlikely FNV collision with a different token vector; do not clobber it.
        if (std::filesystem::exists(state_path, ec)) {
            std::vector<int32_t> prev;
            if (!read_tokens(toks_path, prev) || static_cast<int>(prev.size()) != cur_pos ||
                !std::equal(prev.begin(), prev.end(), toks.begin())) {
                for (int k = 2; k < 1000; ++k) {
                    const std::string alt = stem + "_" + std::to_string(k);
                    state_path = (std::filesystem::path(dir_) / (alt + ".state")).string();
                    toks_path = (std::filesystem::path(dir_) / (alt + ".toks")).string();
                    if (!std::filesystem::exists(state_path, ec)) break;
                }
            }
        }

        const std::string toks_tmp = toks_path + ".tmp";
        {
            std::ofstream tf(toks_tmp, std::ios::binary | std::ios::trunc);
            if (!tf) return false;
            tf.write(reinterpret_cast<const char *>(toks.data()), static_cast<std::streamsize>(cur_pos) * 4);
            tf.flush();
            if (!tf) {
                std::filesystem::remove(toks_tmp, ec);
                return false;
            }
        }
        std::filesystem::rename(toks_tmp, toks_path, ec);
        if (ec) {
            std::filesystem::remove(toks_tmp, ec);
            return false;
        }
        std::size_t nbytes = 0;
        std::string serr;
        const double t0 = Qwen4MoeRuntime::now_ms();
        if (!save_qwen4_session_state(rt, cur_pos, state_path, &nbytes, &serr)) {
            std::filesystem::remove(toks_path, ec);
            std::fprintf(stderr, "[PROMPT-CACHE] Save failed at %d tok: %s\n",
                         cur_pos, serr.empty() ? "unknown error" : serr.c_str());
            return false;
        }
        if (verbose_) {
            std::fprintf(stderr,
                         "[PROMPT-CACHE] Saved %d tok prefix (%.1f MiB in %.1f ms) -> %s\n",
                         cur_pos, static_cast<double>(nbytes) / (1024.0 * 1024.0),
                         Qwen4MoeRuntime::now_ms() - t0,
                         std::filesystem::path(state_path).filename().c_str());
        }
        scan();
        prune();
        return true;
    }

private:
    static bool read_tokens(const std::string &path, std::vector<int32_t> &out) {
        out.clear();
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz == 0 || (sz % 4) != 0 || sz > (256ULL * 1024ULL * 1024ULL)) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        out.resize(static_cast<std::size_t>(sz / 4));
        f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(sz));
        return static_cast<bool>(f);
    }

    void prune() {
        if (entries_.empty()) return;
        std::vector<std::size_t> order(entries_.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (entries_[a].mtime != entries_[b].mtime) return entries_[a].mtime > entries_[b].mtime;
            return entries_[a].state_path > entries_[b].state_path;
        });
        const uint64_t budget = (max_mib_ > 0) ? static_cast<uint64_t>(max_mib_) * 1024ULL * 1024ULL : 0ULL;
        uint64_t used = 0;
        int kept = 0;
        std::vector<std::string> victims;
        for (std::size_t idx : order) {
            const Entry &e = entries_[idx];
            const bool over_entries = (max_entries_ > 0 && kept >= max_entries_);
            const bool over_bytes = (budget > 0 && kept > 0 && used + e.bytes > budget);
            if (over_entries || over_bytes) {
                victims.push_back(e.state_path);
                victims.push_back(e.toks_path);
                continue;
            }
            used += e.bytes;
            kept++;
        }
        std::error_code ec;
        for (const auto &v : victims) std::filesystem::remove(v, ec);
        if (!victims.empty()) {
            if (verbose_) {
                std::fprintf(stderr, "[PROMPT-CACHE] Pruned %zu entr%s; kept %d (%.1f MiB)\n",
                             victims.size() / 2, victims.size() == 2 ? "y" : "ies", kept,
                             static_cast<double>(used) / (1024.0 * 1024.0));
            }
            scan();
        }
    }

    std::string base_dir_;
    std::string fingerprint_;
    std::string dir_;
    int max_entries_ = 8;
    int max_mib_ = 1024;
    bool verbose_ = true;
    std::vector<Entry> entries_;
};

} // namespace n100
