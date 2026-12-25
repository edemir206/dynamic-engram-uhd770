# Benchmarks & Empirical Findings

> **Scope note:** Sections 1–3 below are the original upstream N100 measurements, kept for historical
> reference and attribution. **Section 4** contains the validation and benchmarks for this
> `dynamic-engram-uhd770` derivative (`Intel UHD 770` / `i7-12700T` deployment).

All numbers below were measured directly on physical hardware:

- **Host:** GMKtec NucBox G3 — Intel N100 (4C/4T Gracemont, AVX2/FMA3/AVX-VNNI/GFNI/F16C, no AVX-512)
- **Memory & Storage:** 15.6 GiB usable 1× DDR4-3200, 2.0 GiB swap, NVMe SSD
- **iGPU:** Intel UHD Xe-LP (24 EU, Vulkan DP4A prefill)
- **Model:** Qwen4-35B-A3B (`UD-Q4_K_M` + 20.5B static Engram `Q8_0`), tiered v2 cache (`6L A2-8L` edges + `34L HYBRID_25B`), exact `K=8` routing (`--moe-top-p 1.00`)
- **Measured DDR4 read ceiling (`STREAM` AVX2, `512 MiB × 6`, `2.92 GHz`):** `21.67 GB/s` (`2T`: `21.51 GB/s`, `3T`: `21.65 GB/s`, `4T`: `20.92 GB/s`)

---

## 1. Sustained Thermal Profile Sweep (`PURE_AR`)

Continuous multi-turn load using `--no-mtp --no-suffix --hot-experts 152 --max-seq 16384 --moe-top-p 1.00 --gen 190 --temp 0.0 --no-think --repeat-penalty 1.05` (`pos ≤ 2048` across all measured turns, 5 complete turns = `950` generated tokens before the pre-fix Turn-6 Surprise Gate `SIGSEGV`, which was fixed in commit `70587bc`). Sensors sampled every 2 seconds (`thermal_zone2/temp`, `cpu0/cpufreq/scaling_cur_freq`).

| Profile | Per-turn `tok/s` (T1–T5) | Mean | Steady (T3+) | Min | Duration | Temp start / mean / max | Time `>72°C` | Freq `≥30s` mean (min) | `hc` (T5) | Process `VmSwap` |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| **`4T_PASSIVE`** (`SPIN=0`, no bind) | 6.40 / 6.87 / 7.95 / 6.18 / 8.98 | **7.28** | **7.70** | **6.18** | 194 s | 55.0°C / 75.9°C / 91.0°C | 132 s | **2552 MHz** (935) | **16.7 ms/t** | 0 MiB |
| `3T_PASSIVE_BIND` (`SPIN=0`, `BIND=true`, `cores`) | 8.95 / 6.75 / 6.93 / 5.60 / 7.88 | 7.22 | 6.80 | 5.60 | 213 s | 77.0°C\* / 83.7°C / 90.0°C | 198 s | 2508 MHz (700) | 22.1 ms/t | 0 MiB |
| `4T_SPIN10K` (`SPIN=10000`, no bind) | 6.18 / 9.02 / 6.94 / 6.75 / 5.77 | 6.93 | 6.49 | 5.77 | 287 s | 77.0°C\* / 81.7°C / 95.0°C | 230 s | 2176 MHz (699) | 38.1 ms/t | 0 MiB |

### Caveats
- **Non-stock / inconsistent cooling:** Because the unit frequently throttled under repeated benchmarks, an external small 5 V fan placed on top of the open mini-PC (with the top lid removed) was used during parts of testing. Temperature and sustained frequency readings above are therefore **not** strictly controlled stock-enclosure measurements and should be treated as relative / indicative only.
- **\*Warmer starting temperature:** `3T_PASSIVE_BIND` and `4T_SPIN10K` started at `77.0°C` (warm chassis/heatsink from the prior run) compared to `55.0°C` for `4T_PASSIVE`, which partly accounts for their higher mean temperature and longer time above `72°C`.
- **No profile stays `<72°C` under continuous load:** Even `4T_PASSIVE` starting from `55.0°C` reached `91.0°C` with EC/DPTF frequency cycling (`935–2900 MHz`).
- **Why `4T_PASSIVE` was chosen:** `4T_SPIN10K` suffers severe OpenMP barrier spin convoying on 4 cores (`hc` jumped to `36.5–38.1 ms/t`). `4T_PASSIVE` delivered the highest mean (`7.28 tok/s`), highest steady-state (`7.70 tok/s`), highest minimum (`6.18 tok/s`), lowest `hc` (`16.7 ms/t`), and `0 MiB` process swap (`VmRSS` `6.96–6.98 GiB`). Note that `io_uring` fell back to `pread + O_DIRECT` inside the sandboxed test environment.

---

## 2. Exp #12B — `lm_head` Sieve & Layer-1 PLE Quantization

Measured on `4T_PASSIVE` with `144/256` hot experts using exact `K=8` routing.

### Part A: `sieve_k_cand` (`4096 → 2048 → 1024`)
Evaluated on **160 identical `mixed_x` hidden states** during greedy decoding of a technical English prompt, alternating call order `(4096, 2048, 1024)` and `(1024, 2048, 4096)` across steps to cancel thermal/clock drift.

| `sieve_k_cand` | Mean `ms/t` | Median `ms/t` | Mean delta vs 4096 | Top-1 vs 4096 | Top-20 overlap |
|---:|---:|---:|---:|---:|---|
| `4096` (baseline) | `4.962` | `3.754` | — | `160/160 (100.0%)` | `20.00/20` (min 20) |
| `2048` | `4.491` | `3.286` | `-0.471 ms/t` (`-9.5%`) | `160/160 (100.0%)` | `19.99/20` (min 19) |
| **`1024` (adopted)** | **`3.986`** | **`2.984`** | **`-0.976 ms/t` (`-19.7%`)** | **`160/160 (100.0%)`** | **`19.97/20` (min 19, `max_gap=0.000`)** |

### Part B: `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`)
Layer 1 (`is_ple = true`) weight matrices quantized directly from source GGML to `Q4_0` using `gemm_q4_0_vnni_batch`.

| Variant | Size (MiB) | `256 tok`, `rp=1.00` (`ple ms/t`, `tok/s`, n-grams) | `256 tok`, `rp=1.05` (`ple ms/t`, `tok/s`, n-grams) | `stiga_3256p` recall |
|---|---:|---|---|---|
| `Q8_0` (baseline) | `21.25` | `2.621 ms/t`, `6.43 tok/s`, `max_4g=2 max_6g=1`, `loop=NO` | `2.567 ms/t`, `6.49 tok/s`, `max_4g=2 max_6g=1`, `loop=NO` | `3/3`, `glow_plug=NO` |
| **`Q4_0 VNNI` (adopted)** | **`11.25`** | **`1.564 ms/t` (`-40.3%`)**, `6.09 tok/s`, `max_4g=1 max_6g=1`, `loop=NO` | `0.961 ms/t`\*, `10.25 tok/s`\*, `max_4g=1 max_6g=1`, `loop=NO` | **`3/3`, `glow_plug=NO`** |

- **\*Clock caveat:** During `Q4_0 rp=1.05`, the CPU boosted higher (`10.25` vs `6.49 tok/s`). The clock-matched speedup is **~`-40.3%`** (`2.621 → 1.564 ms/t`, `~1.0–1.1 ms/t` saved) from the `rp=1.00` comparison, plus **`-10.00 MiB` RAM**.

---

## 3. Exp #14A — Centered-IDF for 160-Byte MoE Router Fingerprints

Offline evaluation on real Qwen4-57B `L12..L31` router activation histograms (`20 × 256 = 5120` `(layer, expert)` pairs) across **8 intra-domain snowblower manual sections** and **8 queries** (4 English + 4 Polish paraphrases with zero shared keywords). All variants emit the exact same binary `160 B` signature (`20 × Top-8 uint8_t`) scored with `moe_fp_overlap_score`. Mean and IDF are computed strictly from the 8 document chunks.

Document frequency (`df = 0..8`) across the 5120 pairs: `df=0: 1760 (34.4%)`, `df=1: 588`, `df=2: 391`, `df=3: 281`, `df=4: 282`, `df=5: 299`, `df=6: 235`, `df=7: 280`, `df=8: 1004 (19.6%)`.

| Variant | Top-1 | Top-3 | Min margin | Mean margin | Hit margin (Top-1) |
|---|---:|---:|---:|---:|---:|
| `V0: Raw Top-8 (no mean/IDF)` | `7/8` (2 ties at `+0.0000`) | `8/8` | `-0.0125` | `+0.0219` | `+0.0268` |
| **`V1: Centered Top-8 (tf - mean)`** | **`7/8` (0 ties)** | **`8/8`** | `-0.0938` | **`+0.0406` (1.85×)** | **`+0.0598` (2.23×)** |
| `V2: TF-IDF smooth (tf * idf_s)` | `7/8` | `8/8` | `-0.0188` | `+0.0281` | `+0.0348` |
| `V3: Centered-IDF smooth` | `7/8` | `8/8` | `-0.1187` | `+0.0273` | `+0.0482` |
| `V4: Centered-IDF sharp (no +1)` | `6/8` | `8/8` | `-0.1000` | `+0.0109` | `+0.0365` |
| `V5: Centered-IDF (df > 1.25*mean)` | `7/8` | `8/8` | `-0.0938` | `+0.0359` | `+0.0545` |
| `V6: Z-score (tf-mean)/(std+0.05)` | `3/8` | `6/8` | `-0.0562` | `-0.0062` | `+0.0229` |

### Why Centering-Only (`V1`) Won
Subtracting the document mean (`V1`) suppresses the `1004` (`19.6%`) ubiquitous background experts that fire in every chunk, nearly doubling the mean margin (`+0.0219 → +0.0406`), more than doubling the Top-1 hit margin (`+0.0268 → +0.0598`), and eliminating both fragile `+0.0000` ties. Adding IDF (`V3`–`V5`) or Z-score normalization (`V6`) on a small `N=8` intra-domain corpus over-weights rare `df=1` noise experts that do not generalize across English-to-Polish queries or paraphrases. Because `src/user_engram_moe_fp.hpp` already supports optional `bg_mean` subtraction (`V1`), IDF weighting was **not** added.

---

## 4. Derivative Deployment Validation — API, 128K Context, Prompt Cache & Tools

The upstream sections above were measured on the original GMKtec N100 host. The
OpenAI/Anthropic API, prompt-prefix cache, tool calling and long-context changes
in this derivative were validated on a different, explicitly documented
reference environment:

- **Host:** Linux LXC container on Intel **Core i7-12700T** (8 online logical CPUs exposed to the container; **4 OpenMP threads** used), **Intel UHD Graphics 770** Vulkan DP4A iGPU prefill
- **RAM:** 8 GiB total (model auto-caps pinned hot experts via `[MEM-GUARD]`)
- **Model files:** `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated` GGUF, Engram `Qwen4-35B-A3B-ngram-IQ4_NL`, tiered cache `Qwen4-35B-A3B-IQ3_XXS-IQ4NL-hybrid25.n100cache`
- **Important:** these numbers are not directly comparable to the N100 tables above; they document the API/cache/tool-calling deployment profile.

### 4.1 Strict correctness and pipeline throughput

Commands (strict hashes):

```bash
./build/dynamic_engram_cli <MODEL> --engram <ENGRAM> --cache <CACHE> \
  --threads 4 --max-seq 512 --no-batch-prefill --no-igpu --no-suffix \
  --no-fr-spec --moe-spec-budget 0 --no-think --temp 0 \
  --prompt-file <PROMPT> --gen <GEN>
```

| Check | Result |
|---|---|
| strict1 (gen 40) | `747f1354718cc04f3caa9820804d7b2e` |
| strict2 (gen 160) | `aff60e95e85ef0c96deed739da1319fc` |
| strict3 (gen 400) | `89fb2708711fee16dd364557d5c74e57` |
| pipeline MTP / non-MTP (`prompt3`, gen 400) | `52b7fd1a23d2583391b85e17458fc27c` (identical) |

Pipeline performance (same deployment, `--threads 4 --max-seq 512 --no-suffix --no-fr-spec --moe-spec-budget 0 --no-think --temp 0`):

| Mode | Decode mean | Best step | Prefill | VmRSS |
|---|---:|---:|---:|---:|
| MTP blk.40 active | **31.16 tok/s** | 42.24 tok/s | 1379 ms (60.2 tok/s) | 6017 MiB |
| `--no-mtp` | **20.25 tok/s** | 24.63 tok/s | 1332 ms (62.3 tok/s) | 5881 MiB |

### 4.2 128K context window and sparse QSA

- API launched with `--max-seq 131072` (`API_MAX_SEQ=131072`), safe `[MEM-GUARD]` hot-expert cap (~70–78 per layer), `/health` reported `max_seq=131072` and `VmRSS ~5.3–5.6 GiB`.
- `MAX_SC` in `qwen4_qsa_f32_i8_gqa4` raised from 2048 to 2056 so QSA selection (2048 top tokens + up to 3 tail tokens) does not overflow when context passes 2048.
- Sparse-QSA smoke test: 2248-token prompt prefilled in **30.19 s** (~74.5 tok/s), answered coherently in the same API process.

### 4.3 Persistent prompt-prefix cache (OpenCode / Claude Code)

`src/qwen4_prompt_cache.hpp` stores token-exact ChatML system/tools-prefix
states (boundary checkpoint, ~512-token pre-tail checkpoint, and learned shared
anchors) in `~/.cache/n100-prompt-cache/`; tests were on the deployment above.

| Scenario | Cold | Cache hit |
|---|---:|---:|
| 665-token system prompt (new conversation) | **9.71 s** | **0.87 s** (647/665 restored, 18 suffix tokens, state load ~8 ms, 40.6 MiB) |
| Same system, changed date/cwd tail | 7.84 s (pre-tail restore) | **0.84 s** (learned anchor) |
| 831-token system + 3 tool schemas | **15.46 s** | **2.84 s** (803/833 restored, 30 suffix tokens) |
| Real OpenCode session (~6.1k-token system prompt, observed during validation) | **101.0 s** prefill | **1.31 s** (6131/6195 restored, 64 suffix tokens; 103.7 MiB state) |

Claude Code's volatile `x-anthropic-billing-header: ...;` prefix is stripped
before tokenization; varying `cch`/`cc_version` values still hit the cache
through `POST /v1/messages`, including streaming.

### 4.4 Thinking levels, response limit and tool calling

- Default response limit: **16384 tokens** (`API_DEFAULT_MAX_TOKENS=16384`), configurable; `API_MAX_SEQ=131072`.
- Thinking aliases: `qwen4-35b-a3b` / `-think-off` (no reasoning), `-think-low` (256-token budget), `-think-high` (4096), `-think-xhigh` (8192); `reasoning_effort` can override per request (`off/low/high/xhigh`, matching the GGUF chat template).
- OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` tool calling verified non-stream and streaming:
  - Qwen4 `<tool_call><function=...><parameter=...>` template plus special-token recognition for `<tool_call>` / `</tool_call>` / `<tool_response>` / `</tool_response>`.
  - Tool results continue through an incremental `CONT_B64` state path.
  - Observed tool-result follow-up latency: **~1.1–1.6 s** (e.g., `read_file` → `"Ola mundo"` final answer).
  - Tool names/arguments are sanitized against supplied schemas; Qwen4 XML, JSON fallback and `<function_calls><invoke ...>` variants are parsed.
