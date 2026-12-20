<p align="center">
  <img src="assets/banner.png" alt="dynamic-engram-uhd770 — Offline C++20 MoE + Engram Engine for Intel UHD 770 / N100" width="100%" />
</p>

# dynamic-engram-uhd770

**Intel UHD 770 Edition** — offline C++20 MoE + Engram inference engine for Intel integrated GPUs and low-TDP edge CPUs.

> **Derived from the original `dynamic-engram-engine` project** by **Teitekaien / marcin-titkin**:
> [github.com/marcin-titkin/dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine).
> The original runtime, kernels, architecture and Intel N100 optimization work are theirs, licensed under
> Apache-2.0. This repository (`edemir206/dynamic-engram-uhd770`) is maintained by **Edemir Santos de Paula ([edemir206](https://github.com/edemir206))**
> and adds the OpenAI/Anthropic API, Open WebUI integration, persistent prompt-prefix cache, thinking levels,
> tool calling, 128K-context support and additional validation/benchmarks. See [NOTICE](NOTICE).

**Upstream:** [marcin-titkin/dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine) · **Original website:** [dee.titkin.com](https://dee.titkin.com) · **Benchmarks:** [BENCHMARK.md](BENCHMARK.md) · **License:** [Apache 2.0](LICENSE)

Offline, zero-dependency C++20 MoE + Engram inference engine and local knowledge base for low-TDP edge CPUs — developed and benchmarked on a **GMKtec NucBox G3** (**Intel N100**, 4 Gracemont cores, 1× DDR4-3200 16 GB RAM, Intel UHD Xe-LP iGPU, NVMe, **0 MiB process swap**).

It executes **Qwen4-35B-A3B (57B total with 20.5B static Engram)** entirely offline using exact `K=8` MoE routing, custom AVX2/AVX-VNNI/F16C kernels, and a persistent NVMe-backed memory layer without external ML frameworks or separate embedding models.

## Key Features

- **100% offline & zero external dependencies:** Pure C++20 with OpenMP, pthreads, and optional Vulkan iGPU prefill (`dlopen`).
- **Hybrid 57B MoE + Engram runtime:** 30-layer Gated DeltaNet (`FP16` state), 10-layer QSA (`INT8` KV cache), 256 routed experts (`K=8` exact, `144–152/256` pinned in RAM, cold experts streamed via `io_uring` / `pread` + `O_DIRECT`), and 20.5B static Engram table.
- **Dynamic User-Engram (`.engram_delta`):** `O(1)` RAM streaming document ingest (`.txt`, `.md`, `.pdf`, `.docx`, `.odt`, `.epub`, `.csv`) with L2-normalized Layer-1 PLE blending (`gate <= 0.30`).
- **QSA KV Splicing (`.qsa_kv`):** Precompiled 10-layer QSA INT8 KV blocks with RoPE-rebased multi-chunk stitching (`[#2][#1][Q]` ordering).
- **160-byte MoE Router Fingerprints (`.moe_fp`):** Zero-model semantic & cross-lingual fallback routing built from `L12..L31` Top-8 router histograms with optional mean-centering (`bg_mean`).
- **SAM-First Speculation (`--sam-only`):** Cross-session and document-seeded suffix automaton verification (`B=3..6`), skipping the ~528 MiB MTP `blk.40` drafter when desired.
- **Surprise Gate:** Passive auto-learning of high-NLL declarative facts with imperative-task and secret/PII prefiltering.

## Architecture Overview

```mermaid
flowchart LR
    U["User Prompt / CLI"] --> SG["Surprise Gate\n(prefilter + NLL)"]
    U --> RT["MoE Router\n(exact K=8)"]
    U --> UE["User-Engram Router\n(IDF + 160 B .moe_fp fallback)"]

    UE -->|"0-prefill splice\n[#2][#1][Q]"| QSA["10L QSA\n(INT8 KV cache)"]
    UE -->|"L1 PLE blend\n(gate <= 0.30)"| EN["Static 20.5B Engram\n+ .engram_delta (NVMe)"]

    RT -->|"hot (152/256)"| RAM["Pinned Hot Experts\n(RAM, 0 MiB swap)"]
    RT -->|"cold"| NVME["Cold Experts\n(NVMe io_uring / pread)"]

    EN --> DN["30L Gated DeltaNet\n(FP16 state)"]
    DN --> QSA
    RAM --> QSA
    NVME --> QSA

    QSA --> LM["1-bit FWHT lm_head Sieve\n(Top-1024 exact Q8_0)"]
    LM --> SAM["SAM-First Speculation\n(--sam-only, B=3..6)"]
    SAM --> OUT["Streaming Output"]
```

## Key Measured Results (Intel N100)

| Metric / Optimization | Measured Result | Notes |
|---|---|---|
| DDR4-3200 read ceiling (`STREAM` AVX2, `512 MiB × 6`) | **21.67 GB/s** | `2T`: 21.51 GB/s, `3T`: 21.65 GB/s, `4T`: 20.92 GB/s |
| `lm_head` 1-bit sieve (`sieve_k_cand`: `4096 → 1024`) | **-19.7% ms/t** (`4.962 → 3.986 ms/t`) | `160/160` (**100.0%**) Top-1 agreement, `19.97/20` Top-20 overlap |
| `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`) | **-10.00 MiB RAM**, **~-40.3% ms/t** | `21.25 → 11.25 MiB`; `2.621 → 1.564 ms/t` at matched clock (`rp=1.00`), 0 loops (`256 tok`), `3/3` factual recall |
| Process swap (`152/256` hot experts, `16K` ctx) | **0 MiB `VmSwap`** | `~6.96–6.98 GiB VmRSS` in `PURE_AR` (`--no-mtp --no-suffix`) |
| Best sustained thermal profile (`PURE_AR`, ~3 min) | **`4T_PASSIVE`** (`7.28 tok/s` mean, `7.70` steady) | `--threads 4`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_PROC_BIND=false` |

> **Thermal note:** Under continuous 3-minute decode load on this N100 mini-PC, all tested OpenMP profiles exceed `72°C` and trigger EC/DPTF clock cycling. Note that thermal/sustained numbers are indicative only — an external 5 V fan on top of the open case (lid removed) was used during parts of testing (see [BENCHMARK.md](BENCHMARK.md)). `4T_PASSIVE` avoids the barrier spin-wait convoy seen with `GOMP_SPINCOUNT=10000` / `300000` and is the default in `ui/chat_dynamic.sh`.

Full tables, methodology, and honest caveats are documented in [BENCHMARK.md](BENCHMARK.md).

### Additional validation on this derivative's reference deployment

The upstream N100 numbers above come from the original project. The API/cache/tool-calling work in this
repository was additionally validated on **12th Gen Intel Core i7-12700T** (8 online logical CPUs in an
LXC container, 4 threads used), **Intel UHD Graphics 770** (Vulkan DP4A iGPU prefill), **8 GiB RAM**,
with `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated` + Engram `IQ4_NL` + `hybrid25` tiered cache:

| Validation | Result |
|---|---|
| Strict hashes (`--max-seq 512`, strict flags) | strict1 `747f1354...`, strict2 `aff60e95...`, strict3 `89fb2708...`, MTP/non-MTP pipeline `52b7fd1a...` — all preserved |
| Pipeline decode/prefill (`prompt3`, `--gen 400`) | MTP: **31.16 tok/s** decode, **60.2 tok/s** prefill (`1379 ms`), `VmRSS 6017 MiB`; non-MTP: **20.25 tok/s**, **62.3 tok/s** prefill (`1332 ms`), `VmRSS 5881 MiB` |
| 128K context (`API_MAX_SEQ=131072`) | API starts with `max_seq=131072`, ~5.3–5.6 GiB RSS; 2248-token sparse-QSA prompt prefilled in **30.2 s** (~74.5 tok/s) |
| Prompt-prefix cache (665-token harness system) | cold **9.71 s** → cached new conversation **0.87 s** (load ~8 ms, only 18 suffix tokens); changed date/cwd tail **7.84 s** → next conversation **0.84 s** |
| Prompt cache with tools (831-token system + 3 tools) | cold **15.46 s** → cached **2.84 s** (`803/833` tokens restored) |
| OpenAI + Anthropic tool cycle | tool call → tool result → final answer; incremental tool-result continuation in ~1.1–1.6 s |
| Response limit & thinking levels | default **16K** response tokens; model aliases/reasoning_effort `off`/`low`/`medium`/`high`/`max` |

Exact commands and caveats are in [BENCHMARK.md](BENCHMARK.md). These numbers are hardware/environment-specific;
use them as a reference for this deployment, not as a universal guarantee.

## Interactive CLI

<p align="center">
  <img src="assets/cli-demo.png" alt="Qwen4-57B interactive CLI running on Intel N100 in SAM-Only mode with io_uring O_DIRECT" width="680" />
</p>

## Requirements

- **OS:** Linux (`x86_64`, kernel with `linux/io_uring.h` — included in standard `linux-libc-dev`)
- **CPU:** `AVX2`, `FMA3`, `AVX-VNNI`, `F16C` (e.g. Intel N95/N97/N100/N150/N200/i3-N305, Intel 12th gen+, or AMD Zen 5+; `CMakeLists.txt` compiles with `-march=gracemont`). This derivative was also validated on an Intel i7-12700T with 4 OpenMP threads.
- **RAM:** 16 GB recommended (~6.5–7.5 GiB `VmRSS` depending on `--hot-experts` and MTP/SAM mode)
- **Disk:** ~54 GB free on a fast NVMe SSD (~23 GB GGUF + ~21 GB Engram + ~10 GB tiered v2 cache)
- **Toolchain:** C++20 compiler (GCC 12+ or Clang 16+), CMake 3.20+, OpenMP, pthreads (no `liburing-dev` or `libvulkan-dev` needed)
- **Optional:** Intel Vulkan driver (for iGPU DP4A prefill; disable with `--no-igpu`), `poppler-utils` (`pdftotext`) / `tesseract-ocr` (for PDF ingest)

## Quickstart (Step by Step)

### 1. Install build tools (Ubuntu / Debian / Linux Mint)
```bash
sudo apt update && sudo apt install -y build-essential cmake
# Optional, for PDF ingest:
sudo apt install -y poppler-utils tesseract-ocr
```

### 2. Clone, check CPU, and build
```bash
git clone https://github.com/edemir206/dynamic-engram-uhd770.git
cd dynamic-engram-uhd770
./ui/setup_and_build.sh
```
The script verifies required CPU flags (`AVX2`, `FMA3`, `F16C`, `AVX-VNNI`), compiles `dynamic_engram_cli`, and runs the `ctest` smoke suite.

### 3. Download model files
Model weights are **not** included in this repository. Download the `unsloth/Qwen4-35B-A3B` files from Hugging Face and place them like this:

```text
/path/to/Qwen4-35B-A3B/
├── UD-Q4_K_M/
│   └── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (~23 GB)
└── engram/
    └── Qwen4-35B-A3B-engram-Q8_0.gguf_file           (~21 GB)
```

### 4. Build the one-time tiered v2 cache (~10 GB)
```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
./ui/build_cache.sh
```
This creates `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache` (a few minutes on an N100).

### 5. Start chatting
```bash
./ui/start_engram_cli.sh
```
*(Add `export MODEL_DIR=/path/to/Qwen4-35B-A3B` to your `~/.bashrc` if you don't want to set it in every terminal. You can also override `MODEL_GGUF`, `ENGRAM_FILE`, and `CACHE_FILE` individually.)*

For **OpenAI/Anthropic API + Open WebUI**, continue with [OpenAI-Compatible API + Open WebUI](#openai-compatible-api--open-webui). The API and Open WebUI launchers use the same `MODEL_DIR`/model env vars (defaults match the layout above).

## Usage & Manual Commands

`ui/chat_dynamic.sh` defaults to `4T_PASSIVE`, `--sam-only`, `--hot-experts 152`, `--moe-top-p 1.00` (exact `K=8`), `--no-think`, and `--repeat-penalty 1.05`.

### Interactive chat (no document library)
```bash
./ui/chat_dynamic.sh --chat
```

### Interactive chat with a user engram library (`~/engrams`)
```bash
./ui/start_engram_cli.sh
```

### Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta`
```bash
./ui/chat_dynamic.sh \
  --ingest /path/to/manual.pdf \
  --save-engram ~/engrams/manual.engram_delta \
  --ingest-overlap 48
```

### Pure autoregressive baseline (`PURE_AR`)
```bash
./ui/chat_dynamic.sh --no-mtp --no-suffix --chat
```

### Manual build & cache commands
```bash
cmake -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure

./build/dynamic_engram_cli \
  "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --engram "$MODEL_DIR/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --cache "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache" \
  --build-cache --threads 4
```

### Direct CLI options
```bash
./build/dynamic_engram_cli --help
```

## Repository Layout

- `src/` — Header-only C++20 runtime, SIMD/VNNI kernels, Vulkan DP4A prefill runner, GGUF tokenizer, and Dynamic User-Engram / QSA / SAM / MoE-FP modules.
- `tools/` — `dynamic_engram_cli.cpp` interactive/batch CLI and standalone validation tools.
- `tests/` — `dynamic_engram_smoke.test.cpp` unit & regression suite (`ctest`).
- `ui/` — Helper and launch scripts (`setup_and_build.sh`, `build_cache.sh`, `chat_dynamic.sh`, `start_engram_cli.sh`) and icon.
- `assets/` — Repository hero banner (`banner.png`, `1280×640`, also sized for GitHub Social Preview) and live CLI screenshot (`cli-demo.png`).
- `BENCHMARK.md` — Measured hardware numbers, caveats, and experiment summaries.

## OpenAI-Compatible API + Open WebUI

The repository includes a zero-dependency HTTP/SSE adapter around the validated
`dynamic_engram_cli --json-chat` process. It keeps **one persistent model
process** (single-stream) and exposes an OpenAI-compatible API for local WebUIs.

### Start the API server

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export API_KEY=local-dev-key          # set to "" to disable auth (local only)
./ui/start_openai_api.sh
```

Defaults:
- Bind: `0.0.0.0:8000` (override with `API_HOST`, `API_PORT`)
- Model id: `qwen4-35b-a3b` (`API_MODEL_ID`)
- Context: `API_MAX_SEQ=131072` (128K tokens; long prompt prefill takes minutes on CPU)
- Defaults: `API_DEFAULT_MAX_TOKENS=16384`, `API_DEFAULT_TEMPERATURE=0.7`
- Thinking levels: base model `qwen4-35b-a3b` is no-think (fastest). Pick a
  thinking alias in Open WebUI or send `reasoning_effort` (see below).
- Extra CLI flags can be appended, e.g. `./ui/start_openai_api.sh --no-mtp`.

Endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness, model id, RSS, context size |
| `GET` | `/v1/models` | OpenAI model list |
| `POST` | `/v1/chat/completions` | OpenAI chat completions, `stream: false` or `stream: true` (SSE) |
| `POST` | `/v1/messages` | Anthropic Messages API (Claude Code), `stream: false` or `true` |
| `POST` | `/v1/messages/count_tokens` | Rough Anthropic token count estimate |

Quick test (from the server or another machine on the LAN):

```bash
curl http://IP_DO_SERVIDOR:8000/health

curl http://IP_DO_SERVIDOR:8000/v1/chat/completions \
  -H "Authorization: Bearer local-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Diga apenas: ok"}],"temperature":0,"max_tokens":32}'

curl -N http://IP_DO_SERVIDOR:8000/v1/chat/completions \
  -H "Authorization: Bearer local-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Conte até 5"}],"stream":true}'
```

### Persistent prompt-prefix cache (OpenCode / Claude Code)

Harness system prompts are large (roughly 7k–14k tokens with tools). In
`--json-chat`, the CLI now keeps a **token-exact persistent prefix cache** of the
ChatML system region before the first user message:

- **Boundary state**: saved right after the system/developer messages. A new
  conversation from OpenCode or Claude Code restores this in ~10–100 ms and only
  prefills the new user message.
- **Pre-tail state**: saved ~512 tokens before the end of the system region, so a
  changed `Today's date` / `<env>` / working-directory tail only costs ~500
  tokens of prefill instead of the full harness prompt.
- **Learned shared anchors**: when a second system variant is seen, a state is
  also saved at the longest shared prefix between variants; future variants with
  the same prefix hit that anchor (typically only a few dozen tokens of prefill).
- **Claude Code billing header**: the volatile leading
  `x-anthropic-billing-header: ...;` attribution segment is stripped before
  tokenization (also on the OpenAI-compatible path for proxies), so it no longer
  breaks prefix reuse. `CLAUDE_CODE_ATTRIBUTION_HEADER=0` is optional.
- Tool schemas are part of the cached system/tools prefix, so a new coding-agent
  conversation with the same tools restores both system and tool definitions.
- States are saved atomically, fingerprinted by model, Engram, context size and
  state-affecting flags, and pruned by count/size. Corrupt or incompatible
  snapshots are ignored and replaced on the next prefill.
- The cache is only used for full-prompt `REQ_B64` requests; same-conversation
  turns continue using the incremental in-RAM state path. `--no-prompt-cache`
  disables it.

Configuration (CLI flags or environment variables):

```bash
export N100_PROMPT_CACHE_DIR="$HOME/.cache/n100-prompt-cache"  # default
export N100_PROMPT_CACHE_ENTRIES=8     # max prefix states on disk (0=unlimited)
export N100_PROMPT_CACHE_MIB=1024      # disk budget MiB (0=unlimited, -1=off)
# or: --prompt-cache-dir DIR --prompt-cache-entries N --prompt-cache-mib N
```

Measured on this machine with a 665-token harness system prompt:
- cold new conversation: **9.71 s** → cached new conversation: **0.87 s**
  (state loaded in ~8 ms, 18 suffix tokens prefilled);
- changed date/cwd tail: **7.84 s** → next conversation **0.84 s** (learned
  anchor; the pre-tail fallback prefilled only ~530 tokens on the first variant);
- Claude Code-style `x-anthropic-billing-header` varying every request: cache
  hit through `POST /v1/messages`, including streaming.

Claude Code connection example:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_API_KEY=local-dev-key
export ANTHROPIC_MODEL=qwen4-35b-a3b
claude
```

OpenCode can point an OpenAI-compatible provider at
`http://127.0.0.1:8000/v1` with API key `local-dev-key` and model
`qwen4-35b-a3b` (or an Anthropic provider at `http://127.0.0.1:8000`).
The server accepts both `Authorization: Bearer` and `x-api-key`.

### Thinking / reasoning levels

The API exposes thinking-level model aliases and accepts the standard
`reasoning_effort` request field:

| Model alias | `reasoning_effort` | Thinking budget |
|---|---|---:|
| `qwen4-35b-a3b` (default) | `off` | disabled (no-think) |
| `qwen4-35b-a3b-think-off` | `off` | disabled (no-think) |
| `qwen4-35b-a3b-think-low` | `low` | 256 tokens |
| `qwen4-35b-a3b-think-medium` | `medium` | 1024 tokens |
| `qwen4-35b-a3b-think-high` | `high` / `max` | 4096 / 8192 tokens |

In Open WebUI, reload the page and choose one of the model aliases in the model
selector. `reasoning_effort` overrides the model alias per request. Reasoning
tokens are streamed in `reasoning_content` (separate from the final `content`)
and count toward the response limit (`max_tokens`). Higher thinking levels are
slower; `low`/`medium` are a good tradeoff for normal chat. For long single-file
code generation (`think-off` or `think-low` with temperature 0.2–0.4) is more
stable than `think-high`; the API also stops generation automatically if it
detects runaway repeated output (a repetition loop).

The API defaults to a **128K-token context window** (`API_MAX_SEQ=131072`,
using the model's native sparse-attention/DeltaNet state; lower it to `98304`
for a 96K window if desired). The first prefill of a near-full 128K prompt is
expensive on CPU (roughly 20-40 minutes on this machine); continuing the same
conversation uses the incremental in-memory state path, so only new messages
are prefilled. Requests that exceed the configured context return
`context_length_exceeded` instead of silently truncating.

Supported: OpenAI chat completions and Anthropic `/v1/messages` text chat,
`system`/`user`/`assistant`/`tool` messages, `stream`, `temperature`,
`max_tokens`/`max_completion_tokens`, basic `stop`, `reasoning_effort`,
`reasoning_content` deltas, and tool/function calling on both API families.
Not supported yet: images/vision, logprobs, embeddings, continuous batching,
multimodal tool results, and strict enforcement of `tool_choice`.

### Tool / function calling

Both protocols map tools into Qwen4's chat template:

- OpenAI: `tools` (`type: function`), assistant `tool_calls`, and `role: tool`
  messages with `tool_call_id`.
- Anthropic: `tools` (`input_schema` is mapped to `parameters`), assistant
  `tool_use` blocks, and user `tool_result` blocks (converted to tool messages).
- The system prompt includes the full tool schemas, `Reasoning effort is set to
  ...`, and the Qwen4 tool-call format instructions. That entire system/tools
  region is part of the prompt-prefix cache.
- Model tool calls are parsed from the Qwen4 `<tool_call>` XML format (with
  JSON fallback) and returned as OpenAI `tool_calls` deltas or Anthropic
  `tool_use` / `input_json_delta` blocks. Model tool names/arguments are
  normalized against the supplied tool schema.
- After a tool executes, the next request with the assistant tool-call message
  plus tool result(s) uses an incremental `CONT_B64` continuation from the live
  KV/DeltaNet state; only the new tool result + next assistant prompt are
  prefilled. If the conversation diverged or tools changed, it falls back to a
  full cached-prefix request. Requests are serialized because the model
is single-stream and uses ~6 GiB RAM.

The adapter also keeps an incremental fast path: when a new request is exactly
the previous conversation plus one `user` message (typical WebUI behavior), it
continues from the in-memory CLI state instead of re-prefilling the full
history. Edited history/new conversations fall back to a clean reset + full
ChatML prompt.

### Open WebUI (Docker Compose)

A compose file and launcher are included. On the same machine as the API:

```bash
export API_KEY=local-dev-key
export OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1
./ui/start_openwebui.sh
```

If Open WebUI runs on another machine, point it at the API server IP:

```bash
export OPENAI_API_BASE_URL=http://IP_DO_SERVIDOR:8000/v1
./ui/start_openwebui.sh
```

Open `http://IP_DO_SERVIDOR:3000`, create the admin account, and select model
`qwen4-35b-a3b`. The compose file is `ui/openwebui-compose.yml`; override
`OPENWEBUI_PORT`, `OPENAI_API_BASE_URL`, and `API_KEY` via environment.

For best latency on this single-stream engine, disable automatic
title/tag/follow-up generation and unnecessary RAG/embedding tasks in Open
WebUI so background requests do not queue ahead of chat replies. For internet
exposure, put Caddy/nginx with TLS in front and keep `API_KEY` enabled.

On hosts where Docker cannot create child mount namespaces (for example an
unprivileged Proxmox/LXC container), `ui/run_openwebui_local.sh` provides an
optional fallback that runs the official Open WebUI image rootfs via
`overlayfs + chroot`. It expects the image layers and `openwebui-lowerdirs.txt`
to be prepared on the host; on normal Docker hosts use `ui/start_openwebui.sh`.

## Known Limitations

- **Single-stream edge focus:** Designed for single-user interactive inference on constrained RAM, not multi-tenant serving or continuous batching.
- **Architecture target:** Compiled with `-march=gracemont` (Intel N100 / Alder Lake-N); older CPUs without AVX-VNNI are not supported.
- **API caveats:** Tool calling is text-only and maps tool schemas into the Qwen4 chat template; `tool_choice` is not strictly enforced and multimodal tool results are not supported. Prompt-cache and throughput numbers are hardware/context-size dependent.
- **Sustained thermals:** Continuous multi-minute decode exceeds `72°C` on compact N100 cooling and induces EC/DPTF frequency cycling.
- **No bundled weights:** You must supply your own Qwen4-35B-A3B GGUF, static Engram file, and tiered v2 cache (generated via `--build-cache`).

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.

Original work: **dynamic-engram-engine** by Teitekaien / marcin-titkin
([upstream](https://github.com/marcin-titkin/dynamic-engram-engine)), base commit `99b5f59`
(`v1.0.4-sieve1024-pleq4-7-g99b5f59`). See [NOTICE](NOTICE).
