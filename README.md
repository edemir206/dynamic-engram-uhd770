# dynamic-engram-uhd770

**Intel UHD 770 Edition — an offline C++20 MoE + Engram inference engine for Intel Xe-LP integrated graphics and low-TDP x86 systems.**

`dynamic-engram-uhd770` runs **Qwen4-35B-A3B with a 20.5B static Engram** entirely on local hardware using custom CPU kernels, a Vulkan DP4A iGPU prefill path for **Intel UHD 770**, NVMe-backed tiered weights, and an OpenAI/Anthropic-compatible HTTP API with Open WebUI integration.

> **Attribution:** This repository is a derivative of the original
> **[dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine)** project by
> **Teitekaien / marcin-titkin** (Apache-2.0). The original runtime, kernels, architecture, CLI and
> Intel N100 optimization work are theirs. This edition is maintained by
> **[edemir206](https://github.com/edemir206)** and adds the UHD 770 deployment
> profile, OpenAI/Anthropic API, Open WebUI integration, persistent prompt-prefix cache, thinking levels,
> tool calling, 128K-context support and additional validation/benchmarks. See [NOTICE](NOTICE).

**Benchmarks:** [BENCHMARK.md](BENCHMARK.md) · **License:** [Apache-2.0](LICENSE) · **Upstream:** [marcin-titkin/dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine)

---

## Highlights

- **Intel UHD 770 / Xe-LP iGPU acceleration** — Vulkan DP4A zero-copy prefill for the dense A2-8L projections; `--no-igpu` falls back to CPU batching. The iGPU path is used by default when Vulkan is available.
- **Offline 35B-class MoE + Engram inference** — hybrid 30-layer Gated DeltaNet + 10-layer QSA/INT8 KV runtime, exact `K=8` MoE routing, pinned hot experts in RAM, cold experts streamed from NVMe (`io_uring` + `O_DIRECT` / `pread`).
- **128K-token context** (`API_MAX_SEQ=131072`) — validated with sparse QSA, long-context safety bounds, and a **16K-token default response limit**.
- **OpenAI-compatible API** — `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, streaming SSE and non-streaming JSON.
- **Anthropic-compatible API for Claude Code** — `POST /v1/messages`, `POST /v1/messages/count_tokens`, streaming `content_block_*` events, `tool_use` / `tool_result`, and automatic stripping of Claude Code's volatile `x-anthropic-billing-header`.
- **Tool / function calling** — OpenAI `tools` + `tool_calls` and Anthropic `tools` + `tool_use` are mapped into the Qwen4 chat template, with streaming deltas/events and incremental continuation after tool results.
- **Persistent prompt-prefix cache** — caches the exact system/tools prefix to disk so new OpenCode/Claude Code conversations only prefill the new user/tool suffix. Includes a pre-tail checkpoint and learned shared anchors for changing dates/cwd blocks.
- **Thinking levels** — no-think default plus the model's official `low`/`high`/`xhigh` reasoning efforts, exposed as model aliases and OpenAI `reasoning_effort`; reasoning is streamed separately in `reasoning_content`.
- **Open WebUI ready** — Docker Compose launcher, host-network guidance, and an optional overlayfs/chroot fallback for LXC/Proxmox hosts where Docker cannot create child mount namespaces.
- **Zero external runtime dependencies for the engine** — C++20 + OpenMP + pthreads + optional `dlopen` Vulkan; the HTTP adapter uses Python 3 standard library only.

---

## Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients / harnesses"]
        OW["Open WebUI"]
        OC["OpenCode"]
        CC["Claude Code"]
        CLI["dynamic_engram_cli"]
    end

    API["tools/openai_server.py\nOpenAI + Anthropic HTTP/SSE"]
    PC[("Persistent prompt-prefix cache\nsystem/tools boundary + anchors")]
    RT["C++20 runtime\nDeltaNet + QSA + MoE + Engram"]

    OW --> API
    OC --> API
    CC --> API
    CLI --> RT
    API --> RT
    API <--> PC

    subgraph Compute["Compute & memory"]
        IGPU["Intel UHD 770 (Xe-LP)\nVulkan DP4A iGPU prefill"]
        CPU["CPU AVX2 / FMA3 / F16C / AVX-VNNI\nMoE + DeltaNet + QSA + lm_head"]
        NVME[("NVMe\nGGUF + Engram + tiered v2 cache\ncold experts / snapshots")]
    end

    RT --> IGPU
    RT --> CPU
    RT --> NVME
```

The engine keeps one model instance in memory per API process (single-stream). Requests are serialized; this is intentional for predictable RAM usage and maximum single-user throughput.

---

## Tested Deployment Profile

This edition's API, cache, tool calling and long-context features were validated on:

| Component | Reference environment |
|---|---|
| CPU | 12th Gen Intel Core **i7-12700T** (8 online logical CPUs exposed in an LXC container; 4 OpenMP threads used) |
| iGPU | **Intel UHD Graphics 770** (Xe-LP, Vulkan DP4A prefill) |
| RAM | **8 GiB** total (MEM-GUARD auto-caps pinned hot experts) |
| Storage | NVMe-backed model/cache files |
| Model | `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated` |
| Engram | `Qwen4-35B-A3B-ngram-IQ4_NL` |
| Tiered cache | `Qwen4-35B-A3B-IQ3_XXS-IQ4NL-hybrid25.n100cache` |

> The upstream project was developed on an Intel N100. This repository keeps the `-march=gracemont`
> build target and AVX2/FMA3/F16C/AVX-VNNI requirements, and additionally targets systems with an
> **Intel UHD 770** iGPU. The engine supports other compatible Qwen4 GGUF/cache combinations; the table
> above is the exact profile used for the benchmark numbers in this README.

---

## Requirements

### Engine

- **OS:** Linux x86_64 (kernel headers with `linux/io_uring.h`; standard `linux-libc-dev` is enough)
- **CPU:** AVX2, FMA3, F16C and AVX-VNNI (Intel 12th gen+ / Alder Lake, N95/N97/N100/N150/N200/N305, or AMD Zen 5+)
- **RAM:** 16 GiB recommended; 8 GiB is usable with MEM-GUARD / reduced `--hot-experts`
- **Storage:** fast NVMe SSD; model + Engram + cache require tens of GB (not included in this repository)
- **Toolchain:** C++20 compiler (GCC 12+ or Clang 16+), CMake 3.20+, OpenMP, pthreads
- **Optional iGPU:** Vulkan loader + Intel Vulkan driver for UHD 770 prefill (`--no-igpu` disables it)
- **Optional ingest tools:** `poppler-utils` (`pdftotext`) / `tesseract-ocr` for PDF documents

### API and Open WebUI

- **Python 3.10+** (standard library only; no pip packages needed)
- **Docker + Docker Compose** for the normal Open WebUI setup
- On LXC/Proxmox hosts without nested Docker namespace support, `ui/run_openwebui_local.sh` can run the official Open WebUI image rootfs via overlayfs + chroot (see [Open WebUI](#open-webui)).

---

## Quickstart

### 1. Clone and build

```bash
git clone https://github.com/edemir206/dynamic-engram-uhd770.git
cd dynamic-engram-uhd770
./ui/setup_and_build.sh
```

The setup script checks CPU flags, builds with CMake, and runs `ctest`. You can also build manually:

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### 2. Provide model files

Model weights are **not distributed** in this repository. Place them in a local directory and point the
scripts to them. The launchers default to this upstream layout:

```text
/path/to/Qwen4-35B-A3B/
├── UD-Q4_K_M/
│   └── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
└── engram/
    └── Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

For custom/quantized models, set the paths explicitly:

```bash
export MODEL_DIR=/models/qwen4
export MODEL_GGUF=/models/qwen4/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export ENGRAM_FILE=/models/qwen4/Qwen4-35B-A3B-ngram-IQ4_NL.gguf
export CACHE_FILE=/models/qwen4/Qwen4-35B-A3B-IQ3_XXS-IQ4NL-hybrid25.n100cache
```

### 3. Build the tiered cache (once)

```bash
# Uses MODEL_GGUF / ENGRAM_FILE / CACHE_FILE from the environment
./ui/build_cache.sh
```

If the cache already exists, pass `--force` to rebuild it. Cache construction takes several minutes on
low-power CPUs.

### 4. Interactive CLI

```bash
./ui/start_engram_cli.sh
```

Useful interactive commands include `/reset`, `/save-state`, `/load-state`, `/think`, `/budget`, `/ingest`,
`/remember`, `/engram`, `/status` and `/stats`. Run the CLI with `--help` for the full flag list.

### 5. Start the OpenAI/Anthropic API

```bash
export API_KEY=change-me
./ui/start_openai_api.sh
```

Defaults:

| Setting | Default |
|---|---|
| Bind | `0.0.0.0:8000` (`API_HOST`, `API_PORT`) |
| Model id | `qwen4-35b-a3b` (`API_MODEL_ID`) |
| API key | `local-dev-key` in the launcher if `API_KEY` is unset; **set your own** |
| Context | `131072` tokens (`API_MAX_SEQ`) |
| Default max response | `16384` tokens (`API_DEFAULT_MAX_TOKENS`) |
| Default temperature | `0.25` no-think (`API_DEFAULT_TEMPERATURE` / `API_NO_THINK_TEMPERATURE`) and `0.45` with thinking (`API_THINK_TEMPERATURE`), matching upstream `chat_dynamic.sh` |
| Repeat penalty | `1.05` (`API_REPEAT_PENALTY`) |
| Presence penalty | `0.0` (`API_PRESENCE_PENALTY`) |
| Threads | `4` (`THREADS`) |

Check it:

```bash
curl http://SERVER_IP:8000/health
curl -H "Authorization: Bearer change-me" http://SERVER_IP:8000/v1/models
```

### 6. Open WebUI

On the same Docker host as the API:

```bash
export API_KEY=change-me
export OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1
./ui/start_openwebui.sh
```

Open `http://SERVER_IP:3000`, create the admin account, and select model `qwen4-35b-a3b`.
For Open WebUI on another machine use `OPENAI_API_BASE_URL=http://SERVER_IP:8000/v1`.

---

## API Reference

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, model id, RSS, max context |
| `GET` | `/v1/models` | OpenAI/Anthropic model list (including thinking aliases) |
| `GET` | `/v1/models/<id>` | Single model lookup |
| `POST` | `/v1/chat/completions` | OpenAI chat completions, non-stream or SSE |
| `POST` | `/v1/messages` | Anthropic Messages API (Claude Code), non-stream or SSE |
| `POST` | `/v1/messages/count_tokens` | Rough Anthropic token count estimate |

Authentication accepts either:

```http
Authorization: Bearer <API_KEY>
x-api-key: <API_KEY>
```

If `API_KEY` is empty, authentication is disabled (only use that on a trusted local host).

### OpenAI example

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Responda apenas: ok"}],
    "temperature": 0,
    "max_tokens": 32,
    "stream": false
  }'
```

Streaming:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Conte até 5"}],
    "stream": true
  }'
```

### Anthropic / Claude Code example

```bash
export ANTHROPIC_BASE_URL=http://SERVER_IP:8000
export ANTHROPIC_API_KEY=change-me
export ANTHROPIC_MODEL=qwen4-35b-a3b
claude
```

The server also accepts Anthropic requests with `x-api-key`. The volatile
`x-anthropic-billing-header: ...;` attribution prefix is stripped automatically so it does not break
prompt-prefix reuse; `CLAUDE_CODE_ATTRIBUTION_HEADER=0` is optional.

Example request:

```bash
curl http://127.0.0.1:8000/v1/messages \
  -H "x-api-key: change-me" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Responda apenas: ok"}]
  }'
```

### OpenCode

Point an OpenAI-compatible provider at `http://SERVER_IP:8000/v1`, API key `change-me`, model
`qwen4-35b-a3b` (or an Anthropic provider at `http://SERVER_IP:8000`). Example configuration for
OpenCode's OpenAI-compatible provider:

```json
{
  "provider": {
    "local-uhd770": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local Qwen4 UHD 770",
      "options": {
        "baseURL": "http://SERVER_IP:8000/v1",
        "apiKey": "change-me"
      },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B (no-think)" },
        "qwen4-35b-a3b-think-low": { "name": "Qwen4-35B-A3B (think low)" },
        "qwen4-35b-a3b-think-high": { "name": "Qwen4-35B-A3B (think high)" },
        "qwen4-35b-a3b-think-xhigh": { "name": "Qwen4-35B-A3B (think xhigh)" }
      }
    }
  }
}
```

Check your OpenCode version's config schema if it differs; the endpoint and model names are the important parts.

### Thinking levels

| Model alias | `reasoning_effort` | Reasoning budget |
|---|---|---:|
| `qwen4-35b-a3b` / `qwen4-35b-a3b-think-off` | `off` | disabled |
| `qwen4-35b-a3b-think-low` | `low` | 256 tokens |
| `qwen4-35b-a3b-think-high` | `high` | 4096 tokens |
| `qwen4-35b-a3b-think-xhigh` | `xhigh` | 8192 tokens |

These are the exact reasoning-effort values accepted by the model's GGUF chat template
(`off`, `low`, `high`, `xhigh`); there is no `medium` level. `reasoning_effort` overrides the model alias
per request, and unknown `-think-*` aliases or unsupported effort names are rejected with HTTP 400.
Reasoning is streamed separately from the final answer in OpenAI `reasoning_content` (and shown by Open
WebUI); the Anthropic path uses reasoning internally and emits the final text/tool blocks. Thinking tokens
consume the response token budget.

For long single-file code generation, `think-off` or `think-low` with temperature `0.2–0.4` is more stable
than `think-high` or `think-xhigh`.

### Tool / function calling

Both API families support tools:

- **OpenAI:** `tools` with `type: "function"`, assistant `tool_calls`, and `role: "tool"` messages with
  `tool_call_id`. Streaming emits `tool_calls` deltas and `finish_reason: "tool_calls"`.
- **Anthropic:** `tools` with `name`/`description`/`input_schema`, assistant `tool_use` blocks, and user
  `tool_result` blocks (converted to tool messages). Streaming emits `content_block_start` with
  `type: "tool_use"`, `input_json_delta`, and `content_block_stop`; `stop_reason` is `"tool_use"`.

The adapter maps tool schemas into the Qwen4 `<tools>...</tools>` system prompt, parses Qwen4
`<tool_call>` XML (with JSON and `<function_calls>` fallbacks), normalizes tool names/arguments against
the supplied schema, and includes the whole system/tools prefix in the prompt cache.

After a tool runs, send the tool result back with the conversation; the API uses the incremental
`CONT_B64` continuation and only prefills the new tool result plus the next assistant prompt.

Current tool-calling limitations: text-only tool results, no strict `tool_choice` enforcement, no
multimodal tool results.

### 128K context and response limits

- `API_MAX_SEQ=131072` sets the 128K context window. The model's native sparse QSA selects its top-K blocks;
  the engine stores INT8 KV and a pooled FP16 indexer state for the whole context.
- `API_DEFAULT_MAX_TOKENS=16384` sets the default response cap. Pass `max_tokens` (or
  `max_completion_tokens`) per request to override it.
- Requests that exceed the configured context return a `context_length_exceeded` error instead of silently
  truncating the prompt.
- The first prefill of a near-full 128K prompt is CPU/GPU intensive and can take several minutes; continuing
  the same conversation reuses the in-memory state.

### Environment variables

API launcher (`ui/start_openai_api.sh` / `tools/openai_server.py`):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `~/modele/Qwen4-35B-A3B` | Base model directory |
| `MODEL_GGUF` | `<MODEL_DIR>/UD-Q4_K_M/...gguf` | Qwen4 GGUF file |
| `ENGRAM_FILE` | `<MODEL_DIR>/engram/...gguf_file` | Static Engram GGUF |
| `CACHE_FILE` | `<MODEL_GGUF>.tiered_v2.n100cache` | Tiered v2 cache (or custom cache path) |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | HTTP bind |
| `API_KEY` | `local-dev-key` in launcher if unset | Bearer / `x-api-key` token; set empty to disable auth |
| `API_MODEL_ID` | `qwen4-35b-a3b` | Base model id |
| `API_MAX_SEQ` | `131072` | Context window tokens |
| `API_DEFAULT_MAX_TOKENS` | `16384` | Default max response tokens |
| `API_DEFAULT_TEMPERATURE` | `0.25` | Default temperature for no-think requests (`API_NO_THINK_TEMPERATURE` is also accepted) |
| `API_THINK_TEMPERATURE` | `0.45` | Default temperature for requests with thinking enabled |
| `API_REPEAT_PENALTY` | `1.05` | Default repeat penalty passed to the CLI |
| `API_PRESENCE_PENALTY` | `0.0` | Default presence penalty passed to the CLI |
| `API_THINK_BUDGET` | `512` | Default reasoning budget when `--think` is enabled |
| `API_CORS_ORIGIN` | `*` | CORS allow-origin header |
| `THREADS` | `4` | OpenMP threads passed to the CLI |
| `N100_PROMPT_CACHE_DIR` | `~/.cache/n100-prompt-cache` | Prompt-prefix cache directory |
| `N100_PROMPT_CACHE_ENTRIES` | `8` | Max cached prefix states (0 = unlimited) |
| `N100_PROMPT_CACHE_MIB` | `1024` | Prefix-cache disk budget in MiB (0 = unlimited, -1 = disable) |

Additional CLI flags can be passed through the launcher, e.g. `./ui/start_openai_api.sh --no-mtp`.

On 8 GiB hosts, keeping the 128K context reserves ~1.5 GiB for INT8 KV cache and
`[MEM-GUARD]` caps pinned hot experts (for example 74–79/256). For faster decode
without reducing context, disable the speculative defaults used by the CLI:

```bash
./ui/start_openai_api.sh --no-suffix --no-fr-spec --moe-spec-budget 0
```

This keeps `--max-seq 131072` while avoiding speculative overhead; on the reference
deployment a controlled decode test improved from ~28 to ~37 tok/s. Lowering
`API_MAX_SEQ` raises the hot-expert cap further (`32K` ≈105, `16K` ≈111 experts)
at the cost of a smaller context window and one-time prompt-cache re-warm.

With more RAM, raise `--hot-experts` while keeping the flags above. On the
reference deployment with 12 GiB the CLI's default `144/256` hot experts fit
without `[MEM-GUARD]` capping; with 14 GiB, `--hot-experts 210` pinned
`210/256` experts (7.68 GiB) with ~2.2 GiB system memory still available and
measured ~33.8 tok/s for short Python code, ~24.6 tok/s for prose, and ~40 tok/s
on a repetitive decode test. `[MEM-GUARD]` still automatically caps the value
if available memory is lower than expected.

---

## Persistent Prompt-Prefix Cache

Coding harnesses such as OpenCode and Claude Code resend a large system/tools prefix on every new
conversation. `dynamic-engram-uhd770` caches that prefix persistently:

- **Boundary state:** exact tokens up to the first user message (system prompt + tool schemas).
- **Pre-tail state:** ~512 tokens before the boundary; survives changing `Today's date`, `<env>`, cwd and
  similar volatile tails.
- **Learned shared anchors:** when a second system-prompt variant is seen, a state is saved at its longest
  shared prefix with an existing variant; later variants restore from that point.
- **Fingerprinting:** states are keyed by model/Engram path and sizes, context length, Q4/Q8 HC mode, MTP,
  DFlash and state version; invalid or corrupt states are ignored and replaced.
- **Atomic writes and pruning:** written via temp-file rename, limited by entry count and MiB budget.
- **Claude Code:** strips the changing `x-anthropic-billing-header` prefix before tokenization.

Measured on the reference deployment:

| Scenario | Cold | Cached |
|---|---:|---:|
| 665-token system prompt, new conversation | **9.71 s** | **0.87 s** (18 suffix tokens; state load ~8 ms) |
| Date/cwd tail changed | 7.84 s (pre-tail) | **0.84 s** (learned anchor) |
| 831-token system + 3 tools | **15.46 s** | **2.84 s** (30 suffix tokens) |
| ~6.1k-token OpenCode system prompt (observed) | **101 s** | **1.31 s** (64 suffix tokens) |

The cache is used for full `REQ_B64` requests; follow-up turns use the live incremental state. Disable it
with `--no-prompt-cache` or `N100_PROMPT_CACHE_MIB=-1`. The first request for a new system/tools combination
is always cold and pays the prefill once.

---

## Open WebUI

### Docker Compose (normal host)

```bash
export API_KEY=change-me
export OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1   # same host
# or: export OPENAI_API_BASE_URL=http://SERVER_IP:8000/v1  # remote API
./ui/start_openwebui.sh
```

Open `http://SERVER_IP:3000` (or `http://localhost:3000`), create the first admin account, and select
`qwen4-35b-a3b`. The compose file is `ui/openwebui-compose.yml`; it disables Ollama, points Open WebUI at
this API and keeps its data in a named volume.

Recommended settings for this single-stream engine:

- Disable automatic title/tag/follow-up generation and unnecessary RAG/embedding tasks so they do not
  queue behind or ahead of chat requests.
- Keep one active user/session for predictable latency.
- Keep `API_KEY` enabled and put TLS/reverse proxy (Caddy/nginx) in front for internet exposure.
- Enable model capability **Usage** so Open WebUI requests `stream_options.include_usage` and stores the
  API usage object on each assistant message.

### Show tokens/s per response

The adapter adds generation timing from the engine to the OpenAI `usage` object:
`response_token/s` (decode speed), `prompt_token/s` (prefill speed), `decode_ms` and `prefill_ms`.
Standard OpenAI clients ignore these extra numeric fields.

In Open WebUI, enable **Usage** in the model capabilities (or set the global default
`Admin Panel → Settings → Models → Model Defaults` / config key `models.default_metadata` to
`{"capabilities": {"usage": true}}`). After a response finishes, click the **Info (i)** button under the
assistant message; the tooltip shows `response_token/s`, `prompt_tokens`, `completion_tokens`,
`decode_ms` and `prefill_ms`. This is the engine's actual decode rate (the CLI's `tok_s`), shown after
the response completes rather than as a live streaming counter.

### LXC/Proxmox fallback (no nested Docker namespaces)

When Docker cannot create a child container because the host blocks `proc` mounts (common in unprivileged
LXC), `ui/run_openwebui_local.sh` runs the official Open WebUI rootfs through `overlayfs + chroot` in a
private mount namespace. Prepare the image layers and write the overlay lowerdir list to
`/models/openwebui-lowerdirs.txt`, then run the script under a systemd service or `unshare -m`. All paths
are configurable via `OPENWEBUI_ROOTFS`, `OPENWEBUI_UPPER`, `OPENWEBUI_WORK`, `OPENWEBUI_DATA`,
`OPENWEBUI_LOWERDIR_FILE`, `OPENWEBUI_PORT`, `OPENAI_API_BASE_URL` and `API_KEY`. When Open WebUI is
accessed through multiple addresses (for example LAN and VPN), set `WEBUI_TRUSTED_ORIGINS` to a
semicolon-separated exact origin list such as
`http://192.168.100.214:3000;http://10.250.100.214:3000`; the launcher patches Open WebUI's same-origin
check to accept those origins.

---

## Benchmarks

Full tables and methodology are in **[BENCHMARK.md](BENCHMARK.md)**. Highlights from this
`i7-12700T + UHD 770 + 8 GiB` deployment:

| Area | Result |
|---|---|
| Strict correctness hashes (`--max-seq 512`, strict flags) | strict1 `747f1354718cc04f3caa9820804d7b2e`, strict2 `aff60e95e85ef0c96deed739da1319fc`, strict3 `89fb2708711fee16dd364557d5c74e57`, pipeline MTP/non-MTP `52b7fd1a23d2583391b85e17458fc27c` |
| Pipeline decode/prefill (`prompt3`, `--gen 400`) | MTP: **31.16 tok/s** decode, **60.2 tok/s** prefill (`1379 ms`), `VmRSS 6017 MiB`; non-MTP: **20.25 tok/s**, **62.3 tok/s** prefill (`1332 ms`), `VmRSS 5881 MiB` |
| 128K context | `API_MAX_SEQ=131072`; API RSS ~5.3–5.6 GiB; 2248-token sparse-QSA prompt prefilled in **30.2 s** |
| Prompt-prefix cache | 665-token system: **9.71 s → 0.87 s**; changed tail: **7.84 s → 0.84 s**; 831-token system + 3 tools: **15.46 s → 2.84 s** |
| Tool calling | OpenAI and Anthropic non-stream/stream validated; incremental tool-result continuation **1.1–1.6 s** |

The upstream N100 benchmark tables (thermal sweep, sieve/PLE quantization, MoE fingerprints) are preserved
in [BENCHMARK.md](BENCHMARK.md) as historical reference for the original project. Numbers are
hardware-, quantization- and context-dependent.

---

## Repository Layout

```text
src/                     C++20 engine runtime, kernels, iGPU, Engram, session/prompt cache
tools/dynamic_engram_cli.cpp   CLI + JSON/CONT protocol
tools/openai_server.py         OpenAI + Anthropic HTTP/SSE adapter
ui/                      build/run/API/Open WebUI launchers and compose
tests/                   smoke/regression tests
BENCHMARK.md             benchmark tables and validation notes
NOTICE                   upstream attribution
LICENSE                  Apache-2.0
```

Generated files such as `build/`, `*.gguf`, `*.n100cache`, `*.n100state`, logs, benchmark scratch binaries
and editor backups are ignored by Git and are not part of releases.

---

## Known Limitations

- **Single-stream:** one model process serves one inference at a time; not a multi-tenant continuous-batching server.
- **Hardware target:** requires AVX2/FMA3/F16C/AVX-VNNI; UHD 770 Vulkan prefill requires a working Intel Vulkan driver, otherwise use `--no-igpu`.
- **Memory:** 16 GiB recommended; on 8 GiB hosts MEM-GUARD caps hot experts and swap/RSS should be monitored.
- **Long prompts:** near-128K cold prefill is slow on CPU; the prompt cache makes repeated/new conversations with the same system/tools fast, but the first prefill is paid once.
- **API:** tools are text-only, `tool_choice` is not strictly enforced, and multimodal tool results are not supported. Reasoning content is primarily exposed on the OpenAI path; Anthropic streaming emits the final text/tool blocks.
- **No bundled models/caches:** Qwen4 GGUF, Engram GGUF and tiered cache must be obtained/built locally; respect the model and dataset licenses.
- **Security:** the API defaults to binding `0.0.0.0` with a development key; change `API_KEY` or disable network exposure behind a firewall/reverse proxy.

---

## License & Attribution

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Original work: **dynamic-engram-engine** by Teitekaien / marcin-titkin
([upstream](https://github.com/marcin-titkin/dynamic-engram-engine)), base commit `99b5f59`
(`v1.0.4-sieve1024-pleq4-7-g99b5f59`). This derivative repository is maintained by
[edemir206](https://github.com/edemir206).
