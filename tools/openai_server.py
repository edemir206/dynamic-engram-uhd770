#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP/SSE adapter for dynamic_engram_cli.

It keeps ONE persistent `dynamic_engram_cli --json-chat` process (the model is
single-stream and uses ~6 GiB RAM), serializes inference requests, and exposes:

  GET  /health
  GET  /v1/models
  GET  /v1/models/<id>
  POST /v1/chat/completions   (stream=false or stream=true SSE)

No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
import base64
import codecs
import contextlib
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Reply directly in the same language "
    "as the user. Output only the final answer; never write internal reasoning, "
    "planning, or meta-commentary."
)

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)
THINK_OFF_LEVELS = {"off", "none", "minimal", "disabled", "false"}
# Official Qwen4 reasoning_effort values from the GGUF chat template:
# off, low, high, xhigh.  The adapter maps the named levels to token caps.
THINK_LEVELS = {
    "low": 256,
    "high": 4096,
    "xhigh": 8192,
}
ANTHROPIC_BILLING_MARKER = "x-anthropic-billing-header:"


def normalize_harness_model_identity(text: str, model_id: str) -> str:
    """Canonicalize per-alias model identity lines in agent system prompts.

    Agent harnesses such as OpenCode inject the selected model alias into their
    system prompt (for example ``- Name: ... (think high)`` and
    ``- Model ID: ...-think-high``). Switching between API aliases would then
    change tokens near the start of the system prompt and miss the shared
    prompt-prefix cache. Replace just those identity lines with stable values;
    reasoning behavior is controlled by ``no_think``/``think_budget`` passed to
    the CLI, not by the alias text in the harness prompt.
    """
    if not isinstance(text, str) or ("# Your Model" not in text and "Model ID:" not in text):
        return text
    out: list[str] = []
    in_model_section = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped == "# Your Model":
            in_model_section = True
            out.append(line)
            continue
        if in_model_section and (line.startswith("# ") or line.startswith("## ")):
            in_model_section = False
        if in_model_section:
            if stripped.startswith("- Name:"):
                indent = line[: len(line) - len(line.lstrip())]
                eol = "\n" if line.endswith("\n") else ""
                out.append(f"{indent}- Name: Qwen4 35B-A3B (local){eol}")
                continue
            if stripped.startswith("- Model ID:"):
                indent = line[: len(line) - len(line.lstrip())]
                eol = "\n" if line.endswith("\n") else ""
                out.append(f"{indent}- Model ID: {model_id}{eol}")
                continue
        out.append(line)
    return "".join(out)


def normalize_anthropic_billing_header(text: str) -> str:
    """Drop Claude Code's volatile attribution header from a system prompt.

    The header is a leading chain of ``key=value;`` pairs. It changes per
    request/conversation and would otherwise invalidate the system/tools prefix
    cache. Everything after the last header pair is preserved.
    """
    if not isinstance(text, str) or not text.startswith(ANTHROPIC_BILLING_MARKER):
        return text
    n = len(text)
    pos = len(ANTHROPIC_BILLING_MARKER)
    cut = None
    pairs = 0
    while pos < n and pairs < 24:
        p = pos
        while p < n and text[p] in " \t":
            p += 1
        semi = text.find(";", p)
        nl = text.find("\n", p)
        if semi < 0 or (nl >= 0 and nl < semi):
            break
        pair = text[p:semi].strip()
        if "=" not in pair or any(ch in pair for ch in "\r\n\t "):
            break
        key = pair.split("=", 1)[0]
        if not key or not all(ch.isalnum() or ch in "_.-" for ch in key):
            break
        pairs += 1
        cut = semi + 1
        pos = cut
    if cut is None:
        return text
    return text[cut:].lstrip(" \t\r\n")


def anthropic_content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        typ = block.get("type")
        if typ == "text":
            parts.append(str(block.get("text", "")))
        elif typ == "tool_use":
            try:
                inp = json.dumps(block.get("input", {}), ensure_ascii=False)
            except Exception:
                inp = str(block.get("input", {}))
            parts.append(f"[tool_use {block.get('name', '')}: {inp}]")
        elif typ == "tool_result":
            c = block.get("content", "")
            if isinstance(c, list):
                c = " ".join(
                    str(x.get("text", "")) if isinstance(x, dict) else str(x)
                    for x in c
                )
            parts.append(f"[tool_result: {c}]")
        elif typ in ("thinking", "redacted_thinking"):
            continue
        else:
            txt = block.get("text")
            if isinstance(txt, str) and txt:
                parts.append(txt)
    return "\n".join(p for p in parts if p)


def _trace_write(record: dict[str, Any]) -> None:
    path = os.environ.get("N100_API_TRACE_FILE", "")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


class ModelError(RuntimeError):
    def __init__(self, message: str, status: int = 400, code: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.code = code


class ClientDisconnected(Exception):
    """Raised when an HTTP client disconnects before its inference starts."""


class ClientDisconnectWatcher:
    """Watch an HTTP client socket and signal cancellation when it disconnects."""

    def __init__(
        self,
        sock: socket.socket,
        cancel_event: threading.Event,
        poll_interval: float = 0.25,
    ):
        self.sock = sock
        self.cancel_event = cancel_event
        self.poll_interval = poll_interval
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def __enter__(self) -> "ClientDisconnectWatcher":
        self.thread = threading.Thread(
            target=self._run,
            name="client-disconnect-watcher",
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop_event.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)
        return False

    def _run(self) -> None:
        while not self.stop_event.wait(self.poll_interval):
            if self.cancel_event.is_set():
                return
            try:
                readable, _, exceptional = select.select([self.sock], [], [self.sock], 0)
            except (OSError, ValueError):
                self._trigger()
                return
            if not readable and not exceptional:
                continue
            try:
                data = self.sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            except BlockingIOError:
                continue
            except (ConnectionResetError, BrokenPipeError, OSError):
                self._trigger()
                return
            if data == b"":
                self._trigger()
                return

    def _trigger(self) -> None:
        if not self.cancel_event.is_set():
            self.cancel_event.set()


class TurboControlClient:
    """Best-effort client for the host Intel Turbo Boost controller.

    The controller runs on the Proxmox host and is reachable through a Unix
    socket inside the existing /models bind mount.  Every inference acquires a
    lease, renews it with heartbeats while running, and releases it when done.
    If the controller is temporarily unavailable the inference still proceeds.
    """

    DEFAULT_SOCKET = "/models/.turbo-boost/control.sock"

    def __init__(
        self,
        socket_path: Optional[str] = None,
        heartbeat_interval: float = 20.0,
        request_timeout: float = 2.0,
    ):
        self.socket_path = socket_path or os.environ.get(
            "TURBO_CONTROL_SOCKET", self.DEFAULT_SOCKET
        )
        try:
            self.heartbeat_interval = max(
                1.0,
                float(os.environ.get("TURBO_HEARTBEAT_INTERVAL", str(heartbeat_interval))),
            )
        except (TypeError, ValueError):
            self.heartbeat_interval = heartbeat_interval
        try:
            self.request_timeout = max(
                0.2,
                float(os.environ.get("TURBO_REQUEST_TIMEOUT", str(request_timeout))),
            )
        except (TypeError, ValueError):
            self.request_timeout = request_timeout
        self._leases_lock = threading.Lock()
        self._leases: set[str] = set()
        self._warned = False

    def _request(self, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.request_timeout)
                sock.connect(self.socket_path)
                sock.sendall(
                    (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
                )
                data = b""
                while b"\n" not in data and len(data) < 65536:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    data += chunk
            if not data:
                raise RuntimeError("empty response")
            response = json.loads(data.split(b"\n", 1)[0].decode("utf-8"))
            if not isinstance(response, dict) or not response.get("ok", False):
                error = response.get("error", "controller error") if isinstance(response, dict) else "bad response"
                raise RuntimeError(str(error))
            self._warned = False
            return response
        except Exception as exc:
            if not self._warned:
                print(
                    f"[turbo-control] warning: {payload.get('cmd')} failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                self._warned = True
            return None

    def lease(self, reason: str = "inference") -> "TurboLease":
        return TurboLease(self, reason)

    def close(self) -> None:
        with self._leases_lock:
            lease_ids = list(self._leases)
        for lease_id in lease_ids:
            self._request({"cmd": "end", "lease": lease_id, "reason": "server-shutdown"})
            with self._leases_lock:
                self._leases.discard(lease_id)


class TurboLease:
    """Context manager representing one active inference lease."""

    def __init__(self, client: TurboControlClient, reason: str):
        self.client = client
        self.reason = reason
        self.lease_id = uuid.uuid4().hex
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def __enter__(self) -> "TurboLease":
        with self.client._leases_lock:
            self.client._leases.add(self.lease_id)
        self.client._request(
            {"cmd": "start", "lease": self.lease_id, "reason": self.reason}
        )
        self.thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"turbo-hb-{self.lease_id[:8]}",
            daemon=True,
        )
        self.thread.start()
        return self

    def _heartbeat_loop(self) -> None:
        while not self.stop_event.wait(self.client.heartbeat_interval):
            self.client._request(
                {"cmd": "heartbeat", "lease": self.lease_id, "reason": self.reason}
            )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop_event.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=self.client.request_timeout + 1.0)
        self.client._request(
            {"cmd": "end", "lease": self.lease_id, "reason": self.reason}
        )
        with self.client._leases_lock:
            self.client._leases.discard(self.lease_id)
        return False


class ThinkSplitter:
    """Split CLI token text into reasoning_content and final content."""

    def __init__(self, thinking: bool):
        self.thinking = bool(thinking)
        self.buf = ""
        self.started = False

    def feed(self, text: str, emit: Callable[[str, str], None]) -> None:
        if not text:
            return
        if not self.thinking:
            emit("content", text)
            return
        self.buf += text
        if not self.started:
            if self.buf.startswith(THINK_OPEN):
                self.buf = self.buf[len(THINK_OPEN):]
            self.started = True
        while self.thinking:
            idx = self.buf.find(THINK_CLOSE)
            if idx >= 0:
                if idx > 0:
                    emit("reasoning", self.buf[:idx])
                rest = self.buf[idx + len(THINK_CLOSE):]
                self.thinking = False
                self.buf = ""
                rest = rest.lstrip("\r\n")
                if rest:
                    emit("content", rest)
                break
            keep = len(THINK_CLOSE) - 1
            if len(self.buf) > keep:
                emit("reasoning", self.buf[:-keep])
                self.buf = self.buf[-keep:]
            break

    def finish(self, emit: Callable[[str, str], None]) -> None:
        if self.buf:
            emit("reasoning" if self.thinking else "content", self.buf)
            self.buf = ""


TOOL_OPEN = chr(60) + "tool_call" + chr(62)
TOOL_CLOSE = chr(60) + "/tool_call" + chr(62)
FUNC_CALLS_OPEN = chr(60) + "function_calls" + chr(62)
FUNC_CALLS_CLOSE = chr(60) + "/function_calls" + chr(62)


def _parse_tool_value(val: str) -> Any:
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    if val.strip() == "":
        return ""
    try:
        j = json.loads(val.strip())
        if isinstance(j, (dict, list, int, float, bool, str)) or j is None:
            return j
    except Exception:
        pass
    return val


def parse_tool_call_block(raw: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse Qwen4 XML, JSON or Claude-style <function_calls> tool calls."""
    if not isinstance(raw, str):
        return []
    text = raw.strip()
    calls: list[tuple[str, dict[str, Any]]] = []

    # Claude/Anthropic-style XML that some checkpoints also emit:
    # <function_calls><invoke name="x"><parameter name="a">v</parameter></invoke></function_calls>
    if text.startswith(FUNC_CALLS_OPEN):
        for im in re.finditer(r"<invoke\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</invoke>", text, re.S):
            name = im.group(1).strip()
            body = im.group(2)
            args: dict[str, Any] = {}
            for pm in re.finditer(r"<parameter\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</parameter>", body, re.S):
                args[pm.group(1).strip()] = _parse_tool_value(pm.group(2))
            if name:
                calls.append((name, args))
        if calls:
            return calls

    inner = text
    if inner.startswith(TOOL_OPEN):
        inner = inner[len(TOOL_OPEN):]
    if inner.endswith(TOOL_CLOSE):
        inner = inner[:-len(TOOL_CLOSE)]
    inner = inner.strip()

    m = re.search(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", inner, re.S)
    if m:
        name = m.group(1).strip()
        body = m.group(2)
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            args[pm.group(1).strip()] = _parse_tool_value(pm.group(2))
        if name:
            return [(name, args)]

    # Bare <invoke> fallback
    if inner.startswith("<invoke"):
        for im in re.finditer(r"<invoke\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</invoke>", inner, re.S):
            name = im.group(1).strip()
            args = {}
            for pm in re.finditer(r"<parameter\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</parameter>", im.group(2), re.S):
                args[pm.group(1).strip()] = _parse_tool_value(pm.group(2))
            if name:
                calls.append((name, args))
        if calls:
            return calls

    # JSON fallback (Qwen3-style <tool_call>{"name":...}</tool_call>)
    try:
        obj = json.loads(inner)
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("function") or obj.get("tool")
            args = obj.get("arguments")
            if args is None:
                args = obj.get("parameters")
            if args is None:
                args = obj.get("input", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            if isinstance(name, str) and name and isinstance(args, dict):
                return [(name, args)]
    except Exception:
        pass
    return []


class ToolCallSplitter:
    """Separate normal text from tool-call blocks."""

    def __init__(self):
        self.in_tool = False
        self.open_tag = ""
        self.close_tag = ""
        self.buf = ""

    def _find_open(self) -> tuple[int, str, str]:
        best = -1
        tag = ""
        close = ""
        for op, cl in ((TOOL_OPEN, TOOL_CLOSE), (FUNC_CALLS_OPEN, FUNC_CALLS_CLOSE)):
            idx = self.buf.find(op)
            if idx >= 0 and (best < 0 or idx < best):
                best = idx
                tag = op
                close = cl
        return best, tag, close

    def feed(self, text: str, emit_content: Callable[[str], None], emit_tool: Callable[[str], None]) -> None:
        if not text:
            return
        self.buf += text
        while self.buf:
            if not self.in_tool:
                idx, op, cl = self._find_open()
                if idx >= 0:
                    if idx > 0:
                        emit_content(self.buf[:idx])
                    self.buf = self.buf[idx + len(op):]
                    self.in_tool = True
                    self.open_tag = op
                    self.close_tag = cl
                    continue
                keep = max(len(TOOL_OPEN), len(FUNC_CALLS_OPEN)) - 1
                if len(self.buf) > keep:
                    emit_content(self.buf[:-keep])
                    self.buf = self.buf[-keep:]
                break
            idx = self.buf.find(self.close_tag)
            if idx >= 0:
                body = self.buf[:idx]
                self.buf = self.buf[idx + len(self.close_tag):]
                open_tag = self.open_tag
                close_tag = self.close_tag
                self.in_tool = False
                self.open_tag = ""
                self.close_tag = ""
                emit_tool(open_tag + body + close_tag)
                continue
            break

    def finish(self, emit_content: Callable[[str], None], emit_tool: Callable[[str], None]) -> None:
        if not self.buf:
            return
        if self.in_tool:
            raw = self.open_tag + self.buf
            if parse_tool_call_block(raw):
                emit_tool(raw)
            else:
                emit_content(raw)
        else:
            emit_content(self.buf)
        self.buf = ""
        self.in_tool = False
        self.open_tag = ""
        self.close_tag = ""


def _collect_schema_types(schema: Any) -> set[str]:
    types: set[str] = set()
    if isinstance(schema, dict):
        value = schema.get("type")
        if isinstance(value, str):
            types.add(value)
        elif isinstance(value, list):
            types.update(item for item in value if isinstance(item, str))
        for key in ("anyOf", "oneOf", "allOf"):
            alternatives = schema.get(key)
            if isinstance(alternatives, list):
                for alternative in alternatives:
                    types.update(_collect_schema_types(alternative))
    return types


def _repair_value_against_schema(value: Any, schema: Any) -> Any:
    """Coerce common model argument glitches for a JSON-schema property.

    Small local models occasionally stringify nested arrays/objects or emit
    booleans/numbers as strings.  Unwrapping those only when the tool schema
    expects a collection/scalar keeps normal string fields untouched.
    """
    types = _collect_schema_types(schema)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            if stripped.startswith("[") and "array" in types:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        value = parsed
                except Exception:
                    pass
            elif stripped.startswith("{") and "object" in types:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        value = parsed
                except Exception:
                    pass
            elif "boolean" in types and stripped.lower() in ("true", "false"):
                value = stripped.lower() == "true"
            elif "integer" in types and re.fullmatch(r"[+-]?\d+", stripped):
                try:
                    value = int(stripped)
                except Exception:
                    pass
            elif "number" in types and re.fullmatch(
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", stripped
            ):
                try:
                    value = float(stripped)
                except Exception:
                    pass
    if isinstance(value, list) and isinstance(schema, dict):
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            for key in ("anyOf", "oneOf"):
                for alt in schema.get(key) or []:
                    if isinstance(alt, dict) and isinstance(alt.get("items"), dict):
                        item_schema = alt["items"]
                        break
                if isinstance(item_schema, dict):
                    break
        if isinstance(item_schema, dict):
            value = [_repair_value_against_schema(item, item_schema) for item in value]
    elif isinstance(value, dict) and isinstance(schema, dict):
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            for key in ("anyOf", "oneOf"):
                for alt in schema.get(key) or []:
                    if isinstance(alt, dict) and isinstance(alt.get("properties"), dict):
                        properties = alt["properties"]
                        break
                if isinstance(properties, dict):
                    break
        if isinstance(properties, dict):
            value = {
                k: _repair_value_against_schema(v, properties.get(k)) if k in properties else v
                for k, v in value.items()
            }
    return value


def _split_embedded_parameters(args: dict[str, Any], allowed: set[str]) -> None:
    """Recover `<parameter=name>` blocks accidentally embedded in a value.

    Example: when the model omits `</parameter>` after a title and writes
    `Landing Page</title>\\n<parameter=open>\\ntrue`, the XML parser sees one
    oversized title value.  Split those trailing tags into real arguments and
    strip an orphan closing tag left in the preceding text.
    """
    for key, raw in list(args.items()):
        if not isinstance(raw, str):
            continue
        matches = list(
            re.finditer(r"(?:^|\r?\n)[ \t]*<parameter=([^>\n]+)>[ \t]*(?:\r?\n)?", raw)
        )
        if not matches:
            continue
        if not any(
            m.group(1).strip() in allowed and m.group(1).strip() != key and m.group(1).strip() not in args
            for m in matches
        ):
            continue
        first = matches[0]
        prefix = raw[: first.start()].rstrip("\r\n \t")
        closing = re.search(r"</([A-Za-z][A-Za-z0-9:-]*)>\s*$", prefix)
        if closing:
            tag = closing.group(1).lower()
            if f"<{tag}" not in prefix.lower():
                prefix = prefix[: closing.start()].rstrip()
        args[key] = prefix
        for idx, match in enumerate(matches):
            param = match.group(1).strip()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            param_value = raw[match.end():end].strip()
            if param_value.endswith("</parameter>"):
                param_value = param_value[: -len("</parameter>")].rstrip()
            if param in allowed and param_value:
                args.setdefault(param, _parse_tool_value(param_value))


def repair_tool_arguments(
    name: str,
    args: dict[str, Any],
    allowed: set[str],
    schema: Any = None,
) -> dict[str, Any]:
    args = dict(args) if isinstance(args, dict) else {}
    if allowed:
        _split_embedded_parameters(args, allowed)
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        properties = {}
    repaired: dict[str, Any] = {}
    for key, value in args.items():
        if allowed and key not in allowed:
            continue
        repaired[key] = _repair_value_against_schema(value, properties.get(key)) if key in properties else value

    # Qwen4-35B-A3B sometimes omits manage_artifact.method, stringifies
    # operations and drops operation "op".  Infer the obvious intent and
    # normalize each operation so Open WebUI receives the documented shape.
    if name == "manage_artifact":
        operations = repaired.get("operations")
        if isinstance(operations, str):
            try:
                parsed = json.loads(operations)
                if isinstance(parsed, (list, dict)):
                    operations = parsed
            except Exception:
                pass
        if isinstance(operations, dict):
            operations = [operations]
        if isinstance(operations, list):
            normalized_ops: list[Any] = []
            for item in operations:
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except Exception:
                        pass
                if isinstance(item, dict):
                    item = dict(item)
                    if "op" not in item and ("content" in item or "source" in item):
                        item["op"] = "put"
                normalized_ops.append(item)
            repaired["operations"] = normalized_ops
        if not repaired.get("method"):
            if repaired.get("id"):
                repaired["method"] = (
                    "update"
                    if any(k in repaired for k in ("operations", "title", "tools", "state"))
                    else "view"
                )
            elif repaired.get("title") or repaired.get("operations"):
                repaired["method"] = "create"
    return repaired


class OpenAIAdapter:
    def _build_model_aliases(self) -> dict[str, Optional[int]]:
        return {
            self.model_id: (None if self.default_no_think else self.default_think_budget),
            self.model_id + "-think-off": None,
            self.model_id + "-think-low": THINK_LEVELS["low"],
            self.model_id + "-think-high": THINK_LEVELS["high"],
            self.model_id + "-think-xhigh": THINK_LEVELS["xhigh"],
        }

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.model_id = args.model_id
        self.default_max_tokens = max(1, args.default_max_tokens)
        self.default_temperature = args.default_temperature
        self.think_temperature = getattr(args, "think_temperature", 0.45)
        self.default_no_think = not args.think
        self.default_think_budget = max(0, min(8192, int(getattr(args, "think_budget", 512))))
        self.no_think = self.default_no_think
        self.model_aliases = self._build_model_aliases()
        self.system_prompt = args.system_prompt
        self.max_seq = max(2, args.max_seq)
        self.request_lock = threading.Lock()
        self._owner_lock = threading.Lock()
        self._generation_owner: Optional[object] = None
        self.turbo_client = TurboControlClient()
        self.active_messages: Optional[list[dict[str, Any]]] = None
        self.active_tools_key = ""
        self.active_no_think = self.default_no_think
        self.active_effort = self._qwen_effort(self.default_no_think, self.default_think_budget)
        self.active_prompt_tokens = 0
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_info: dict[str, Any] = {}

        cmd = [
            args.cli,
            args.model,
            "--engram", args.engram,
            "--cache", args.cache,
            "--json-chat",
            "--threads", str(args.threads),
            "--max-seq", str(self.max_seq),
        ]
        if self.default_no_think:
            cmd.append("--no-think")
        else:
            cmd += ["--think-budget", str(self.default_think_budget)]
        if args.hot_experts is not None:
            cmd += ["--hot-experts", str(args.hot_experts)]
        if args.no_suffix:
            cmd.append("--no-suffix")
        if args.no_fr_spec:
            cmd.append("--no-fr-spec")
        if args.moe_spec_budget is not None:
            cmd += ["--moe-spec-budget", str(max(0, args.moe_spec_budget))]
        if args.no_mtp:
            cmd.append("--no-mtp")
        if args.no_igpu:
            cmd.append("--no-igpu")
        # The CLI's interactive defaults (repeat 1.10 / presence 0.50) are too
        # aggressive for API chat quality; upstream's launcher uses 1.05 / 0.0.
        cmd += [
            "--repeat-penalty", f"{args.repeat_penalty:.4f}",
            "--presence-penalty", f"{args.presence_penalty:.4f}",
        ]
        if args.cli_arg:
            cmd.extend(args.cli_arg)

        print("[openai-server] starting: " + " ".join(cmd), file=sys.stderr, flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # let model logs go to the server terminal
            text=True,
            encoding="utf-8",
            # The CLI streams raw BPE byte pieces; a token can be only one
            # byte of a multi-byte UTF-8 character. surrogateescape keeps those
            # bytes intact so _read_until can reassemble valid UTF-8 text.
            errors="surrogateescape",
            bufsize=1,
        )
        self._wait_ready()

    def _wait_ready(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        deadline = time.monotonic() + max(5, self.args.startup_timeout)
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"CLI exited during startup (rc={rc})")
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                print(f"[openai-server] cli stdout: {line}", file=sys.stderr, flush=True)
                continue
            if ev.get("type") == "ready":
                self.ready_info = ev
                print(
                    "[openai-server] model ready: "
                    f"rss={ev.get('rss_mib')} MiB, mtp={ev.get('mtp')}, "
                    f"igpu={ev.get('igpu')}",
                    file=sys.stderr, flush=True,
                )
                return
        raise RuntimeError("Timed out waiting for CLI ready event")

    def _write_line(self, line: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise ModelError("model process not running", 503)
        if self.proc.poll() is not None:
            raise ModelError("model process exited", 503)
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, want_types: set[str], on_token: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdout is not None
        utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                self.active_messages = None
                raise ModelError(f"model process exited unexpectedly (rc={rc})", 503)
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                print(f"[openai-server] unexpected cli stdout: {line}", file=sys.stderr, flush=True)
                continue
            typ = ev.get("type")
            if typ == "tok":
                if on_token is not None:
                    piece = ev.get("text", "")
                    if isinstance(piece, str):
                        try:
                            raw_bytes = piece.encode("utf-8", "surrogateescape")
                        except UnicodeEncodeError:
                            raw_bytes = piece.encode("utf-8", "replace")
                        text = utf8_decoder.decode(raw_bytes, final=False)
                        if text:
                            on_token(text)
                continue
            if typ in want_types:
                if on_token is not None:
                    tail = utf8_decoder.decode(b"", final=True)
                    if tail:
                        on_token(tail)
                return ev
            if typ in ("ready", "prefill", "reset_ok", "set_ok", "state_saved", "state_loaded"):
                continue
            if typ == "error":
                self.active_messages = None
                err = str(ev.get("error", "model error"))
                if err.startswith("context_length_exceeded"):
                    raise ModelError(err, 400, "context_length_exceeded")
                raise ModelError(err, 500)

    @staticmethod
    def _escape_msg(text: str) -> str:
        return (
            text.replace("\\", "\\\\")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
            .replace('"', '\\"')
        )

    @staticmethod
    def _canonical_json_args(args: Any) -> str:
        obj = args
        if isinstance(args, str):
            try:
                obj = json.loads(args)
            except Exception:
                return args.strip()
        if not isinstance(obj, (dict, list)):
            try:
                return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            except Exception:
                return str(obj)
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _normalize_tool_call(self, tc: Any) -> Optional[dict[str, Any]]:
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            return None
        raw_args = fn.get("arguments", tc.get("arguments", {}))
        return {
            "id": str(tc.get("id") or ""),
            "type": "function",
            "function": {
                "name": name,
                "arguments": self._canonical_json_args(raw_args),
            },
        }

    def _normalize_tools(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            if not name:
                continue
            params = fn.get("parameters")
            if params is None:
                params = fn.get("input_schema")
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            f: dict[str, Any] = {"name": str(name)}
            desc = fn.get("description")
            if desc:
                f["description"] = str(desc)
            f["parameters"] = params
            out.append({"type": "function", "function": f})
        return out

    @staticmethod
    def _tools_key(tools: list[dict[str, Any]]) -> str:
        return json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _normalize_messages(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list) or not raw:
            raise ModelError("messages must be a non-empty array", 400)
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ModelError(f"messages[{idx}] must be an object", 400)
            role = str(item.get("role", "")).strip().lower()
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                raise ModelError(f"unsupported message role: {role!r}", 400)
            content = item.get("content", "")
            if content is None:
                content = ""
            if isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, str):
                        parts.append(part)
                    elif isinstance(part, dict) and part.get("type") == "text":
                        parts.append(str(part.get("text", "")))
                    elif isinstance(part, dict) and part.get("type") in ("image_url", "input_audio", "image"):
                        raise ModelError("multimodal message content is not supported", 400)
                    else:
                        raise ModelError("unsupported content part in message", 400)
                content = "".join(parts)
            elif not isinstance(content, str):
                content = str(content)
            if role == "system":
                content = normalize_anthropic_billing_header(content)
                content = normalize_harness_model_identity(content, self.model_id)
            msg: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant":
                raw_tcs = item.get("tool_calls")
                if isinstance(raw_tcs, list):
                    tcs = [self._normalize_tool_call(tc) for tc in raw_tcs]
                    tcs = [tc for tc in tcs if tc is not None]
                    if tcs:
                        msg["tool_calls"] = tcs
            elif role == "tool":
                cid = item.get("tool_call_id")
                if cid is not None:
                    msg["tool_call_id"] = str(cid)
            out.append(msg)
        if not any(m["role"] == "system" for m in out) and self.system_prompt:
            out.insert(0, {"role": "system", "content": self.system_prompt})
        return out

    def anthropic_to_internal(self, raw_body: dict[str, Any]) -> dict[str, Any]:
        """Convert an Anthropic /v1/messages body into the internal chat body."""
        messages: list[dict[str, Any]] = []
        system = raw_body.get("system")
        sys_text = ""
        if isinstance(system, str):
            sys_text = system
        elif isinstance(system, list):
            parts: list[str] = []
            for block in system:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            sys_text = "\n\n".join(p for p in parts if p)
        sys_text = normalize_anthropic_billing_header(sys_text)
        sys_text = normalize_harness_model_identity(sys_text, self.model_id)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

        raw_msgs = raw_body.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ModelError("messages must be a non-empty array", 400)
        for idx, item in enumerate(raw_msgs):
            if not isinstance(item, dict):
                raise ModelError(f"messages[{idx}] must be an object", 400)
            role = str(item.get("role", "")).strip().lower()
            if role not in ("user", "assistant"):
                raise ModelError(f"unsupported Anthropic message role: {role!r}", 400)
            content = item.get("content", "")
            if role == "assistant":
                text_parts: list[str] = []
                tcs: list[dict[str, Any]] = []
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, str):
                            text_parts.append(block)
                            continue
                        if not isinstance(block, dict):
                            continue
                        typ = block.get("type")
                        if typ == "text":
                            text_parts.append(str(block.get("text", "")))
                        elif typ == "tool_use":
                            tcs.append({
                                "id": str(block.get("id") or ""),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name", "")),
                                    "arguments": self._canonical_json_args(block.get("input", {})),
                                },
                            })
                msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
                if tcs:
                    msg["tool_calls"] = tcs
                messages.append(msg)
            else:  # user: may contain tool_result blocks and text blocks
                if isinstance(content, str):
                    messages.append({"role": "user", "content": content})
                    continue
                tool_msgs: list[dict[str, Any]] = []
                text_parts = []
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, str):
                            text_parts.append(block)
                            continue
                        if not isinstance(block, dict):
                            continue
                        typ = block.get("type")
                        if typ == "text":
                            text_parts.append(str(block.get("text", "")))
                        elif typ == "tool_result":
                            c = block.get("content", "")
                            if isinstance(c, list):
                                c = "\n".join(
                                    str(x.get("text", "")) if isinstance(x, dict) else str(x)
                                    for x in c
                                )
                            tool_msgs.append({
                                "role": "tool",
                                "content": str(c),
                                "tool_call_id": str(block.get("tool_use_id") or block.get("tool_call_id") or ""),
                            })
                messages.extend(tool_msgs)
                text = "\n".join(p for p in text_parts if p)
                if text or not tool_msgs:
                    messages.append({"role": "user", "content": text})

        internal: dict[str, Any] = {
            "model": str(raw_body.get("model") or self.model_id),
            "messages": messages,
            "temperature": raw_body.get("temperature", self.default_temperature),
            "stream": False,
        }
        if raw_body.get("max_tokens") is not None:
            internal["max_tokens"] = raw_body.get("max_tokens")
        stops = raw_body.get("stop_sequences")
        if stops is not None:
            internal["stop"] = stops
        if raw_body.get("tools"):
            internal["tools"] = raw_body.get("tools")
        thinking = raw_body.get("thinking")
        if isinstance(thinking, dict):
            ttyp = str(thinking.get("type", "")).lower()
            if ttyp == "enabled":
                budget = thinking.get("budget_tokens")
                if isinstance(budget, (int, float)) and budget > 0:
                    internal["reasoning_effort"] = str(min(8192, int(budget)))
                else:
                    internal["reasoning_effort"] = "high"
            elif ttyp in ("disabled", "off"):
                internal["reasoning_effort"] = "off"
        return internal

    @staticmethod
    def _looks_like_loop(text: str) -> bool:
        """Detect runaway repetition without flagging normal repeated code/HTML."""
        if len(text) < 2048:
            return False
        lines = [raw.strip() for raw in text.splitlines() if len(raw.strip()) >= 12]
        if len(lines) < 12:
            return False
        counts: dict[str, int] = {}
        for line in lines:
            counts[line] = counts.get(line, 0) + 1
        total_chars = sum(len(line) for line in lines)
        for line, count in counts.items():
            # Valid HTML/JS can repeat a line several times; only treat it as a
            # loop when one long line accounts for a large share of the reply.
            if count >= 6 and len(line) * count >= total_chars * 0.30:
                return True
        tail = text[-6000:]
        for size in (160, 320):
            if len(tail) >= size * 4:
                chunk = tail[-size:]
                if tail.count(chunk) >= 4:
                    return True
        return False

    def _abort_generation(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGUSR1)
            except Exception:
                pass

    def _resolve_thinking(self, body: dict[str, Any], req_model: str) -> tuple[bool, int]:
        no_think = self.default_no_think
        budget = self.default_think_budget
        if req_model in self.model_aliases:
            alias_budget = self.model_aliases[req_model]
            if alias_budget is None:
                no_think = True
            else:
                no_think = False
                budget = int(alias_budget)
        elif req_model.startswith(self.model_id + "-think-"):
            raise ModelError(
                f"unknown thinking model alias {req_model!r}; use "
                f"{self.model_id}-think-off, -think-low, -think-high or -think-xhigh",
                400,
            )
        effort = body.get("reasoning_effort")
        if effort is not None:
            key = str(effort).strip().lower()
            if key in ("", "default", "auto"):
                pass
            elif key in THINK_OFF_LEVELS:
                no_think = True
            elif key in THINK_LEVELS:
                no_think = False
                budget = THINK_LEVELS[key]
            elif key.isdigit():
                no_think = False
                budget = max(0, min(8192, int(key)))
            else:
                raise ModelError(
                    f"unsupported reasoning_effort {effort!r}; use off, low, high or xhigh",
                    400,
                )
        return no_think, max(0, min(8192, int(budget)))

    @staticmethod
    def _qwen_effort(no_think: bool, think_budget: int) -> str:
        if no_think:
            return "off"
        if think_budget <= 256:
            return "low"
        if think_budget >= 8192:
            return "xhigh"
        return "high"

    def _build_chatml(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        no_think: bool,
        think_budget: int,
    ) -> str:
        effort = self._qwen_effort(no_think, think_budget)
        out = ""
        if tools:
            out = (
                "<|im_start|>system\n"
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n"
            )
            for tool in tools:
                out += json.dumps(tool, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            out += (
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n"
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
                "<|im_end|>\n"
            )
        # Emit the effort preamble as the final system block, just before the
        # first user turn. The shared tools/harness prefix stays token-identical
        # across model aliases and thinking levels; only the short effort block
        # differs, so the prompt cache can reuse the common prefix (and learn an
        # anchor right before this block on the first alias switch).
        effort_block = (
            "<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n"
        )
        effort_inserted = False
        for msg in messages:
            role = msg["role"]
            if not effort_inserted and role != "system":
                out += effort_block
                effort_inserted = True
            content = msg.get("content", "")
            if role in ("system", "user"):
                out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
            elif role == "assistant":
                reasoning = msg.get("reasoning_content", "")
                if not isinstance(reasoning, str):
                    reasoning = ""
                content_text = content.strip() if isinstance(content, str) else ""
                out += "<|im_start|>assistant\n"
                # Compact empty think block matches the model's training examples;
                # padded newlines make no-think requests leak planning text.
                if effort == "off" and not reasoning:
                    out += "<think></think>"
                else:
                    out += "<think>" + reasoning + "</think>"
                out += content_text
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    out += f"<tool_call>\n<function={name}>\n"
                    for k, v in args.items():
                        if isinstance(v, str):
                            val = v
                        else:
                            try:
                                val = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                            except Exception:
                                val = str(v)
                        out += f"<parameter={k}>\n{val}\n</parameter>\n"
                    out += "</function>\n</tool_call>"
                out += "<|im_end|>\n"
            elif role == "tool":
                out += f"<|im_start|>tool\n{content}\n<|im_end|>\n"
        if not effort_inserted:
            out += effort_block
        return out

    def _run_full_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        no_think: bool,
        think_budget: int,
        on_token: Optional[Callable[[str], None]],
    ) -> dict[str, Any]:
        prompt = self._build_chatml(messages, tools, no_think, think_budget)
        b64 = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
        nt = 1 if no_think else 0
        self._write_line(f"REQ_B64 {max_tokens} {temperature:.6f} {nt} {b64} {int(think_budget)}")
        done = self._read_until({"done"}, on_token=on_token)
        self.active_prompt_tokens = int(done.get("prompt_tokens", 0))
        return done

    def _run_continuation(
        self,
        suffix: str,
        max_tokens: int,
        temperature: float,
        no_think: bool,
        think_budget: int,
        on_token: Optional[Callable[[str], None]],
    ) -> dict[str, Any]:
        b64 = base64.b64encode(suffix.encode("utf-8")).decode("ascii")
        nt = 1 if no_think else 0
        self._write_line(f"CONT_B64 {max_tokens} {temperature:.6f} {nt} {b64} {int(think_budget)}")
        return self._read_until({"done"}, on_token=on_token)

    @contextlib.contextmanager
    def _inference_slot(
        self,
        owner_token: Optional[object],
        cancel_event: Optional[threading.Event] = None,
    ):
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ClientDisconnected("client disconnected while waiting for inference slot")
            if self.request_lock.acquire(timeout=0.2):
                break
        with self._owner_lock:
            self._generation_owner = owner_token
        try:
            yield
        finally:
            with self._owner_lock:
                if self._generation_owner is owner_token:
                    self._generation_owner = None
            self.request_lock.release()

    def chat_completion(
        self,
        body: dict[str, Any],
        on_delta: Optional[Callable[[str, Any], None]],
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[str, dict[str, Any], list[str]]:
        owner_token = object()
        monitor_stop = threading.Event()
        monitor: Optional[threading.Thread] = None
        if cancel_event is not None:
            def watch_cancel() -> None:
                while not monitor_stop.is_set():
                    if cancel_event.wait(0.1):
                        if monitor_stop.is_set():
                            return
                        with self._owner_lock:
                            is_owner = self._generation_owner is owner_token
                        if is_owner:
                            print(
                                "[openai-server] client disconnected; aborting generation",
                                file=sys.stderr,
                                flush=True,
                            )
                            self._abort_generation()
                        return

            monitor = threading.Thread(
                target=watch_cancel,
                name="client-cancel-monitor",
                daemon=True,
            )
            monitor.start()
        try:
            # Acquire the host Turbo Boost lease before waiting on the serialized
            # inference lock so queued requests also keep Turbo enabled.
            with self.turbo_client.lease("inference"):
                return self._chat_completion(body, on_delta, cancel_event, owner_token)
        finally:
            monitor_stop.set()
            if monitor is not None:
                monitor.join(timeout=1.0)

    def _chat_completion(
        self,
        body: dict[str, Any],
        on_delta: Optional[Callable[[str, Any], None]],
        cancel_event: Optional[threading.Event] = None,
        owner_token: Optional[object] = None,
    ) -> tuple[str, dict[str, Any], list[str]]:
        with self._inference_slot(owner_token, cancel_event):
            if cancel_event is not None and cancel_event.is_set():
                raise ClientDisconnected("client disconnected before inference started")
            messages = self._normalize_messages(body.get("messages"))
            tools = self._normalize_tools(body.get("tools"))
            tools_key = self._tools_key(tools)
            req_model = str(body.get("model") or self.model_id)
            no_think, think_budget = self._resolve_thinking(body, req_model)
            effort = self._qwen_effort(no_think, think_budget)

            _trace_write({
                "event": "request",
                "ts": time.time(),
                "model": req_model,
                "stream": bool(body.get("stream", False)),
                "max_tokens": int(body.get("max_completion_tokens") or body.get("max_tokens") or self.default_max_tokens),
                "temperature": body.get("temperature"),
                "reasoning_effort": body.get("reasoning_effort"),
                "no_think": no_think,
                "think_budget": think_budget,
                "tools": [str(t.get("function", {}).get("name", "")) for t in tools],
                "messages": [
                    {
                        "role": m.get("role"),
                        "len": len(str(m.get("content", ""))),
                        "head": str(m.get("content", ""))[:180],
                        "tool_calls": [
                            {
                                "name": tc.get("function", {}).get("name"),
                                "args": str(tc.get("function", {}).get("arguments", ""))[:500],
                            }
                            for tc in (m.get("tool_calls") or [])
                        ],
                        "tool_call_id": m.get("tool_call_id"),
                    }
                    for m in messages
                ],
            })

            req_max = body.get("max_completion_tokens")
            if req_max is None:
                req_max = body.get("max_tokens")
            if req_max is None:
                req_max = self.default_max_tokens
            try:
                max_tokens = int(req_max)
            except (TypeError, ValueError):
                raise ModelError("max_tokens must be an integer", 400)
            max_tokens = max(1, min(max_tokens, self.max_seq - 1))

            req_temp = body.get("temperature")
            if req_temp is None:
                # Match upstream chat_dynamic.sh defaults: lower temperature for
                # direct no-think answers, slightly higher with reasoning enabled.
                temperature = self.think_temperature if not no_think else self.default_temperature
            else:
                try:
                    temperature = float(req_temp)
                except (TypeError, ValueError):
                    raise ModelError("temperature must be a number", 400)
                temperature = max(0.0, temperature)

            stops_raw = body.get("stop")
            stops: list[str] = []
            if isinstance(stops_raw, str):
                stops = [stops_raw]
            elif isinstance(stops_raw, list):
                stops = [str(x) for x in stops_raw if x is not None and str(x) != ""]

            appended: list[dict[str, Any]] = []
            incremental = False
            if (
                self.active_messages is not None
                and self.active_tools_key == tools_key
                and self.active_no_think == no_think
                and self.active_effort == effort
                and len(messages) > len(self.active_messages)
            ):
                if messages[:len(self.active_messages)] == self.active_messages:
                    tail = messages[len(self.active_messages):]
                    if all(m["role"] in ("user", "tool") for m in tail):
                        incremental = True
                        appended = tail

            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            content_guard_counter = 0
            loop_aborted = False
            splitter = ThinkSplitter(thinking=not no_think)
            tool_splitter = ToolCallSplitter()

            def abort_loop() -> None:
                nonlocal loop_aborted
                if loop_aborted:
                    return
                loop_aborted = True
                print(
                    "[openai-server] repetition loop detected; stopping generation",
                    file=sys.stderr,
                    flush=True,
                )
                self._abort_generation()

            def emit_content(text: str) -> None:
                nonlocal content_guard_counter
                if not text or loop_aborted:
                    return
                content_parts.append(text)
                if on_delta is not None and not stops:
                    on_delta("content", text)
                content_guard_counter += 1
                if content_guard_counter >= 16 or len(text) >= 16:
                    content_guard_counter = 0
                    if self._looks_like_loop("".join(content_parts)):
                        abort_loop()

            tool_names = [str(t.get("function", {}).get("name", "")) for t in tools]
            tool_props: dict[str, set[str]] = {}
            tool_params: dict[str, dict[str, Any]] = {}
            for t in tools:
                fn = t.get("function", {})
                tn = str(fn.get("name", ""))
                params = fn.get("parameters", {})
                props = params.get("properties", {}) if isinstance(params, dict) else {}
                tool_props[tn] = set(props.keys()) if isinstance(props, dict) else set()
                tool_params[tn] = params if isinstance(params, dict) else {}

            def sanitize_tool_name(name: str) -> str:
                if not name or name in tool_names:
                    return name
                for tn in tool_names:
                    if not tn:
                        continue
                    if name == tn or name.endswith("=" + tn) or name.endswith("." + tn) or name.endswith("/" + tn):
                        return tn
                if len(tool_names) == 1 and tool_names[0]:
                    return tool_names[0]
                return name

            def normalize_tool_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
                args = dict(args) if isinstance(args, dict) else {}
                allowed = tool_props.get(name, set())
                if allowed:
                    for k in ("parameters", "arguments", "input", "args"):
                        v = args.get(k)
                        if isinstance(v, dict) and (set(v.keys()) & allowed):
                            args = dict(v)
                            break
                else:
                    for k in ("parameters", "arguments", "input"):
                        v = args.get(k)
                        if isinstance(v, dict) and len(args) <= 3:
                            args = dict(v)
                            break
                return repair_tool_arguments(name, args, allowed, tool_params.get(name))

            def emit_tool_raw(raw: str) -> None:
                if loop_aborted:
                    return
                parsed = parse_tool_call_block(raw)
                if not parsed:
                    _trace_write({"event": "tool_parse_failed", "ts": time.time(), "raw": raw[:4000]})
                    emit_content(raw)
                    return
                for name, args in parsed:
                    name = sanitize_tool_name(name)
                    args = normalize_tool_args(name, args)
                    args_str = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    tc = {
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                    tool_calls.append(tc)
                    if on_delta is not None and not stops and not loop_aborted:
                        on_delta("tool_call", tc)

            def emit_delta(kind: str, text: str) -> None:
                if not text:
                    return
                if kind == "reasoning":
                    reasoning_parts.append(text)
                    if on_delta is not None and not stops and not loop_aborted:
                        on_delta("reasoning", text)
                elif kind == "content":
                    tool_splitter.feed(text, emit_content, emit_tool_raw)

            def token_cb(text: str) -> None:
                if loop_aborted:
                    return
                splitter.feed(text, emit_delta)

            if incremental:
                suffix = "<|im_end|>\n"
                for m in appended:
                    if m["role"] == "user":
                        suffix += f"<|im_start|>user\n{m.get('content', '')}<|im_end|>\n"
                    elif m["role"] == "tool":
                        suffix += f"<|im_start|>tool\n{m.get('content', '')}\n<|im_end|>\n"
                suffix += "<|im_start|>assistant\n" + ("<think></think>" if no_think else "<think>")
                done = self._run_continuation(
                    suffix, max_tokens, temperature, no_think, think_budget, token_cb
                )
                self.active_prompt_tokens = max(
                    0,
                    int(done.get("ctx", 0))
                    - int(done.get("completion_tokens", done.get("gen", 0)))
                    + 1,
                )
            else:
                done = self._run_full_prompt(
                    messages, tools, max_tokens, temperature, no_think, think_budget, token_cb
                )

            splitter.finish(emit_delta)
            tool_splitter.finish(emit_content, emit_tool_raw)
            text = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            finish_reason = "stop"
            if loop_aborted:
                finish_reason = "length"
            elif tool_calls:
                finish_reason = "tool_calls"
            elif int(done.get("stopped", 0) or 0) != 0:
                finish_reason = "stop"
            elif int(done.get("gen", 0)) >= max_tokens:
                finish_reason = "length"
            elif int(done.get("ctx", 0)) >= self.max_seq - 1:
                finish_reason = "length"

            if stops:
                cut = None
                for stop in stops:
                    if not stop:
                        continue
                    pos = text.find(stop)
                    if pos >= 0 and (cut is None or pos < cut):
                        cut = pos
                if cut is not None:
                    text = text[:cut]
                    finish_reason = "stop"
                if on_delta is not None:
                    if reasoning:
                        on_delta("reasoning", reasoning)
                    if text:
                        on_delta("content", text)

            completion_tokens = int(done.get("completion_tokens", done.get("gen", 0)))
            prompt_tokens = int(done.get("prompt_tokens", self.active_prompt_tokens))
            if incremental:
                prompt_tokens = self.active_prompt_tokens
            usage = {
                "prompt_tokens": max(0, prompt_tokens),
                "completion_tokens": max(0, completion_tokens),
                "total_tokens": max(0, prompt_tokens) + max(0, completion_tokens),
            }
            # Generation timing reported by the CLI's `done` event.  These extra
            # numeric usage fields are ignored by standard OpenAI clients and are
            # shown in Open WebUI's per-message Info popup.
            try:
                decode_tok_s = float(done.get("tok_s", 0.0) or 0.0)
                prefill_tok_s = float(done.get("prefill_tok_s", 0.0) or 0.0)
                prefill_ms = float(done.get("prefill_ms", 0.0) or 0.0)
                if decode_tok_s > 0.0:
                    usage["response_token/s"] = round(decode_tok_s, 2)
                    if completion_tokens > 1:
                        usage["decode_ms"] = int(round(1000.0 * (completion_tokens - 1) / decode_tok_s))
                if prefill_tok_s > 0.0:
                    usage["prompt_token/s"] = round(prefill_tok_s, 1)
                if prefill_ms > 0.0:
                    usage["prefill_ms"] = int(round(prefill_ms))
            except (TypeError, ValueError):
                pass
            generation_stopped = (
                int(done.get("stopped", 0) or 0) != 0
                or (cancel_event is not None and cancel_event.is_set())
            )
            if loop_aborted:
                self.active_messages = None
            elif generation_stopped:
                # Partial/aborted output must not poison the incremental chat state.
                self.active_messages = None
            else:
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": text}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                self.active_messages = messages + [assistant_msg]
                self.active_tools_key = tools_key
                self.active_no_think = no_think
                self.active_effort = effort
            meta = {
                "usage": usage,
                "finish_reason": finish_reason,
                "done": done,
                "reasoning": reasoning,
                "tool_calls": tool_calls,
                "model": req_model,
                "no_think": no_think,
                "think_budget": think_budget,
                "loop_aborted": loop_aborted,
                "aborted": loop_aborted or generation_stopped,
            }
            _trace_write({
                "event": "response",
                "ts": time.time(),
                "incremental": incremental,
                "finish_reason": finish_reason,
                "usage": usage,
                "content_len": len(text),
                "content_head": text[:400],
                "content_tail": text[-300:],
                "reasoning_len": len(reasoning),
                "tool_calls": [
                    {
                        "name": tc.get("function", {}).get("name"),
                        "args_len": len(str(tc.get("function", {}).get("arguments", ""))),
                        "args_head": str(tc.get("function", {}).get("arguments", ""))[:400],
                    }
                    for tc in tool_calls
                ],
                "loop_aborted": loop_aborted,
                "done_gen": done.get("gen"),
                "done_stopped": done.get("stopped"),
                "done_ctx": done.get("ctx"),
            })
            return text, meta, content_parts

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "dynamic-engram-openai/1.0"
    protocol_version = "HTTP/1.1"
    adapter: OpenAIAdapter  # set on subclass/server

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[openai-api] {self.address_string()} - {fmt % args}", file=sys.stderr, flush=True)

    def _cors_headers(self) -> None:
        origin = self.adapter.args.cors_origin
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _run_inference(
        self,
        body: dict[str, Any],
        on_delta: Optional[Callable[[str, Any], None]],
        cancel_event: threading.Event,
    ) -> tuple[str, dict[str, Any], list[str]]:
        with ClientDisconnectWatcher(self.connection, cancel_event):
            return self.adapter.chat_completion(body, on_delta, cancel_event)

    def _check_auth(self) -> bool:
        api_key = self.adapter.args.api_key
        if not api_key:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:].strip() == api_key:
            return True
        if self.headers.get("x-api-key", "").strip() == api_key:
            return True
        self._send_json(401, {
            "error": {
                "message": "Invalid API key",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            }
        })
        return False

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            info = self.adapter.ready_info
            self._send_json(200, {
                "status": "ok",
                "model": self.adapter.model_id,
                "ready": self.adapter.proc is not None and self.adapter.proc.poll() is None,
                "rss_mib": info.get("rss_mib"),
                "max_seq": self.adapter.max_seq,
            })
            return
        if not self._check_auth():
            return
        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": mid,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                } for mid in self.adapter.model_aliases],
            })
            return
        if path.startswith("/v1/models/"):
            requested = path[len("/v1/models/"):]
            if requested in self.adapter.model_aliases:
                self._send_json(200, {
                    "id": requested,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                })
            else:
                self._send_json(404, {"error": {"message": f"model not found: {requested}", "type": "invalid_request_error", "code": "model_not_found"}})
            return
        self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def _send_anthropic_error(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"type": "error", "error": {"type": err_type, "message": message}})

    @staticmethod
    def _anthropic_stop_reason(meta: dict[str, Any]) -> str:
        return "max_tokens" if meta.get("finish_reason") == "length" else "end_turn"

    def _handle_anthropic_messages(self, raw_body: dict[str, Any], internal_body: dict[str, Any]) -> None:
        stream = bool(raw_body.get("stream", False))
        req_model = str(raw_body.get("model") or self.adapter.model_id)
        cid = "msg_" + uuid.uuid4().hex
        if not stream:
            cancel_event = threading.Event()
            try:
                text, meta, _ = self._run_inference(internal_body, None, cancel_event)
            except ClientDisconnected:
                return
            except ModelError as exc:
                self._send_anthropic_error(exc.status, str(exc))
                return
            except Exception as exc:
                self._send_anthropic_error(500, f"inference failed: {exc}", "api_error")
                return
            if cancel_event.is_set():
                return
            tool_calls = meta.get("tool_calls") or []
            content_blocks: list[dict[str, Any]] = []
            if text:
                content_blocks.append({"type": "text", "text": text})
            for tc in tool_calls:
                try:
                    args_obj = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:
                    args_obj = {}
                if not isinstance(args_obj, dict):
                    args_obj = {}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "input": args_obj,
                })
            if not content_blocks:
                content_blocks.append({"type": "text", "text": ""})
            stop_reason = "tool_use" if tool_calls else self._anthropic_stop_reason(meta)
            payload = {
                "id": cid,
                "type": "message",
                "role": "assistant",
                "model": req_model,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": int(meta["usage"].get("prompt_tokens", 0)),
                    "output_tokens": int(meta["usage"].get("completion_tokens", 0)),
                },
            }
            self._send_json(200, payload)
            return

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.close_connection = True

            disconnected = False

            def write_event(event: str, payload: Any) -> None:
                nonlocal disconnected
                if disconnected:
                    return
                frame = "event: " + event + "\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                try:
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected = True

            est_chars = 0
            for m in internal_body.get("messages", []):
                if isinstance(m, dict):
                    est_chars += len(str(m.get("content", "")))
            write_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": cid,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": max(1, int(est_chars / 3.6)), "output_tokens": 0},
                },
            })
            next_block_index = 0
            text_index: Optional[int] = None
            text_open = False

            def ensure_text_block() -> None:
                nonlocal next_block_index, text_index, text_open
                if text_index is None:
                    text_index = next_block_index
                    next_block_index += 1
                    write_event("content_block_start", {
                        "type": "content_block_start",
                        "index": text_index,
                        "content_block": {"type": "text", "text": ""},
                    })
                    text_open = True

            def close_text_block() -> None:
                nonlocal text_open
                if text_open and text_index is not None:
                    write_event("content_block_stop", {"type": "content_block_stop", "index": text_index})
                    text_open = False

            def send_tool_call(tc: dict[str, Any]) -> None:
                nonlocal next_block_index
                close_text_block()
                idx = next_block_index
                next_block_index += 1
                args_str = str(tc.get("function", {}).get("arguments", "{}"))
                write_event("content_block_start", {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": tc.get("function", {}).get("name", ""),
                        "input": {},
                    },
                })
                if args_str:
                    write_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": args_str},
                    })
                write_event("content_block_stop", {"type": "content_block_stop", "index": idx})

            def on_delta(kind: str, data: Any) -> None:
                if kind == "content" and data:
                    ensure_text_block()
                    write_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": text_index,
                        "delta": {"type": "text_delta", "text": str(data)},
                    })
                elif kind == "tool_call" and isinstance(data, dict):
                    send_tool_call(data)

            cancel_event = threading.Event()
            try:
                text, meta, _ = self._run_inference(internal_body, on_delta, cancel_event)
                if cancel_event.is_set():
                    return
                if text_index is None and not meta.get("tool_calls"):
                    ensure_text_block()
                close_text_block()
                stop_reason = "tool_use" if meta.get("tool_calls") else self._anthropic_stop_reason(meta)
                write_event("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": int(meta["usage"].get("completion_tokens", 0))},
                })
                write_event("message_stop", {"type": "message_stop"})
            except ClientDisconnected:
                return
            except ModelError as exc:
                if not cancel_event.is_set():
                    write_event("error", {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            except Exception as exc:
                if not cancel_event.is_set():
                    write_event("error", {"type": "error", "error": {"type": "api_error", "message": f"inference failed: {exc}"}})
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_anthropic_count_tokens(self, raw_body: dict[str, Any]) -> None:
        total = 0
        system = raw_body.get("system")
        total += len(anthropic_content_to_text(system))
        msgs = raw_body.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict):
                    total += len(anthropic_content_to_text(m.get("content", "")))
        tools = raw_body.get("tools")
        if isinstance(tools, list):
            try:
                total += len(json.dumps(tools, ensure_ascii=False))
            except Exception:
                pass
        self._send_json(200, {"input_tokens": max(1, int(total / 3.6))})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        if not self._check_auth():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 32 * 1024 * 1024:
                raise ModelError("invalid request body size", 400)
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ModelError("request body must be a JSON object", 400)
        except ModelError as exc:
            if path.startswith("/v1/messages"):
                self._send_anthropic_error(exc.status, str(exc))
            else:
                self._send_json(exc.status, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        except Exception as exc:
            if path.startswith("/v1/messages"):
                self._send_anthropic_error(400, f"invalid JSON: {exc}")
            else:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        if path == "/v1/messages/count_tokens":
            self._handle_anthropic_count_tokens(body)
            return
        if path == "/v1/messages":
            try:
                internal_body = self.adapter.anthropic_to_internal(body)
            except ModelError as exc:
                self._send_anthropic_error(exc.status, str(exc))
                return
            self._handle_anthropic_messages(body, internal_body)
            return

        stream = bool(body.get("stream", False))
        req_model = str(body.get("model") or self.adapter.model_id)
        cid = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())

        if not stream:
            cancel_event = threading.Event()
            try:
                text, meta, _ = self._run_inference(body, None, cancel_event)
            except ClientDisconnected:
                return
            except ModelError as exc:
                err_obj = {"message": str(exc), "type": "invalid_request_error"}
                if exc.code:
                    err_obj["code"] = exc.code
                self._send_json(exc.status, {"error": err_obj})
                return
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"inference failed: {exc}", "type": "server_error"}})
                return
            if cancel_event.is_set():
                return
            tool_calls = meta.get("tool_calls") or []
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": text if (text or not tool_calls) else None,
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls
            if meta.get("reasoning"):
                msg["reasoning_content"] = meta["reasoning"]
            resp = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req_model,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": meta["finish_reason"],
                }],
                "usage": meta["usage"],
            }
            self._send_json(200, resp)
            return

        # Streaming SSE response (headers sent before waiting for lock/model output).
        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage", False)) if isinstance(stream_options, dict) else False
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.close_connection = True

            first_sent = False
            disconnected = False
            stop_used = bool(body.get("stop"))

            def write_sse(payload: Any) -> None:
                nonlocal disconnected
                if disconnected:
                    return
                try:
                    self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected = True

            tool_chunk_index = 0

            def emit_chunk(
                kind: str,
                text: str = "",
                role: Optional[str] = None,
                tool_call: Optional[dict[str, Any]] = None,
            ) -> None:
                nonlocal first_sent, tool_chunk_index
                if disconnected:
                    return
                if kind == "tool_call" and isinstance(tool_call, dict):
                    idx = tool_chunk_index
                    tool_chunk_index += 1
                    delta0: dict[str, Any] = {}
                    if role is not None and not first_sent:
                        delta0["role"] = role
                        first_sent = True
                    delta0["tool_calls"] = [{
                        "index": idx,
                        "id": tool_call.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tool_call.get("function", {}).get("name", ""),
                            "arguments": "",
                        },
                    }]
                    write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "delta": delta0, "finish_reason": None}],
                    })
                    args_str = str(tool_call.get("function", {}).get("arguments", "{}"))
                    if args_str:
                        delta1 = {
                            "tool_calls": [{
                                "index": idx,
                                "function": {"arguments": args_str},
                            }]
                        }
                        write_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": delta1, "finish_reason": None}],
                        })
                    return
                delta: dict[str, Any] = {}
                if role is not None and not first_sent:
                    delta["role"] = role
                    first_sent = True
                if text:
                    if kind == "reasoning":
                        delta["reasoning_content"] = text
                    else:
                        delta["content"] = text
                if not delta:
                    return
                write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            cancel_event = threading.Event()
            try:
                if stop_used:
                    emit_chunk("content", "", role="assistant")
                    text, meta, _ = self._run_inference(body, None, cancel_event)
                    if cancel_event.is_set():
                        return
                    if meta.get("reasoning"):
                        emit_chunk("reasoning", meta["reasoning"], role="assistant")
                    if text:
                        emit_chunk("content", text)
                    for tc in meta.get("tool_calls") or []:
                        emit_chunk("tool_call", role="assistant", tool_call=tc)
                else:
                    def on_delta(kind: str, piece: Any) -> None:
                        if kind == "tool_call" and isinstance(piece, dict):
                            emit_chunk("tool_call", role="assistant", tool_call=piece)
                        elif isinstance(piece, str):
                            emit_chunk(kind, piece, role="assistant")
                    text, meta, _ = self._run_inference(body, on_delta, cancel_event)
                    if cancel_event.is_set():
                        return
                    if not first_sent:
                        emit_chunk("content", "", role="assistant")

                write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": meta["finish_reason"]}],
                })
                if include_usage:
                    write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [],
                        "usage": meta["usage"],
                    })
                if not disconnected:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
            except ClientDisconnected:
                return
            except ModelError as exc:
                if not cancel_event.is_set():
                    err_obj = {"message": str(exc), "type": "invalid_request_error"}
                    if exc.code:
                        err_obj["code"] = exc.code
                    write_sse({"error": err_obj})
            except Exception as exc:
                if not cancel_event.is_set():
                    write_sse({"error": {"message": f"inference failed: {exc}", "type": "server_error"}})
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OpenAI-compatible local API for dynamic_engram_cli")
    p.add_argument("--cli", default=os.environ.get("DYNAMIC_ENGRAM_CLI", "./build/dynamic_engram_cli"))
    p.add_argument("--model", default=os.environ.get("MODEL_GGUF", ""))
    p.add_argument("--engram", default=os.environ.get("ENGRAM_FILE", ""))
    p.add_argument("--cache", default=os.environ.get("CACHE_FILE", ""))
    p.add_argument("--host", default=os.environ.get("API_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("API_PORT", "8000")))
    p.add_argument("--model-id", default=os.environ.get("API_MODEL_ID", "qwen4-35b-a3b"))
    p.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    p.add_argument("--cors-origin", default=os.environ.get("API_CORS_ORIGIN", "*"))
    p.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "4")))
    p.add_argument("--max-seq", type=int, default=int(os.environ.get("API_MAX_SEQ", "131072")))
    p.add_argument("--hot-experts", type=int, default=None)
    p.add_argument("--default-max-tokens", type=int, default=int(os.environ.get("API_DEFAULT_MAX_TOKENS", "16384")))
    p.add_argument("--think-budget", type=int, default=int(os.environ.get("API_THINK_BUDGET", "512")))
    p.add_argument("--default-temperature", type=float, default=float(os.environ.get("API_NO_THINK_TEMPERATURE", os.environ.get("API_DEFAULT_TEMPERATURE", "0.25"))))
    p.add_argument("--think-temperature", type=float, default=float(os.environ.get("API_THINK_TEMPERATURE", "0.45")))
    p.add_argument("--repeat-penalty", type=float, default=float(os.environ.get("API_REPEAT_PENALTY", "1.05")))
    p.add_argument("--presence-penalty", type=float, default=float(os.environ.get("API_PRESENCE_PENALTY", "0.0")))
    p.add_argument("--system-prompt", default=os.environ.get("API_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT))
    p.add_argument("--think", action="store_true", help="Do not force --no-think (reasoning is experimental via API)")
    p.add_argument("--no-suffix", action="store_true")
    p.add_argument("--no-fr-spec", action="store_true")
    p.add_argument("--moe-spec-budget", type=int, default=None)
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--no-igpu", action="store_true")
    p.add_argument("--cli-arg", action="append", default=[], help="extra argument passed to dynamic_engram_cli")
    p.add_argument("--startup-timeout", type=int, default=120)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not args.model or not os.path.exists(args.model):
        print("error: --model / MODEL_GGUF is required and must exist", file=sys.stderr)
        return 2
    if not args.engram or not os.path.exists(args.engram):
        print("error: --engram / ENGRAM_FILE is required and must exist", file=sys.stderr)
        return 2
    if not args.cache or not os.path.exists(args.cache):
        print("error: --cache / CACHE_FILE is required and must exist", file=sys.stderr)
        return 2
    if not os.path.exists(args.cli):
        print(f"error: CLI binary not found: {args.cli}", file=sys.stderr)
        return 2
    if args.api_key:
        print("[openai-server] API key authentication enabled", file=sys.stderr, flush=True)
    else:
        print("[openai-server] API key authentication DISABLED (use --api-key for network exposure)", file=sys.stderr, flush=True)

    adapter = OpenAIAdapter(args)

    class BoundHandler(Handler):
        pass
    BoundHandler.adapter = adapter

    httpd = Server((args.host, args.port), BoundHandler)

    def on_signal(_sig: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    print(
        f"[openai-server] listening on http://{args.host}:{args.port}/v1 "
        f"(model={args.model_id}, max_seq={args.max_seq}, stream=true/false supported)",
        file=sys.stderr, flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.2)
    finally:
        httpd.server_close()
        adapter.close()
        adapter.turbo_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
