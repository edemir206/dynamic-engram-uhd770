#!/usr/bin/env python3
"""Patch Open WebUI's same-origin check to honor WEBUI_TRUSTED_ORIGINS.

The upstream check accepts the browser's Sec-Fetch-Site header or exactly one
configured ``webui.url``.  Browsers reaching a plain-HTTP LAN/VPN address
sometimes omit Fetch Metadata headers, so a second origin (for example a VPN
address) is rejected with "Invalid request origin."  This idempotent patch
allows exact origins listed in ``WEBUI_TRUSTED_ORIGINS`` (semicolon-separated).
"""

from __future__ import annotations

import pathlib
import sys


OLD = """async def same_origin(request: HTTPConnection) -> bool:
    site = request.headers.get('sec-fetch-site')
    origin = request.headers.get('origin')
    if site == 'same-origin' and origin != 'null':
        return True"""

NEW = """async def same_origin(request: HTTPConnection) -> bool:
    site = request.headers.get('sec-fetch-site')
    origin = request.headers.get('origin')
    if site == 'same-origin' and origin != 'null':
        return True
    if origin and origin != 'null':
        import os
        trusted = [o.strip().rstrip('/') for o in os.getenv('WEBUI_TRUSTED_ORIGINS', '').split(';') if o.strip()]
        if origin.rstrip('/') in trusted:
            return True"""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch_openwebui_origins.py <path/to/sessions.py>", file=sys.stderr)
        return 2
    path = pathlib.Path(sys.argv[1])
    src = path.read_text()
    if "WEBUI_TRUSTED_ORIGINS" in src:
        return 0
    if OLD not in src:
        print(
            "warning: Open WebUI same_origin patch target not found; skipping",
            file=sys.stderr,
        )
        return 0
    path.write_text(src.replace(OLD, NEW, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
