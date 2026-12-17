# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(prog="bball-ainalyst", description="Basketball video analyzer")
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on. There is no login: anyone who can reach it can use your API key")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = ap.parse_args()

    import uvicorn

    from .server import create_app

    local = args.host in ("127.0.0.1", "localhost", "::1")
    app = create_app() if local else create_app(("*",))
    url = f"http://localhost:{args.port}"
    print(f"Bball AInalyst is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
