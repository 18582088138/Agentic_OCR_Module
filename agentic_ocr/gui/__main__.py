"""启动 GUI / launch GUI —— `python -m agentic_ocr.gui`（需求 11/12）。"""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentic-ocr-gui")
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default=None, help="覆盖后端 / override backend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-show", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args(argv)

    from ..core.config import load_config
    from .app import run_gui

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    run_gui(cfg, host=args.host, port=args.port, show=not args.no_show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
