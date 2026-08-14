"""启动 HTTP 服务 / launch server —— `python -m agentic_ocr.server`（需求 12：cmd 启动）。"""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentic-ocr-server")
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default=None, help="覆盖后端 / override backend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    import uvicorn

    from ..core.config import load_config
    from .app import create_app

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    print(f"[server] backend={cfg.backend} device={cfg.device} "
          f"-> http://{args.host}:{args.port}  (POST /ocr, /ocr/upload)")
    uvicorn.run(create_app(cfg), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
