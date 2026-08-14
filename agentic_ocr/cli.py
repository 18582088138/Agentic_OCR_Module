"""命令行入口 / CLI —— `agentic-ocr <input>`（cmd 命令启动，需求 12）。"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="agentic-ocr",
        description="轻量 OCR 模块 / lightweight OCR module",
    )
    ap.add_argument("input", nargs="?", help="输入图片或 PDF 路径 / image or PDF path")
    ap.add_argument("--config", default=None, help="config.yaml 路径")
    ap.add_argument("--backend", default=None, help="覆盖后端 / override backend")
    ap.add_argument("--device", default=None, help="覆盖设备 / override device")
    ap.add_argument("--out", default=None, help="输出目录 / output dir")
    ap.add_argument("--list-backends", action="store_true", help="列出已注册后端")
    args = ap.parse_args(argv)

    from .core.registry import available_backends

    if args.list_backends:
        print("\n".join(available_backends()) or "(none)")
        return 0

    if not args.input:
        ap.error("需要输入文件 / input file required")

    from .core.config import load_config
    from .engine import OCRModule

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    if args.device:
        cfg.device = args.device

    mod = OCRModule(cfg)
    res = mod.process(args.input, out_dir=args.out)
    print(
        f"[ok] backend={res.backend} device={res.device} "
        f"pages={len(res.pages)} elapsed={res.elapsed_s}s"
    )
    for k, v in (res.meta.get("files") or {}).items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
