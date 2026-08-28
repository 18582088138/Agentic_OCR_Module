"""命令行入口 / CLI —— `agentic-ocr <输入>`，输入可为单个文件**或整个文件夹**。

单文件：走完整级联（CV -> 质检 -> 必要时 VLM 回退）并导出 md/html/json。
文件夹：并行批量（`--workers` 文件级、`--batch-size` 页级），另出 summary.json + index.html。
"""
from __future__ import annotations

import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="agentic-ocr",
        description="轻量 OCR 模块 / lightweight OCR module（单文件或文件夹批量）",
    )
    ap.add_argument("input", nargs="?", help="输入文件或文件夹 / image, PDF, or folder")
    ap.add_argument("--dir", default=None,
                    help="显式指定输入文件夹（等价于把文件夹作为位置参数）")
    ap.add_argument("--config", default=None, help="config.yaml 路径")
    ap.add_argument("--backend", default=None, help="覆盖主后端 / override primary backend")
    ap.add_argument("--device", default=None, help="覆盖设备 / override device")
    ap.add_argument("--out", default=None, help="输出目录 / output dir")
    ap.add_argument("--recursive", action="store_true", default=True,
                    help="文件夹递归（默认开）")
    ap.add_argument("--no-recursive", dest="recursive", action="store_false")
    ap.add_argument("--workers", type=int, default=None, help="文件级并行数 / file-level lanes")
    ap.add_argument("--batch-size", type=int, default=None, help="页级批大小 / pages per call")
    ap.add_argument("--no-quality", action="store_true", help="关闭质量判定")
    ap.add_argument("--no-vlm-fallback", action="store_true", help="关闭 VLM 回退")
    ap.add_argument("--judge", default=None, choices=["llm", "heuristic", "none"],
                    help="覆盖质检方式 / override quality judge")
    ap.add_argument("--list-backends", action="store_true", help="列出已注册后端")
    return ap


def _apply_overrides(cfg, args) -> None:
    """命令行覆盖（不落盘）/ CLI overrides, never written back to yaml."""
    if args.backend:
        cfg.backend = args.backend
    if args.device:
        cfg.device = args.device
    if args.no_quality:
        cfg.quality.enabled = False
    if args.judge:
        cfg.quality.judge = args.judge
    if args.no_vlm_fallback:
        cfg.vlm_fallback.enabled = False
    if args.workers:
        cfg.parallel.workers = args.workers
    if args.batch_size:
        cfg.parallel.batch_size = args.batch_size


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)

    from .core.registry import available_backends

    if args.list_backends:
        print("\n".join(available_backends()) or "(none)")
        return 0

    target = args.dir or args.input
    if not target:
        ap.error("需要输入文件或文件夹 / input file or folder required")

    from pathlib import Path

    from .core.config import load_config
    from .engine import OCRModule

    cfg = load_config(args.config)
    _apply_overrides(cfg, args)
    mod = OCRModule(cfg)

    if Path(target).is_dir():
        return _run_batch(mod, target, args)
    return _run_single(mod, target, args)


def _run_single(mod, target: str, args) -> int:
    res = mod.process(target, out_dir=args.out)
    q = res.quality
    print(f"[ok] backend={res.backend} device={res.device} "
          f"pages={len(res.pages)} elapsed={res.elapsed_s}s"
          + (f" quality={q.verdict.value}({q.score}) judge={q.judge}" if q else ""))
    fb = res.meta.get("fallback_pages") or []
    if fb:
        print(f"  VLM 回退页 / fallback pages: {fb}")
    for k, v in (res.meta.get("files") or {}).items():
        print(f"  {k}: {v}")
    return 0


def _run_batch(mod, target: str, args) -> int:
    from .core.types import BatchRequest

    req = BatchRequest(dir=target, recursive=args.recursive,
                       workers=args.workers, batch_size=args.batch_size)

    def on_progress(done: int, total: int, last: str) -> None:
        print(f"  [{done}/{total}] {last}", flush=True)

    print(f"[batch] {target}  workers={args.workers or mod.config.parallel.workers} "
          f"batch_size={args.batch_size or mod.config.parallel.batch_size}")
    res = mod.process_batch(req, out_dir=args.out, on_progress=on_progress)

    print(f"\n[done] {res.done} ok / {res.failed} failed / {res.total} total "
          f"in {res.elapsed_s}s")
    print(f"{'文件 / file':<34}{'状态':<8}{'质量':<12}{'回退':<6}{'页':<5}{'耗时':<9}节点")
    for r in res.results:
        q = r.result.quality if r.result else None
        qs = f"{q.verdict.value}({q.score})" if q else "-"
        fb = len((r.result.meta.get("fallback_pages") if r.result else None) or [])
        pages = len(r.result.pages) if r.result else 0
        print(f"{r.source[:33]:<34}{r.status:<8}{qs:<12}{fb:<6}{pages:<5}"
              f"{r.elapsed_s:<9.1f}{r.node}")
        if r.error:
            print(f"    ! {r.error}")
    for k, v in (res.files or {}).items():
        print(f"  {k}: {v}")
    return 0 if res.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
