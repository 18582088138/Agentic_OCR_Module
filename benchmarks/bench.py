"""E2E benchmark —— 对某个后端做端到端功能验证 + 性能评估（需求 9）。

每个「已验证过的 model」= 一次 `--backend` 调用（DRY：同一 harness，切后端即可）：
    # MinerU（ov_env_py312, 须 xpu）
    MINERU_DEVICE_MODE=xpu python benchmarks/bench.py --backend mineru --pages 1,16
    # PaddleOCR-VL（ov_env_py312）
    python benchmarks/bench.py --backend paddleocr_vl --pages 1,16
    # GLM-OCR（conda test_py312, tf>=5）
    python benchmarks/bench.py --backend glmocr --pages 1,16
    # API（需 key）
    python benchmarks/bench.py --backend api --images path/to/img.png

产物 / outputs: benchmarks/results/<backend>/summary.{md,json} + 每页 result.md/json/roi。
记录：每页耗时、峰值内存增量、blocks/rois 数、设备。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# 默认样张：K12 扫描试卷代表页（印刷+手写+表格+公式+版面）
SAMPLES_DIR = Path(
    r"C:\Users\test\Downloads\xkd\Multi-agent-app"
    r"\K-12-edu-multiagent-app\samples\scan_document_01\img")
DEFAULT_PAGES = [1, 16]
RESULTS = Path(__file__).resolve().parent / "results"


def _peak_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return 0.0


def _resolve_images(args) -> list[Path]:
    if args.images:
        return [Path(x) for x in args.images]
    nums = ([int(x) for x in args.pages.split(",")] if args.pages else DEFAULT_PAGES)
    return [SAMPLES_DIR / f"page_{n:03d}.png" for n in nums]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OCR 后端 E2E benchmark")
    ap.add_argument("--backend", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--pages", default=None, help="逗号分隔页码，如 1,16")
    ap.add_argument("--images", nargs="*", help="显式图片路径（覆盖 --pages）")
    args = ap.parse_args(argv)

    # 延迟 import：只有跑时才拉后端重依赖
    from agentic_ocr import Config, OCRModule, OCRRequest
    from agentic_ocr.core.config import load_config

    cfg: Config = load_config(args.config)
    cfg.backend = args.backend
    out_root = RESULTS / args.backend
    cfg.output_dir = str(out_root)

    images = _resolve_images(args)
    missing = [p for p in images if not p.exists()]
    if missing:
        print(f"[bench] 缺少样张 / missing: {missing}")
        return 2

    print(f"[bench] backend={args.backend} pages={[p.name for p in images]}")
    mod = OCRModule(cfg)
    rss0 = _peak_rss_mb()
    rows = []
    for p in images:
        t0 = time.perf_counter()
        try:
            res = mod.process(OCRRequest(path=str(p)))
            dt = time.perf_counter() - t0
            page = res.pages[0] if res.pages else None
            rows.append({
                "image": p.name, "ok": True, "elapsed_s": round(dt, 2),
                "device": res.device,
                "blocks": len(page.blocks) if page else 0,
                "rois": len(page.rois) if page else 0,
                "md_chars": len(res.markdown),
                "rss_delta_mb": round(_peak_rss_mb() - rss0, 1),
            })
            print(f"  {p.name}: {dt:.1f}s blocks={rows[-1]['blocks']} "
                  f"rois={rows[-1]['rois']} md={rows[-1]['md_chars']}chars")
        except Exception as e:  # noqa: BLE001
            rows.append({"image": p.name, "ok": False, "error": f"{type(e).__name__}: {e}"})
            print(f"  {p.name}: FAILED {e}")

    ok = [r for r in rows if r.get("ok")]
    summary = {
        "backend": args.backend,
        "device": getattr(mod.backend, "device", cfg.device),
        "pages_ok": len(ok), "pages_total": len(rows),
        "avg_s": round(sum(r["elapsed_s"] for r in ok) / len(ok), 2) if ok else None,
        "rows": rows,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# {args.backend} E2E benchmark", "",
             f"- device: **{summary['device']}**  ·  ok {len(ok)}/{len(rows)}  ·  "
             f"avg {summary['avg_s']}s/page", "",
             "| image | ok | sec | blocks | rois | md chars | ΔRSS MB |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("ok"):
            lines.append(f"| {r['image']} | ✅ | {r['elapsed_s']} | {r['blocks']} | "
                         f"{r['rois']} | {r['md_chars']} | {r['rss_delta_mb']} |")
        else:
            lines.append(f"| {r['image']} | ❌ | - | - | - | - | {r['error']} |")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[bench] summary -> {out_root/'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
