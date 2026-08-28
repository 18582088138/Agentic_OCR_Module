"""模型下载 / model download —— Huggingface(默认) 或 ModelScope（需求 10）。

用法 / usage:
    python scripts/download_models.py mineru                 # 下 mineru 到 ./models/mineru25
    python scripts/download_models.py glmocr --source modelscope
    python scripts/download_models.py ppocr --tier medium     # PP-OCRv6 的 det+rec 两个 ONNX
    python scripts/download_models.py all --dir D:/ocr_models

Intel 内网：下载需代理 ON（本脚本自动 setdefault 代理 + HF 镜像）；本地运行时才关代理。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# backend -> 下载来源与本地目录名 / (hf_id, modelscope_id, local_name)
MODELS = {
    "mineru": ("OpenDataLab/MinerU2.5-2509-1.2B", "OpenDataLab/MinerU2.5-2509-1.2B", "mineru25"),
    "glmocr": ("zai-org/GLM-OCR", "ZhipuAI/GLM-OCR", "GLM-OCR"),
    "paddleocr_vl": ("PaddlePaddle/PaddleOCR-VL", "PaddlePaddle/PaddleOCR-VL", "paddleocr_vl"),
}

# PP-OCRv6 特例：det 与 rec 是**两个独立仓库**，且我们用的是 ONNX 版（OpenVINO 直读，
# 不装 paddlepaddle）。tier 决定大小/精度：medium(准) | small | tiny(最快最小)。
# Special case: PP-OCRv6 ships det and rec as separate ONNX repos.
PPOCR_TIERS = ("medium", "small", "tiny")
PPOCR_LOCAL = "ppocrv6"


def download_ppocr(out_dir: Path, tier: str, retries: int = 3) -> Path:
    """下载 PP-OCRv6 的 det + rec 两个 ONNX 仓库到 <out_dir>/ppocrv6/。"""
    from huggingface_hub import snapshot_download

    root = out_dir / PPOCR_LOCAL
    root.mkdir(parents=True, exist_ok=True)
    for kind in ("det", "rec"):
        repo = f"PaddlePaddle/PP-OCRv6_{tier}_{kind}_onnx"
        target = root / repo.split("/")[-1]
        print(f"[download] {repo} -> {target}")
        last: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                snapshot_download(repo_id=repo, local_dir=str(target))
                last = None
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[download] try {attempt}/{retries} failed: {type(e).__name__}: {e}")
        if last is not None:
            raise RuntimeError(
                f"下载失败需人工下载 / manual download needed:\n"
                f"  huggingface-cli download {repo} --local-dir \"{target}\"\n"
                f"  last error: {last}")
    print(f"[download] OK -> {root}（把 config 的 ppocr.model_dir 指向它，或用默认目录）")
    return root


def _setup_proxy() -> None:
    """下载走 Intel 代理 + HF 国内镜像兜底（只 setdefault，尊重外部设置）。"""
    os.environ.setdefault("HTTP_PROXY", "http://child-prc.intel.com:913")
    os.environ.setdefault("HTTPS_PROXY", "http://child-prc.intel.com:913")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def download_one(backend: str, out_dir: Path, source: str, retries: int = 3) -> Path:
    hf_id, ms_id, local = MODELS[backend]
    target = out_dir / local
    target.mkdir(parents=True, exist_ok=True)
    print(f"[download] {backend}: source={source} -> {target}")

    last: Exception | None = None
    order = ["huggingface", "modelscope"] if source == "huggingface" else ["modelscope", "huggingface"]
    for src in order:
        for attempt in range(1, retries + 1):
            try:
                if src == "huggingface":
                    from huggingface_hub import snapshot_download
                    snapshot_download(repo_id=hf_id, local_dir=str(target))
                else:
                    from modelscope import snapshot_download as ms_snap
                    ms_snap(ms_id, local_dir=str(target))
                print(f"[download] OK via {src} -> {target}")
                return target
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[download] {src} try {attempt}/{retries} failed: {type(e).__name__}: {e}")
    raise RuntimeError(
        f"下载失败需人工下载 / manual download needed for {backend}:\n"
        f"  huggingface-cli download {hf_id} --local-dir \"{target}\"\n"
        f"  modelscope download {ms_id} --local-dir \"{target}\"\n"
        f"  last error: {last}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="下载 OCR 模型权重 / download OCR weights")
    ap.add_argument("backend", choices=list(MODELS) + ["ppocr", "all"])
    ap.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
    ap.add_argument("--dir", default="./models", help="权重根目录 / weights root")
    ap.add_argument("--tier", choices=PPOCR_TIERS, default="medium",
                    help="仅 ppocr：模型档位 / PP-OCRv6 tier")
    args = ap.parse_args(argv)

    _setup_proxy()
    out = Path(args.dir)
    if args.backend in ("ppocr", "all"):
        download_ppocr(out, args.tier)
        if args.backend == "ppocr":
            return 0
    targets = list(MODELS) if args.backend == "all" else [args.backend]
    for b in targets:
        download_one(b, out, args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
