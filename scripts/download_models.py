"""模型下载 / model download —— Huggingface(默认) 或 ModelScope（需求 10）。

用法 / usage:
    python scripts/download_models.py mineru                 # 下 mineru 到 ./models/mineru25
    python scripts/download_models.py glmocr --source modelscope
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
    ap.add_argument("backend", choices=list(MODELS) + ["all"])
    ap.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
    ap.add_argument("--dir", default="./models", help="权重根目录 / weights root")
    args = ap.parse_args(argv)

    _setup_proxy()
    out = Path(args.dir)
    targets = list(MODELS) if args.backend == "all" else [args.backend]
    for b in targets:
        download_one(b, out, args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
