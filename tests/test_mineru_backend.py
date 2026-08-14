"""MinerU 后端 E2E 测试 / MinerU backend E2E —— 默认跳过（重、需模型+XPU）。

显式开启 / opt-in:
    RUN_MINERU_E2E=1 MINERU_DEVICE_MODE=xpu \
      C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_mineru_backend.py -q -s
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

SAMPLE = Path(
    r"C:\Users\test\Downloads\xkd\Multi-agent-app"
    r"\K-12-edu-multiagent-app\samples\scan_document_01\img\page_001.png"
)

pytestmark = pytest.mark.slow


@pytest.mark.skipif(
    os.environ.get("RUN_MINERU_E2E") != "1" or not SAMPLE.exists(),
    reason="需 RUN_MINERU_E2E=1 且样张存在 / opt-in heavy test",
)
def test_mineru_page_e2e(tmp_path):
    from agentic_ocr import Config, OCRModule, OCRRequest

    cfg = Config(backend="mineru", output_dir=str(tmp_path))
    res = OCRModule(cfg).process(OCRRequest(path=str(SAMPLE)))

    assert res.backend == "mineru"
    assert res.device in ("xpu", "cuda", "cpu")
    assert len(res.pages) == 1
    page = res.pages[0]
    assert page.blocks, "应有版面块 / expected layout blocks"
    assert res.markdown.strip(), "应有 markdown 文本"
    # 每个 ROI 都应被裁剪落盘 / every ROI cropped to disk
    for r in page.rois:
        assert r.image_path and Path(r.image_path).exists()
    # bbox 应在图像像素范围内 / bboxes within image pixels
    for b in page.blocks:
        if b.bbox:
            assert 0 <= b.bbox.x0 <= page.width + 1
            assert 0 <= b.bbox.y1 <= page.height + 1
