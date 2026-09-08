"""M0 离线自测 / offline core tests —— 零网络、零模型，跑通整条流水线（dummy 后端）。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_core.py -q
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from agentic_ocr import Config, OCRModule, OCRRequest
from agentic_ocr.core.registry import available_backends
from agentic_ocr.core.types import BBox, DataType


def _make_png(path: Path, size=(400, 600)) -> Path:
    Image.new("RGB", size, "white").save(path)
    return path


def test_dummy_end_to_end(tmp_path):
    src = _make_png(tmp_path / "sample.png")
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    res = OCRModule(cfg).process(OCRRequest(path=str(src)))

    assert res.backend == "dummy"
    assert res.device == "cpu"
    assert len(res.pages) == 1
    page = res.pages[0]
    assert (page.width, page.height) == (400, 600)
    assert page.blocks and page.rois

    files = res.meta["files"]
    assert Path(files["md"]).exists()
    assert Path(files["json"]).exists()
    # ROI 被裁剪落盘且路径回填 / ROI cropped and path back-filled
    roi = page.rois[0]
    assert roi.image_path and Path(roi.image_path).exists()


def test_process_accepts_path_string(tmp_path):
    src = _make_png(tmp_path / "s2.png")
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    res = OCRModule(cfg).process(str(src))
    assert res.markdown.startswith("# Page 0")


def test_config_defaults_and_backend_options():
    c = Config()
    assert c.backend == "ppocr"          # 默认主后端：轻量 CV / lightweight CV primary
    assert c.fallback.backend == "mineru"   # 默认备用：带版面/表格 / layout-aware backup
    assert c.device == "auto"
    assert c.backend_options() == {}
    c2 = Config(backend="api", api={"model": "x"})
    assert c2.backend_options() == {"model": "x"}


def test_dummy_registered():
    assert "dummy" in available_backends()


def test_bbox_as_int():
    b = BBox(x0=1.2, y0=2.8, x1=10.6, y1=20.9)
    assert b.as_int() == (1, 2, 11, 21)
    assert round(b.width, 1) == 9.4 and round(b.height, 1) == 18.1


def test_unknown_backend_raises():
    import pytest
    from agentic_ocr.core.registry import create_backend
    with pytest.raises(ValueError):
        create_backend(Config(backend="does_not_exist"))


def test_on_progress_callback(tmp_path):
    src = _make_png(tmp_path / "pg.png")
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    events = []
    OCRModule(cfg).process(
        OCRRequest(path=str(src)),
        on_progress=lambda s, d, t: events.append((s, d, t)),
    )
    stages = [e[0] for e in events]
    assert stages[0] == "load"
    assert stages[1] == "infer"           # 加载完成边界 / load-done boundary
    assert ("page", 1, 1) in events
    assert stages.index("infer") < stages.index("page")
    assert stages[-1] == "export"


def test_pick_device_strips_and_maps():
    from agentic_ocr.utils.hardware import pick_device
    # 尾随空格必须被吃掉（曾致 torch `Invalid device string: 'xpu '`）
    assert pick_device("xpu ") == "xpu"
    assert pick_device("  cpu\n") == "cpu"
    assert pick_device("GPU") == "xpu"      # Intel 平台 GPU=XPU
    assert pick_device("cuda") == "cuda"


def test_datatype_hint_flows_through(tmp_path):
    src = _make_png(tmp_path / "s3.png")
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    res = OCRModule(cfg).process(OCRRequest(path=str(src), data_type=DataType.exam_paper))
    assert res.data_type == DataType.exam_paper


def test_env_disables_fallback(monkeypatch):
    """AGENTIC_OCR_FALLBACK=0 -> 只跑主后端（评测主后端 / 备用后端装不起来时用）。"""
    from agentic_ocr.core.config import load_config
    monkeypatch.setenv("AGENTIC_OCR_FALLBACK", "0")
    assert load_config().fallback.enabled is False
    monkeypatch.setenv("AGENTIC_OCR_FALLBACK", "1")
    assert load_config().fallback.enabled is True
