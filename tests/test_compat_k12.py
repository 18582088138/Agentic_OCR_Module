"""下游兼容护栏 / downstream contract guard —— `/ocr/upload` 的响应形状不许变。

K12 的 `src/k12_edu/ingestion/ocr_service_client.py::_to_result()` 直接按下列路径取值：
    d["markdown"]
    d["pages"][i]["index"] / ["width"] / ["height"] / ["markdown"]
    d["pages"][i]["blocks"][j]["text"] / ["bbox"]["x0","y0","x1","y1"]
新增字段（quality / backend_used / meta.fallback_pages）随便加，**这些路径一旦改名或改类型，
K12 的 enable_OCR_service 分支当场就断**。本文件就是那道护栏。

This test pins the single-file response shape that downstream consumers parse.

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_compat_k12.py -q
"""
from __future__ import annotations

import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from agentic_ocr import Config  # noqa: E402
from agentic_ocr.server.app import create_app  # noqa: E402


def _client(tmp_path) -> TestClient:
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    cfg.quality.judge = "heuristic"
    cfg.vlm_fallback.enabled = False
    return TestClient(create_app(cfg))


def _upload(tmp_path, size=(320, 480)) -> dict:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    buf.seek(0)
    r = _client(tmp_path).post("/ocr/upload", files={"file": ("k12.png", buf, "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


def test_k12_toplevel_fields(tmp_path):
    d = _upload(tmp_path)
    assert isinstance(d.get("markdown"), str)
    assert isinstance(d.get("pages"), list) and d["pages"]
    # K12 也读这几个用于日志/诊断
    for k in ("backend", "device", "elapsed_s", "source"):
        assert k in d, k


def test_k12_page_fields_and_types(tmp_path):
    d = _upload(tmp_path, size=(320, 480))
    page = d["pages"][0]
    assert isinstance(page["index"], int)
    # 宽高必须是**该页图像的像素尺寸**，且与 bbox 同一坐标系 —— K12 的逐题裁剪按它做缩放
    assert (page["width"], page["height"]) == (320, 480)
    assert isinstance(page["markdown"], str)
    assert isinstance(page["blocks"], list)
    assert isinstance(page["rois"], list)


def test_k12_block_bbox_shape(tmp_path):
    d = _upload(tmp_path)
    block = d["pages"][0]["blocks"][0]
    assert isinstance(block["text"], str)
    bbox = block["bbox"]
    for k in ("x0", "y0", "x1", "y1"):
        assert k in bbox, k
        assert isinstance(bbox[k], (int, float)), (k, type(bbox[k]))


def test_k12_client_mapping_roundtrip(tmp_path):
    """照抄 K12 `_to_result` 的取值逻辑跑一遍，确保不 KeyError 且拿到有效几何。"""
    d = _upload(tmp_path, size=(320, 480))

    pages = d.get("pages", []) or []
    blocks, page_sizes, md_parts = [], {}, []
    for pg in pages:
        idx = int(pg.get("index", 0))
        page_sizes[idx] = [float(pg.get("width", 0)), float(pg.get("height", 0))]
        if pg.get("markdown"):
            md_parts.append(pg["markdown"])
        for b in pg.get("blocks", []) or []:
            bb = b.get("bbox") or {}
            blocks.append({
                "text": b.get("text", "") or "",
                "bbox": [float(bb.get("x0", 0)), float(bb.get("y0", 0)),
                         float(bb.get("x1", 0)), float(bb.get("y1", 0))],
                "page_idx": idx,
            })
    markdown = d.get("markdown") or "\n\n".join(md_parts)

    assert markdown and blocks
    assert page_sizes == {0: [320.0, 480.0]}
    x0, y0, x1, y1 = blocks[0]["bbox"]
    assert x1 > x0 and y1 > y0, "bbox 必须是有效矩形 / must be a valid rectangle"


def test_new_fields_are_additive_only(tmp_path):
    """新增字段可以有，但不能顶掉老字段（下游用 .get 容忍缺省）。"""
    d = _upload(tmp_path)
    assert "quality" in d                       # 新增：整篇质量
    assert "backend_used" in d["pages"][0]      # 新增：该页实际后端
    # 老字段仍在
    assert {"source", "markdown", "pages", "elapsed_s", "meta"} <= set(d)


def test_health_still_has_legacy_keys(tmp_path):
    """K12 只探 /health 是否 200，但运维脚本会读这几个老字段。"""
    h = _client(tmp_path).get("/health").json()
    for k in ("status", "backend", "config_device", "resolved_device", "loaded", "torch"):
        assert k in h, k
