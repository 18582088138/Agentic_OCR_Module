"""FastAPI 服务离线测试 / server offline tests —— dummy 后端 + TestClient，零模型。"""
from __future__ import annotations

import base64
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
    return TestClient(create_app(cfg))


def _png_b64(size=(120, 160)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_health_and_backends(tmp_path):
    c = _client(tmp_path)
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["backend"] == "dummy"
    b = c.get("/backends").json()
    assert b["active"] == "dummy" and "dummy" in b["available"]


def test_ocr_json_b64(tmp_path):
    c = _client(tmp_path)
    r = c.post("/ocr", json={"image_b64": _png_b64(), "filename": "t.png"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["backend"] == "dummy"
    assert d["pages"][0]["width"] == 120 and d["pages"][0]["height"] == 160
    assert d["pages"][0]["rois"][0]["image_path"]


def test_ocr_bad_request(tmp_path):
    c = _client(tmp_path)
    r = c.post("/ocr", json={})           # 无 path 也无 image_b64
    assert r.status_code == 400


def test_ocr_upload(tmp_path):
    c = _client(tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    buf.seek(0)
    r = c.post("/ocr/upload", files={"file": ("up.png", buf, "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["pages"][0]["width"] == 200
