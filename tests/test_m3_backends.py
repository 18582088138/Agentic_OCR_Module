"""M3 后端测试 / M3 backend tests.

- API 后端：mock OpenAI 客户端，离线验证（无网络）。
- PaddleOCR-VL：Spotting 解析器纯单元测试（无模型）。
- PaddleOCR-VL / GLM-OCR：opt-in E2E（重、需权重+对应环境）。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from agentic_ocr import Config, OCRModule, OCRRequest

SAMPLE = Path(
    r"C:\Users\test\Downloads\xkd\Multi-agent-app"
    r"\K-12-edu-multiagent-app\samples\scan_document_01\img\page_001.png"
)


# --------------------------------------------------------------------------- #
# API 后端 —— mock，离线 / API backend, mocked offline
# --------------------------------------------------------------------------- #
def test_api_backend_mocked(tmp_path, monkeypatch):
    pytest.importorskip("openai")

    class _Msg:
        content = "# 标题\n\n正文内容"

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kw):
            # 校验确实带了 image_url data-URL / assert image is attached
            content = kw["messages"][0]["content"]
            assert any(c["type"] == "image_url" for c in content)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _FakeClient:
        def __init__(self, **kw):
            self.chat = _Chat()

    monkeypatch.setattr("openai.OpenAI", _FakeClient)
    monkeypatch.setenv("FAKE_OCR_KEY", "sk-test")

    src = tmp_path / "p.png"
    Image.new("RGB", (100, 120), "white").save(src)
    cfg = Config(
        backend="api",
        output_dir=str(tmp_path / "out"),
        api={"model": "some/vlm", "base_url": "http://x", "api_key_env": "FAKE_OCR_KEY"},
    )
    res = OCRModule(cfg).process(OCRRequest(path=str(src)))
    assert res.backend == "api"
    assert res.device == "api"
    assert "标题" in res.markdown
    assert Path(res.meta["files"]["md"]).exists()


def test_api_backend_missing_key(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("NOPE_KEY", raising=False)
    cfg = Config(backend="api", api={"model": "m", "api_key_env": "NOPE_KEY"})
    mod = OCRModule(cfg)                       # 构造不触发权重加载 / lazy
    with pytest.raises(RuntimeError):
        mod.backend.ensure_loaded()            # load() 缺 key -> RuntimeError


# --------------------------------------------------------------------------- #
# PaddleOCR-VL Spotting 解析 —— 纯单元 / pure unit
# --------------------------------------------------------------------------- #
def test_parse_spotting():
    from agentic_ocr.backends.paddleocr_vl_backend import _parse_spotting

    # 一行文本 + 8 个 LOC（4 角点，0-1000 归一化）
    line = ("你好世界<|LOC_100|><|LOC_200|><|LOC_900|><|LOC_200|>"
            "<|LOC_900|><|LOC_300|><|LOC_100|><|LOC_300|>")
    blocks = _parse_spotting(line, w=1000, h=1000)
    assert len(blocks) == 1
    b = blocks[0]
    assert b.text == "你好世界"
    assert b.bbox.as_int() == (100, 200, 900, 300)


def test_parse_spotting_skips_incomplete():
    from agentic_ocr.backends.paddleocr_vl_backend import _parse_spotting
    assert _parse_spotting("无坐标的一行\n<|LOC_1|><|LOC_2|>只有两个", 800, 600) == []


# --------------------------------------------------------------------------- #
# opt-in 重测 / opt-in heavy E2E
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_PADDLE_E2E") != "1" or not SAMPLE.exists(),
    reason="需 RUN_PADDLE_E2E=1（ov_env_py312）/ opt-in",
)
def test_paddleocr_vl_e2e(tmp_path):
    cfg = Config(backend="paddleocr_vl", output_dir=str(tmp_path),
                 paddleocr_vl={"model_path": str(
                     Path(r"C:\Users\test\Downloads\xkd\Multi-agent-app"
                          r"\ocr_verify\models\paddleocr_vl"))})
    res = OCRModule(cfg).process(OCRRequest(path=str(SAMPLE)))
    assert res.markdown.strip()
    page = res.pages[0]
    assert page.blocks, "Spotting 应给出行级 blocks"
    for b in page.blocks:
        if b.bbox:
            assert 0 <= b.bbox.x0 <= page.width + 1


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_GLM_E2E") != "1" or not SAMPLE.exists(),
    reason="需 RUN_GLM_E2E=1（conda test_py312, tf>=5）/ opt-in",
)
def test_glmocr_e2e(tmp_path):
    cfg = Config(backend="glmocr", output_dir=str(tmp_path),
                 glmocr={"model_path": str(
                     Path(r"C:\Users\test\Downloads\xkd\Multi-agent-app"
                          r"\ocr_verify\models\GLM-OCR"))})
    res = OCRModule(cfg).process(OCRRequest(path=str(SAMPLE)))
    assert res.markdown.strip()
