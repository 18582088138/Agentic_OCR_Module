"""M4 测试 / M4 tests —— GUI 构建冒烟 + bench harness 冒烟（均离线、dummy 后端）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from agentic_ocr import Config

REPO = Path(__file__).resolve().parents[1]


def test_gui_builds():
    pytest.importorskip("nicegui")
    from agentic_ocr.gui.app import create_gui
    ui = create_gui(Config(backend="dummy"))
    assert ui is not None


def _load_bench():
    spec = importlib.util.spec_from_file_location(
        "bench", REPO / "benchmarks" / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_dummy(tmp_path, monkeypatch):
    bench = _load_bench()
    monkeypatch.setattr(bench, "RESULTS", tmp_path / "results")
    img = tmp_path / "b.png"
    Image.new("RGB", (200, 260), "white").save(img)

    rc = bench.main(["--backend", "dummy", "--images", str(img)])
    assert rc == 0
    summary = tmp_path / "results" / "dummy" / "summary.md"
    assert summary.exists()
    assert "E2E benchmark" in summary.read_text(encoding="utf-8")
