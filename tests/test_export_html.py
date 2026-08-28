"""导出离线测试 / export offline tests —— md + json + html 三件产物与批量汇总页。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_export_html.py -q
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from agentic_ocr import Config, OCRModule, OCRRequest
from agentic_ocr.core.config import ExportConfig
from agentic_ocr.core.types import (
    BatchResult, BBox, Block, BlockType, FileResult, JobStatus, OCRResult,
    PageResult, QualityReport, ROI, ROIType, Verdict,
)
from agentic_ocr.io import exporter


def _png(path: Path, size=(300, 400)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


def _result() -> tuple[OCRResult, list]:
    img = Image.new("RGB", (300, 400), "white")
    page = PageResult(
        index=0, width=300, height=400,
        markdown="# 标题\n\n正文一段。\n\n| 列A | 列B |\n|---|---|\n| 1 | 2 |\n",
        blocks=[Block(type=BlockType.text, text="正文一段。",
                      bbox=BBox(x0=0, y0=0, x1=300, y1=80), order=0)],
        rois=[ROI(type=ROIType.table, bbox=BBox(x0=10, y0=100, x1=200, y1=260), order=1)],
        quality=QualityReport(score=64, verdict=Verdict.poor, issues=["有错字"], judge="llm"),
        backend_used="mineru",
    )
    res = OCRResult(source="demo.png", backend="mineru", device="xpu",
                    markdown=page.markdown, pages=[page], elapsed_s=1.5,
                    quality=page.quality)
    res.meta["fallback_pages"] = [0]
    return res, [(0, img)]


# ------------------------------------------------------------------ 单文件
def test_export_writes_md_json_html(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o", export_cfg=ExportConfig())
    assert set(files) >= {"md", "json", "html", "roi_dir"}
    for k in ("md", "json", "html"):
        assert Path(files[k]).exists() and Path(files[k]).stat().st_size > 0


def test_html_contains_content_and_meta(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o", export_cfg=ExportConfig())
    html = Path(files["html"]).read_text(encoding="utf-8")

    assert "<h1" in html and "标题" in html
    assert "<table>" in html, "markdown 表格应渲染成 HTML 表格 / tables must render"
    assert "mineru" in html and "xpu" in html
    assert "poor" in html and "64" in html, "质量结论要出现在报告头 / quality shown"
    assert "[0]" in html, "回退页要标出来 / fallback pages shown"
    assert "<style>" in html, "自包含样式，不依赖外部 CSS / self-contained"


def test_html_standalone_inlines_roi(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o",
                            export_cfg=ExportConfig(html_standalone=True))
    html = Path(files["html"]).read_text(encoding="utf-8")
    assert "data:image/png;base64," in html


def test_html_relative_roi_when_not_standalone(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o",
                            export_cfg=ExportConfig(html_standalone=False))
    html = Path(files["html"]).read_text(encoding="utf-8")
    assert 'src="roi/' in html and "base64" not in html


def test_export_formats_are_honoured(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o",
                            export_cfg=ExportConfig(formats=["md"]))
    assert "md" in files and "html" not in files and "json" not in files


def test_export_without_markdown_lib_still_writes_html(tmp_path, monkeypatch):
    """缺 markdown 渲染库时降级成 <pre>，绝不能让导出失败。"""
    import builtins
    real_import = builtins.__import__

    def _no_markdown(name, *a, **kw):
        if name == "markdown":
            raise ImportError("simulated")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_markdown)
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o", export_cfg=ExportConfig())
    html = Path(files["html"]).read_text(encoding="utf-8")
    assert "<pre>" in html and "标题" in html


def test_json_has_roi_paths_backfilled(tmp_path):
    import json
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o", export_cfg=ExportConfig())
    data = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
    roi = data["pages"][0]["rois"][0]
    assert roi["image_path"] and Path(roi["image_path"]).exists()


# ------------------------------------------------------------------ 批量汇总
def test_export_batch_index(tmp_path):
    res, imgs = _result()
    files = exporter.export(res, imgs, tmp_path / "o" / "demo", export_cfg=ExportConfig())
    batch = BatchResult(
        job_id="job42", status=JobStatus.done, total=2, done=1, failed=1, elapsed_s=3.5,
        results=[
            FileResult(source="demo.png", status="ok", node="local", elapsed_s=1.5,
                       result=res, files=files),
            FileResult(source="broken.png", status="error", node="http://n2:8000",
                       error="UnidentifiedImageError: bad png", elapsed_s=0.1),
        ])
    out = exporter.export_batch(batch, tmp_path / "o", export_cfg=ExportConfig())

    index = Path(out["index"]).read_text(encoding="utf-8")
    assert "job42" in index
    assert "demo.png" in index and "broken.png" in index
    assert "http://n2:8000" in index, "要能看出哪台节点处理的 / node column"
    assert "bad png" in index, "失败原因要写出来 / error surfaced"
    assert 'href="demo/result.html"' in index, "应链到单文件报告（相对路径）"

    import json
    summary = json.loads(Path(out["summary"]).read_text(encoding="utf-8"))
    assert summary["total"] == 2 and summary["failed"] == 1
    assert summary["results"][0]["quality"]["score"] == 64
    assert summary["results"][0]["fallback_pages"] == [0]


# ------------------------------------------------------------- 端到端(dummy)
def test_module_end_to_end_produces_three_formats(tmp_path):
    src = _png(tmp_path / "in" / "a.png")
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    cfg.quality.judge = "heuristic"
    cfg.vlm_fallback.enabled = False
    res = OCRModule(cfg).process(OCRRequest(path=str(src)))

    files = res.meta["files"]
    assert Path(files["md"]).exists()
    assert Path(files["html"]).exists()
    assert Path(files["json"]).exists()
    assert res.quality is not None and res.pages[0].backend_used == "dummy"
