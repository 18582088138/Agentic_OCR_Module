"""结果导出 / export —— OCRResult -> result.md + result.json + result.html + roi/ 截图。

ROI 从对应页原图裁剪落盘，并把路径回填到 ROI.image_path 后再 dump JSON/HTML。
Crops ROIs from the source page image, back-fills ROI.image_path, then dumps JSON/HTML.

批量任务另出 summary.json + index.html（每文件一行：质量分/耗时/处理节点/产物链接）。
"""
from __future__ import annotations

import base64
import html as _html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PIL import Image

from ..core.types import BatchResult, OCRResult

if TYPE_CHECKING:
    from ..core.config import ExportConfig

# 内联样式：产物是独立文件，不能依赖外部 CSS / self-contained styling, no external CSS
_CSS = """
:root { color-scheme: light; }
body { font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; line-height: 1.7;
       max-width: 1000px; margin: 0 auto; padding: 24px; color: #1f2328; background: #fff; }
h1, h2, h3 { line-height: 1.3; }
.meta { display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 13px; color: #57606a;
        border: 1px solid #d0d7de; border-radius: 8px; padding: 10px 14px; margin-bottom: 20px;
        background: #f6f8fa; }
.meta b { color: #1f2328; font-weight: 600; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px;
         font-weight: 600; }
.badge.good { background: #dafbe1; color: #1a7f37; }
.badge.poor { background: #fff1e5; color: #bc4c00; }
.content { border: 1px solid #d0d7de; border-radius: 8px; padding: 18px 22px; }
.content table { border-collapse: collapse; margin: 12px 0; }
.content th, .content td { border: 1px solid #d0d7de; padding: 6px 10px; }
.content img { max-width: 100%; }
.rois { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; }
.roi { border: 1px solid #d0d7de; border-radius: 6px; padding: 6px; text-align: center;
       font-size: 12px; color: #57606a; }
.roi img { display: block; max-width: 220px; max-height: 220px; }
table.files { border-collapse: collapse; width: 100%; font-size: 14px; }
table.files th, table.files td { border-bottom: 1px solid #d0d7de; padding: 8px 10px;
                                 text-align: left; }
table.files th { background: #f6f8fa; }
td.err { color: #cf222e; }
"""


def _md_to_html(md: str) -> str:
    """Markdown -> HTML。有 `markdown` 包则用它，否则退化为保留换行的 <pre>。"""
    try:
        import markdown as _markdown
        return _markdown.markdown(
            md, extensions=["tables", "fenced_code", "nl2br", "sane_lists"])
    except Exception:      # noqa: BLE001 —— 导出绝不该因为缺个渲染库而失败
        return f"<pre>{_html.escape(md)}</pre>"


def _page(title: str, body: str) -> str:
    return (f"<!DOCTYPE html>\n<html lang=\"zh\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{_html.escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n"
            f"<body>\n{body}\n</body>\n</html>\n")


def _quality_badge(q) -> str:
    if q is None:
        return ""
    verdict = getattr(q.verdict, "value", str(q.verdict))
    cls = "good" if verdict == "good" else "poor"
    return f'<span class="badge {cls}">{verdict} {q.score}</span>'


def _roi_gallery(result: OCRResult, out: Path, standalone: bool) -> str:
    """ROI 缩略图区。standalone=True 时内联 base64（单文件可分享）。"""
    items: list[str] = []
    for pr in result.pages:
        for r in pr.rois:
            if not r.image_path:
                continue
            fp = Path(r.image_path)
            if not fp.exists():
                continue
            if standalone:
                src = ("data:image/png;base64,"
                       + base64.b64encode(fp.read_bytes()).decode())
            else:
                try:
                    src = fp.relative_to(out).as_posix()
                except ValueError:
                    src = fp.as_uri()
            label = f"p{pr.index} · {getattr(r.type, 'value', r.type)}"
            items.append(f'<div class="roi"><img src="{src}" alt="{label}">'
                         f'<div>{_html.escape(label)}</div></div>')
    if not items:
        return ""
    return (f"<h2>ROI 截图 / crops ({len(items)})</h2>\n"
            f'<div class="rois">{"".join(items)}</div>')


def render_html(result: OCRResult, out: Path, *, standalone: bool = True) -> str:
    """把一次 OCR 结果渲染成自包含 HTML 字符串 / render one result as standalone HTML."""
    fallback = result.meta.get("fallback_pages") or []
    meta_bits = [
        f"<span><b>来源 / source</b> {_html.escape(result.source)}</span>",
        f"<span><b>后端 / backend</b> {_html.escape(result.backend)}</span>",
        f"<span><b>设备 / device</b> {_html.escape(str(result.device))}</span>",
        f"<span><b>页数 / pages</b> {len(result.pages)}</span>",
        f"<span><b>耗时 / elapsed</b> {result.elapsed_s}s</span>",
    ]
    if result.quality is not None:
        meta_bits.append(f"<span><b>质量 / quality</b> {_quality_badge(result.quality)}</span>")
        if result.quality.issues:
            meta_bits.append("<span><b>问题 / issues</b> "
                             + _html.escape("; ".join(result.quality.issues[:5])) + "</span>")
    if fallback:
        meta_bits.append(f"<span><b>VLM 回退页 / fallback</b> {_html.escape(str(fallback))}</span>")

    body = (f"<h1>OCR 结果 / result</h1>\n"
            f'<div class="meta">{"".join(meta_bits)}</div>\n'
            f'<div class="content">{_md_to_html(result.markdown)}</div>\n'
            f"{_roi_gallery(result, out, standalone)}")
    return _page(f"OCR · {result.source}", body)


def export(
    result: OCRResult,
    page_images: list[tuple[int, Image.Image]],
    out_dir: str | Path,
    *,
    save_roi: bool = True,
    export_cfg: Optional["ExportConfig"] = None,
) -> dict[str, str]:
    """落盘并返回产物路径清单 / write outputs, return file map.

    产物格式由 `export_cfg.formats` 决定（默认 md + html + json）。
    ROI 截图先裁剪回填，再产 json/html，保证两者都带 image_path。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    wants = (lambda f: export_cfg.wants(f)) if export_cfg is not None else (lambda f: True)
    standalone = export_cfg.html_standalone if export_cfg is not None else True

    # 全文 markdown / full markdown
    if wants("md"):
        md_path = out / "result.md"
        md_path.write_text(result.markdown, encoding="utf-8")
        files["md"] = str(md_path)

    # ROI 截图 + 回填路径（必须在 json/html 之前）/ crop ROIs and back-fill paths
    if save_roi:
        imgs = {idx: im for idx, im in page_images}
        roi_dir = out / "roi"
        counter = 0
        for pr in result.pages:
            src = imgs.get(pr.index)
            if src is None:
                continue
            for r in pr.rois:
                counter += 1
                roi_dir.mkdir(parents=True, exist_ok=True)
                crop = src.crop(r.bbox.as_int())
                fp = roi_dir / f"p{pr.index:03d}_{r.type.value}_{counter:03d}.png"
                crop.save(fp)
                r.image_path = str(fp)
        if counter:
            files["roi_dir"] = str(roi_dir)

    # 结构化 JSON（在 ROI 回填后 dump，含 image_path）
    if wants("json"):
        json_path = out / "result.json"
        json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        files["json"] = str(json_path)

    # 网页 / HTML
    if wants("html"):
        html_path = out / "result.html"
        html_path.write_text(render_html(result, out, standalone=standalone), encoding="utf-8")
        files["html"] = str(html_path)

    return files


def export_batch(batch: BatchResult, out_dir: str | Path,
                 *, export_cfg: Optional["ExportConfig"] = None) -> dict[str, str]:
    """批量汇总产物 / batch-level summary: summary.json + index.html."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    # summary.json：不内嵌每个文件的完整 OCRResult（会很大），只留索引信息。
    summary = {
        "job_id": batch.job_id,
        "status": getattr(batch.status, "value", str(batch.status)),
        "total": batch.total, "done": batch.done, "failed": batch.failed,
        "elapsed_s": batch.elapsed_s,
        "meta": batch.meta,
        "results": [
            {
                "source": r.source, "status": r.status, "error": r.error,
                "node": r.node, "elapsed_s": r.elapsed_s,
                "pages": len(r.result.pages) if r.result else 0,
                "backend": r.result.backend if r.result else None,
                "quality": (r.result.quality.model_dump()
                            if (r.result and r.result.quality) else None),
                "fallback_pages": (r.result.meta.get("fallback_pages")
                                   if r.result else None),
                "files": r.files,
            }
            for r in batch.results
        ],
    }
    sp = out / "summary.json"
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    files["summary"] = str(sp)

    if export_cfg is None or export_cfg.wants("html"):
        rows = []
        for r in batch.results:
            q = r.result.quality if r.result else None
            link = r.files.get("html") or r.files.get("md") or ""
            if link:
                try:
                    link = Path(link).relative_to(out).as_posix()
                except ValueError:
                    link = Path(link).as_uri()
            name = (f'<a href="{link}">{_html.escape(r.source)}</a>' if link
                    else _html.escape(r.source))
            fb = (r.result.meta.get("fallback_pages") if r.result else None) or []
            cell_err = ' class="err"' if r.status != "ok" else ""
            rows.append(
                f"<tr><td>{name}</td>"
                f"<td{cell_err}>{_html.escape(r.error or r.status)}</td>"
                f"<td>{_quality_badge(q)}</td>"
                f"<td>{len(fb)}</td>"
                f"<td>{len(r.result.pages) if r.result else 0}</td>"
                f"<td>{r.elapsed_s:.1f}s</td>"
                f"<td>{_html.escape(r.node)}</td></tr>")
        body = (
            f"<h1>批量 OCR 汇总 / batch summary</h1>\n"
            f'<div class="meta">'
            f"<span><b>job</b> {_html.escape(batch.job_id or '-')}</span>"
            f"<span><b>总数 / total</b> {batch.total}</span>"
            f"<span><b>完成 / done</b> {batch.done}</span>"
            f"<span><b>失败 / failed</b> {batch.failed}</span>"
            f"<span><b>耗时 / elapsed</b> {batch.elapsed_s:.1f}s</span></div>\n"
            f'<table class="files"><thead><tr>'
            f"<th>文件 / file</th><th>状态 / status</th><th>质量 / quality</th>"
            f"<th>回退页 / fallback</th><th>页数 / pages</th><th>耗时 / elapsed</th>"
            f"<th>节点 / node</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>")
        ip = out / "index.html"
        ip.write_text(_page(f"批量 OCR · {batch.job_id or 'batch'}", body), encoding="utf-8")
        files["index"] = str(ip)

    return files
