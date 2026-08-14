"""结果导出 / export —— OCRResult -> result.md + result.json + roi/ 截图。

ROI 从对应页原图裁剪落盘，并把路径回填到 ROI.image_path 后再 dump JSON。
Crops ROIs from the source page image, back-fills ROI.image_path, then dumps JSON.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..core.types import OCRResult


def export(
    result: OCRResult,
    page_images: list[tuple[int, Image.Image]],
    out_dir: str | Path,
    *,
    save_roi: bool = True,
) -> dict[str, str]:
    """落盘并返回产物路径清单 / write outputs, return file map."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    # 全文 markdown / full markdown
    md_path = out / "result.md"
    md_path.write_text(result.markdown, encoding="utf-8")
    files["md"] = str(md_path)

    # ROI 截图 + 回填路径 / crop ROIs and back-fill paths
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
    json_path = out / "result.json"
    json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    files["json"] = str(json_path)

    return files
