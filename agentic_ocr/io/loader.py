"""输入解析 / input loading —— 图片或 PDF -> 逐页 PIL 图像。

Image or PDF -> list of (page_index, PIL.Image). PDF 用 pypdfium2 栅格化。
"""
from __future__ import annotations

import base64
import io as _io
from pathlib import Path

from PIL import Image

from ..core.types import OCRRequest

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_pages(request: OCRRequest, dpi: int = 200) -> list[tuple[int, Image.Image]]:
    """把请求解析成 [(page_index, RGB 图)]。支持 base64 内联图 / 图片文件 / PDF。"""
    if request.image_b64:
        raw = base64.b64decode(request.image_b64)
        return [(0, Image.open(_io.BytesIO(raw)).convert("RGB"))]

    if not request.path:
        raise ValueError("OCRRequest 需要 path 或 image_b64 / needs path or image_b64")

    p = Path(request.path)
    if not p.exists():
        raise FileNotFoundError(f"输入不存在 / input not found: {p}")

    suf = p.suffix.lower()
    if suf == ".pdf":
        return _load_pdf(p, dpi=dpi, pages=request.pages)
    if suf in IMAGE_SUFFIXES:
        return [(0, Image.open(p).convert("RGB"))]
    raise ValueError(f"不支持的输入类型 / unsupported input type: {suf}")


def _load_pdf(path: Path, dpi: int, pages: list[int] | None) -> list[tuple[int, Image.Image]]:
    """PDF -> 逐页图。pages 为 1 起页码列表，None=全部。"""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(path))
    n = len(doc)
    idxs = [i - 1 for i in pages] if pages else list(range(n))
    scale = dpi / 72.0
    out: list[tuple[int, Image.Image]] = []
    for i in idxs:
        if i < 0 or i >= n:
            continue
        bitmap = doc[i].render(scale=scale)
        out.append((i, bitmap.to_pil().convert("RGB")))
    return out
