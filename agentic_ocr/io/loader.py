"""输入解析 / input loading —— 图片或 PDF -> 逐页 PIL 图像。

Image or PDF -> list of (page_index, PIL.Image). PDF 用 pypdfium2 栅格化。
"""
from __future__ import annotations

import base64
import io as _io
import threading
from pathlib import Path

from PIL import Image

from ..core.types import OCRRequest

# PDFium **不是线程安全的**：批量并行时多个线程同时开/渲 PDF 会直接把进程打挂
# （`bad_variant_access was thrown in -fno-exceptions mode`，C++ 层崩溃，抓不到）。
# 所有 pypdfium2 调用都必须串行化。图片路径不受影响。
# PDFium is not thread-safe; concurrent rendering hard-crashes the process. Serialize it.
_PDF_LOCK = threading.Lock()

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# 批量输入可接受的扩展名 / accepted inputs for folder batches
INPUT_SUFFIXES = IMAGE_SUFFIXES | {".pdf"}


def collect_inputs(path: str | Path, recursive: bool = True) -> list[Path]:
    """把「文件或文件夹」统一展开成待处理文件列表 / expand a file-or-folder into inputs.

    目录：按扩展名过滤（图片 + PDF），排序稳定（便于复现与分片）；
    单文件：原样返回（即便扩展名不在白名单，让下游 load_pages 给出精确报错）。
    Folder -> filtered, stably-sorted file list; single file -> itself.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"输入不存在 / input not found: {p}")
    if p.is_file():
        return [p]
    it = p.rglob("*") if recursive else p.glob("*")
    files = [f for f in it if f.is_file() and f.suffix.lower() in INPUT_SUFFIXES]
    return sorted(files, key=lambda f: str(f).lower())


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
    """PDF -> 逐页图。pages 为 1 起页码列表，None=全部。

    整段持 `_PDF_LOCK`：PDFium 非线程安全，批量并行下并发渲染会让进程直接崩溃。
    渲染出的 PIL 图已与 PDFium 无关，出锁后随便并行处理。
    """
    import pypdfium2 as pdfium

    with _PDF_LOCK:
        doc = pdfium.PdfDocument(str(path))
        try:
            n = len(doc)
            idxs = [i - 1 for i in pages] if pages else list(range(n))
            scale = dpi / 72.0
            out: list[tuple[int, Image.Image]] = []
            for i in idxs:
                if i < 0 or i >= n:
                    continue
                bitmap = doc[i].render(scale=scale)
                # to_pil() 后再 copy 一份，切断与 PDFium 缓冲区的关联（出锁即安全）
                out.append((i, bitmap.to_pil().convert("RGB").copy()))
            return out
        finally:
            doc.close()
