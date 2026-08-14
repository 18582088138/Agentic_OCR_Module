"""dummy 后端 / dummy backend —— 零依赖，供离线自测整条流水线（无需任何模型权重）。

Dependency-free backend that exercises the full pipeline (paging, contract, ROI crop,
export) offline. Not for real OCR.
"""
from __future__ import annotations

from ..core.registry import register_backend
from ..core.types import BBox, Block, BlockType, PageResult, ROI, ROIType
from .base import OCRBackend


@register_backend("dummy")
class DummyBackend(OCRBackend):
    name = "dummy"

    def load(self) -> None:
        self.device = "cpu"

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        w, h = image.size
        text = f"[dummy] page {page_index} ({w}x{h})"
        block = Block(
            type=BlockType.text, text=text,
            bbox=BBox(x0=0, y0=0, x1=w, y1=h // 4), order=0,
        )
        # 造一个 figure ROI，验证截图/回填链路。A fake ROI to exercise cropping.
        roi = ROI(
            type=ROIType.figure,
            bbox=BBox(x0=0, y0=h // 2, x1=w // 2, y1=h),
            order=1,
        )
        return PageResult(
            index=page_index, width=w, height=h,
            markdown=f"# Page {page_index}\n\n{text}\n",
            blocks=[block], rois=[roi],
        )
