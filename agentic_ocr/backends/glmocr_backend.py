"""GLM-OCR 后端 / GLM-OCR backend —— 纯 VLM 全页 OCR，出 markdown（无坐标几何）。

移植自 ocr_verify/GLM_OCR/test_glmocr_pipeline.py。GLM-OCR OCR 质量高但**不产坐标**，
故 blocks/rois 为空、只填 markdown（与该模型能力一致）。
Ported from the verified pipeline. GLM-OCR yields clean full-page markdown but no boxes.

加载与生成的样板在 `_hf_vlm.HFVlmBackend`（与 paddleocr_vl 共用）；本文件只留 GLM 特有的
Auto 类选择、默认权重与官方指令。

依赖 / deps: pip install "agentic-ocr[glmocr]" —— **transformers>=5.0**（与 mineru/paddle 的 tf4.x 互斥；
本机在 conda `test_py312` 运行）。config.glmocr: model_path / model_id / device / max_new。
"""
from __future__ import annotations

from ..core.registry import register_backend
from ..core.types import PageResult
from ._hf_vlm import HFVlmBackend

# 官方限定的全页 OCR 指令 / official full-page OCR instruction
OCR_PROMPT = "Text Recognition:"


@register_backend("glmocr")
class GlmOcrBackend(HFVlmBackend):
    name = "glmocr"
    default_model_id = "zai-org/GLM-OCR"
    auto_class = "AutoModelForImageTextToText"

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        md = self.generate(image, OCR_PROMPT).strip()
        w, h = image.size
        # GLM-OCR 无坐标 -> 只填 markdown / no geometry
        return PageResult(index=page_index, width=w, height=h, markdown=md)
