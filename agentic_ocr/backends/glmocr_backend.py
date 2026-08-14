"""GLM-OCR 后端 / GLM-OCR backend —— 纯 VLM 全页 OCR，出 markdown（无坐标几何）。

移植自 ocr_verify/GLM_OCR/test_glmocr_pipeline.py。GLM-OCR OCR 质量高但**不产坐标**，
故 blocks/rois 为空、只填 markdown（与该模型能力一致）。
Ported from the verified pipeline. GLM-OCR yields clean full-page markdown but no boxes.

依赖 / deps: pip install "agentic-ocr[glmocr]" —— **transformers>=5.0**（与 mineru/paddle 的 tf4.x 互斥；
本机在 conda `test_py312` 运行）。config.glmocr: model_path / model_id / device / max_new。
"""
from __future__ import annotations

from pathlib import Path

from ..core.registry import register_backend
from ..core.types import PageResult
from ..utils.hardware import pick_device
from .base import OCRBackend

# 官方限定的全页 OCR 指令 / official full-page OCR instruction
OCR_PROMPT = "Text Recognition:"


@register_backend("glmocr")
class GlmOcrBackend(OCRBackend):
    name = "glmocr"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = pick_device(self.config.device)
        model_dir = self.options.get("model_path") or self.options.get(
            "model_id", "zai-org/GLM-OCR")
        dtype = torch.bfloat16 if self.device in ("xpu", "cuda") else torch.float32

        self._proc = AutoProcessor.from_pretrained(str(model_dir))
        model = AutoModelForImageTextToText.from_pretrained(str(model_dir), dtype=dtype)
        self._model = model.to(self.device).eval()
        self._max_new = int(self.options.get("max_new", 4096))
        self._torch = torch

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": OCR_PROMPT},
            ],
        }]
        inputs = self._proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)          # 模型不吃此字段 / model rejects it

        with self._torch.no_grad():
            gen = self._model.generate(
                **inputs, max_new_tokens=self._max_new, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        md = self._proc.batch_decode(
            trimmed, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0].strip()

        w, h = image.size
        # GLM-OCR 无坐标 -> 只填 markdown / no geometry
        return PageResult(index=page_index, width=w, height=h, markdown=md)
