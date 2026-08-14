"""PaddleOCR-VL 后端 / PaddleOCR-VL backend —— OCR markdown + Spotting 原生行框几何。

移植自 ocr_verify/PaddleOCR_VL/test_paddlevl_pipeline.py。两次生成：`OCR:` 出全页 markdown，
`Spotting:` 出「每行文本 + 8 个 <|LOC_n|>」→ 解析成行级 text blocks（像素 bbox）。
该模型为固定识别任务、不做视觉区域分类，故不派生 table/formula/figure ROI（rois 留空）。
Ported from the verified pipeline. Blocks come from Spotting line boxes; no visual-region ROIs.

依赖 / deps: pip install "agentic-ocr[paddleocr-vl]" —— transformers 4.55–4.57（本机在 `ov_env_py312` 运行）。
两个 shim 必需：create_causal_mask kwarg 改名 + 强制 use_cache=True（否则 0.26 tok/s 灾难）。
"""
from __future__ import annotations

import re

from ..core.registry import register_backend
from ..core.types import BBox, Block, BlockType, PageResult
from ..utils.hardware import pick_device
from .base import OCRBackend

OCR_PROMPT = "OCR:"
SPOTTING_PROMPT = "Spotting:"
_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")


def _install_causal_mask_shim() -> None:
    """tf4.55 的 bundled modeling 用 create_causal_mask(inputs_embeds=...)，
    tf4.57 改名 input_embeds；加载前打补丁做 kwarg 转换。"""
    import transformers.masking_utils as mu
    if getattr(mu.create_causal_mask, "_aocr_shim", False):
        return
    _orig = mu.create_causal_mask

    def _patched(*args, **kwargs):
        if "inputs_embeds" in kwargs and "input_embeds" not in kwargs:
            kwargs["input_embeds"] = kwargs.pop("inputs_embeds")
        return _orig(*args, **kwargs)

    _patched._aocr_shim = True
    mu.create_causal_mask = _patched


@register_backend("paddleocr_vl")
class PaddleocrVlBackend(OCRBackend):
    name = "paddleocr_vl"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.device = pick_device(self.config.device)
        model_dir = self.options.get("model_path") or self.options.get(
            "model_id", "PaddlePaddle/PaddleOCR-VL")
        dtype = torch.bfloat16 if self.device in ("xpu", "cuda") else torch.float32

        _install_causal_mask_shim()                          # shim 1：必须在加载前
        self._proc = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=dtype, trust_remote_code=True)
        self._model = model.to(self.device).eval()
        self._model.config.use_cache = True                  # shim 2：强制 KV cache
        self._model.generation_config.use_cache = True
        self._torch = torch
        self._max_new = int(self.options.get("max_new", 4096))
        mp = self._proc.image_processor.min_pixels
        self._min_pixels = mp
        self._ocr_max_pixels = int(self.options.get("ocr_max_pixels", 1280 * 28 * 28))
        self._spot_max_pixels = int(self.options.get("spot_max_pixels", 2048 * 28 * 28))
        self._tasks = self.options.get("tasks", ["md", "spot"])

    def _generate(self, image, prompt: str, max_pixels: int, keep_special: bool) -> str:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        inputs = self._proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": self._min_pixels,
                                    "longest_edge": max_pixels}},
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)

        with self._torch.no_grad():
            gen = self._model.generate(
                **inputs, max_new_tokens=self._max_new, do_sample=False, use_cache=True)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        return self._proc.batch_decode(
            trimmed, skip_special_tokens=not keep_special,
            clean_up_tokenization_spaces=False)[0]

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        w, h = image.size
        markdown = ""
        blocks: list[Block] = []

        if "md" in self._tasks:
            markdown = self._generate(
                image, OCR_PROMPT, self._ocr_max_pixels, keep_special=False).strip()
        if "spot" in self._tasks:
            spot = self._generate(
                image, SPOTTING_PROMPT, self._spot_max_pixels, keep_special=True)
            blocks = _parse_spotting(spot, w, h)
        if not markdown and blocks:                          # 兜底：无 md 则拼行
            markdown = "\n".join(b.text for b in blocks if b.text)

        return PageResult(
            index=page_index, width=w, height=h, markdown=markdown, blocks=blocks)


def _parse_spotting(text: str, w: int, h: int) -> list[Block]:
    """每行「文本 + 8 个 <|LOC_n|>」→ text block（LOC 0-1000 归一化 → 像素包围盒）。"""
    blocks: list[Block] = []
    for i, line in enumerate(text.splitlines()):
        nums = [int(x) for x in _LOC_RE.findall(line)]
        if len(nums) < 8:
            continue
        xs = [nums[2 * k] / 1000.0 * w for k in range(4)]
        ys = [nums[2 * k + 1] / 1000.0 * h for k in range(4)]
        bbox = BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
        txt = _LOC_RE.sub("", line).strip()
        blocks.append(Block(type=BlockType.text, text=txt, bbox=bbox, order=i))
    return blocks
