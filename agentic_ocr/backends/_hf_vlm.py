"""HF transformers 系 VLM 后端的共同骨架 / shared skeleton for HF VLM backends.

`glmocr` 与 `paddleocr_vl` 的加载与生成路径原先逐行同构（各约 35 行）：
    pick_device -> 解析权重目录 -> 选 dtype -> AutoProcessor + AutoModel -> .to().eval()
    -> apply_chat_template -> 剔除 token_type_ids -> no_grad generate -> 按输入长度切 -> decode
本模块把这串收敛成一处，子类只声明「用哪个 Auto 类、默认权重是什么」，
模型特有的补丁走 `_pre_load` / `_post_load` 钩子。

⚠️ dtype 用 **bfloat16**（不是 fp16）—— 这两个模型实测都按 bf16 发布/验证。
Note: bf16, not fp16 — that is what both models were verified with.
"""
from __future__ import annotations

from ..core.types import PageResult
from ..utils.hardware import pick_device
from .base import OCRBackend


class HFVlmBackend(OCRBackend):
    """HF VLM 后端基类。子类通常只需声明下面三个类属性 + 实现 infer_image。"""

    # 权重目录缺省值：config 的 model_path > model_id > 这个
    default_model_id: str = ""
    # transformers 里的 Auto 类名。GLM-OCR 用图文类，PaddleOCR-VL 用 CausalLM。
    auto_class: str = "AutoModelForImageTextToText"
    trust_remote_code: bool = False

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        import torch
        import transformers

        self.device = pick_device(self.config.device)
        model_dir = str(self.options.get("model_path")
                        or self.options.get("model_id", self.default_model_id))
        if not model_dir:
            raise RuntimeError(
                f"{self.name}: 未配置权重目录 / set config.{self.name}.model_path "
                f"或 model_id")
        dtype = torch.bfloat16 if self.device in ("xpu", "cuda") else torch.float32

        self._pre_load()                     # 钩子：需要在 from_pretrained 之前打的补丁

        auto_model = getattr(transformers, self.auto_class)
        kw = {"trust_remote_code": True} if self.trust_remote_code else {}
        self._proc = transformers.AutoProcessor.from_pretrained(model_dir, **kw)
        model = auto_model.from_pretrained(model_dir, dtype=dtype, **kw)
        self._model = model.to(self.device).eval()
        self._torch = torch
        self._max_new = int(self.options.get("max_new", 4096))

        self._post_load()                    # 钩子：加载后要改的模型属性（如 use_cache）

    def _pre_load(self) -> None:
        """加载前钩子（默认空）。Pre-load hook, e.g. monkeypatching transformers."""

    def _post_load(self) -> None:
        """加载后钩子（默认空）。Post-load hook, e.g. forcing model.config flags."""

    # -------------------------------------------------------------- generate
    def generate(self, image, prompt: str, *, keep_special: bool = False,
                 images_kwargs: dict | None = None, **gen_kwargs) -> str:
        """单图 + 单指令 -> 解码后的文本 / one image + one prompt -> decoded text.

        `keep_special=True` 保留特殊 token（PaddleOCR-VL 的 Spotting 需要 `<|LOC_n|>`）。
        `images_kwargs` 透传给 processor（用于按任务控制像素上限）。
        """
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        tpl_kwargs = {"images_kwargs": images_kwargs} if images_kwargs else {}
        inputs = self._proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", **tpl_kwargs,
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)   # 这两个模型都不吃此字段 / rejected by both

        with self._torch.no_grad():
            gen = self._model.generate(
                **inputs, max_new_tokens=self._max_new, do_sample=False, **gen_kwargs)
        # 只取新生成的部分：generate 返回的是 prompt+completion / strip the prompt
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        return self._proc.batch_decode(
            trimmed, skip_special_tokens=not keep_special,
            clean_up_tokenization_spaces=False)[0]

    # 子类必须实现 infer_image；这里不给默认，避免"看起来能用其实没实现"。
    def infer_image(self, image, page_index: int = 0) -> PageResult:  # pragma: no cover
        raise NotImplementedError
