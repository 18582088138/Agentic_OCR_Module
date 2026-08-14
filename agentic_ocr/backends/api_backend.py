"""API 后端 / API backend —— 接 OpenAI-compatible 的 OCR/Omni/VLM 服务（需求 1）。

不加载本地权重；把图片以 base64 data-URL 发给远端 VLM，取回 markdown。无坐标几何。
No local weights; sends the image to a remote VLM and returns markdown (no geometry).

依赖 / deps: pip install "agentic-ocr[api]"。config.api: base_url / model / api_key_env / prompt。
"""
from __future__ import annotations

import base64
import io
import os

from ..core.registry import register_backend
from ..core.types import PageResult
from .base import OCRBackend

DEFAULT_PROMPT = (
    "请识别这张图片中的所有内容，按阅读顺序输出为 Markdown："
    "表格用 Markdown 表格、公式用 LaTeX、保留标题层级。仅输出识别到的内容，不要解释。"
)


@register_backend("api")
class ApiBackend(OCRBackend):
    name = "api"

    def load(self) -> None:
        from openai import OpenAI

        opts = self.options
        self._model = opts.get("model")
        if not self._model:
            raise RuntimeError("api.model 未配置 / set config.api.model")
        key_env = opts.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.environ.get(key_env) or opts.get("api_key")
        if not api_key:
            raise RuntimeError(f"缺少 API key：设置环境变量 {key_env} / missing API key")
        self._client = OpenAI(base_url=opts.get("base_url"), api_key=api_key)
        self._prompt = opts.get("prompt", DEFAULT_PROMPT)
        self._max_tokens = int(opts.get("max_tokens", 4096))
        self.device = "api"

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            max_tokens=self._max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": self._prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
        )
        md = (resp.choices[0].message.content or "").strip()
        w, h = image.size
        # API 后端无版面几何 / no layout geometry from a plain VLM API
        return PageResult(index=page_index, width=w, height=h, markdown=md)
