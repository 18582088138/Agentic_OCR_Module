"""门面 / facade —— 把 config、后端、IO 串成一次 OCR 调用。

用法 / usage:
    from agentic_ocr import OCRModule, OCRRequest
    mod = OCRModule()                       # 按 configs/config.yaml 选后端
    res = mod.process("paper.pdf")          # 或 OCRRequest(...)
    print(res.markdown)                     # 产物见 res.meta["files"]
"""
from __future__ import annotations

import time
from pathlib import Path

from .core.config import Config, load_config
from .core.registry import create_backend
from .core.types import OCRRequest, OCRResult
from .io import exporter, loader
from . import backends as _backends  # noqa: F401  —— 确保 dummy 已注册


class OCRModule:
    """一次实例化只加载一个后端 / one backend per instance."""

    def __init__(self, config: Config | str | None = None):
        if isinstance(config, Config):
            self.config = config
        else:
            self.config = load_config(config)
        self.backend = create_backend(self.config)

    def process(self, request: OCRRequest | str, out_dir: str | None = None) -> OCRResult:
        """处理一次请求：解析输入 -> 逐页推理 -> 组装 -> 导出。"""
        if isinstance(request, str):
            request = OCRRequest(path=request)

        t0 = time.perf_counter()
        pages = loader.load_pages(request, dpi=self.config.pdf_dpi)
        self.backend.ensure_loaded()

        page_results = []
        for idx, img in pages:
            pr = self.backend.infer_image(img, idx)
            pr.width, pr.height = img.size          # 以真实像素为准 / trust real size
            page_results.append(pr)

        markdown = "\n\n".join(pr.markdown for pr in page_results)
        source = request.filename or request.path or "inline"
        result = OCRResult(
            source=source,
            data_type=request.data_type,
            backend=self.config.backend,
            device=getattr(self.backend, "device", self.config.device),
            markdown=markdown,
            pages=page_results,
            elapsed_s=round(time.perf_counter() - t0, 2),
        )

        out = Path(out_dir or self.config.output_dir) / Path(source).stem
        save_roi = request.save_roi and self.config.save_roi
        result.meta["files"] = exporter.export(result, pages, out, save_roi=save_roi)
        return result
