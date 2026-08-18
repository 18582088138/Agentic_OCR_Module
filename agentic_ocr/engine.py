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
from typing import Callable, Optional

from .core.config import Config, load_config
from .core.registry import create_backend
from .core.types import OCRRequest, OCRResult
from .io import exporter, loader
from . import backends as _backends  # noqa: F401  —— 确保 dummy 已注册

# 进度回调签名 / progress callback: (stage, done, total)
#   stage 依次为：
#     "load"   —— 开始加载模型权重（done=0）
#     "infer"  —— 加载完成、推理开始（done=0；load↔infer 的时间差=模型加载耗时）
#     "page"   —— 完成第 done/total 页推理
#     "export" —— 开始导出 md/json/ROI（done=total；infer↔export 的时间差=推理耗时）
ProgressFn = Callable[[str, int, int], None]


class OCRModule:
    """一次实例化只加载一个后端 / one backend per instance."""

    def __init__(self, config: Config | str | None = None):
        if isinstance(config, Config):
            self.config = config
        else:
            self.config = load_config(config)
        self.backend = create_backend(self.config)

    def process(self, request: OCRRequest | str, out_dir: str | None = None,
                on_progress: Optional[ProgressFn] = None) -> OCRResult:
        """处理一次请求：解析输入 -> 逐页推理 -> 组装 -> 导出。

        on_progress(stage, done, total) 可选：用于 GUI/CLI 显示进度（见 ProgressFn）。
        """
        if isinstance(request, str):
            request = OCRRequest(path=request)

        def _report(stage: str, done: int, total: int) -> None:
            if on_progress is not None:
                try:
                    on_progress(stage, done, total)
                except Exception:      # 进度回调不该影响主流程 / never let UI break OCR
                    pass

        t0 = time.perf_counter()
        pages = loader.load_pages(request, dpi=self.config.pdf_dpi)
        total = len(pages)

        _report("load", 0, total)               # 开始加载模型（首次较慢）
        self.backend.ensure_loaded()
        _report("infer", 0, total)               # 加载完成、推理开始（切分两段耗时的边界）

        page_results = []
        for k, (idx, img) in enumerate(pages, start=1):
            pr = self.backend.infer_image(img, idx)
            pr.width, pr.height = img.size          # 以真实像素为准 / trust real size
            page_results.append(pr)
            _report("page", k, total)            # 已完成第 k/total 页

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

        _report("export", total, total)         # 导出 md/json/ROI
        out = Path(out_dir or self.config.output_dir) / Path(source).stem
        save_roi = request.save_roi and self.config.save_roi
        result.meta["files"] = exporter.export(result, pages, out, save_roi=save_roi)
        return result
