"""门面 / facade —— 把 config、后端、质检级联、IO 串成一次（或一批）OCR 调用。

用法 / usage:
    from agentic_ocr import OCRModule, OCRRequest, BatchRequest
    mod = OCRModule()                       # 按 configs/config.yaml 选后端
    res = mod.process("paper.pdf")          # 单文件；产物见 res.meta["files"]
    bat = mod.process_batch(BatchRequest(dir="./papers"))   # 文件夹批量（并行）

所有「和 OCR 有关的处理」都在这一层之下完成：输入展开、分页栅格化、逐页推理、质量判定、
不合格页回退备用后端、ROI 裁剪、md/html/json 导出。调用方只管给输入、拿结果。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from .core.config import Config, load_config
from .core.registry import create_backend
from .core.types import BatchRequest, BatchResult, OCRRequest, OCRResult
from .io import exporter, loader
from .pipeline.batch import BatchRunner
from .pipeline.cascade import CascadeRunner
from .pipeline.cluster import ClusterCoordinator
from .quality import QualityJudge
from . import backends as _backends  # noqa: F401  —— 确保 dummy 已注册

# 进度回调签名 / progress callback: (stage, done, total)
#   stage 依次为：
#     "load"     —— 开始加载模型权重（done=0）
#     "infer"    —— 加载完成、推理开始（load↔infer 的时间差=模型加载耗时）
#     "page"     —— 完成第 done/total 页推理（含该页质检）
#     "fallback" —— 质量不足的页正由备用后端重跑（done/total 为回退页计数）
#     "export"   —— 开始导出 md/html/json/ROI
ProgressFn = Callable[[str, int, int], None]


class OCRModule:
    """一次实例化加载一个主后端；备用后端按需懒加载 / one primary backend per instance."""

    def __init__(self, config: Config | str | None = None):
        if isinstance(config, Config):
            self.config = config
        else:
            self.config = load_config(config)
        self.backend = create_backend(self.config)
        self.judge = QualityJudge(self.config.quality)
        # 级联器复用同一后端实例与同一把推理锁 -> 批量并发时不会踩到 GPU 线程安全问题。
        self.cascade = CascadeRunner(self.backend, self.config, judge=self.judge)
        self.coordinator = ClusterCoordinator(self.config.cluster)

    # ------------------------------------------------------------------ 单文件
    def process(self, request: OCRRequest | str, out_dir: str | None = None,
                on_progress: Optional[ProgressFn] = None,
                batch_size: int | None = None,
                out_subdir: str | None = None) -> OCRResult:
        """处理一次请求：解析输入 -> 逐页推理+质检(+回退) -> 组装 -> 导出。

        产物落 `<out_dir>/<out_subdir>`；`out_subdir` 缺省取输入文件名（不含扩展名）。
        批量调用会显式传 `out_subdir`（保证同名文件不互相覆盖），否则会多套一层同名目录。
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
        _report("infer", 0, total)               # 加载完成、推理开始（两段耗时的边界）

        bs = int(batch_size or self.config.parallel.batch_size or 1)
        page_results, cascade_meta = self.cascade.run(
            pages, batch_size=bs, on_progress=_report)

        markdown = "\n\n".join(pr.markdown for pr in page_results)
        source = request.filename or request.path or "inline"
        result = OCRResult(
            source=source,
            data_type=request.data_type,
            backend=self.config.backend,
            device=getattr(self.backend, "device", self.config.device),
            markdown=markdown,
            pages=page_results,
            quality=self.cascade.summarize(page_results),
            elapsed_s=round(time.perf_counter() - t0, 2),
        )
        result.meta.update(cascade_meta)

        _report("export", total, total)         # 导出 md/html/json/ROI
        out = (Path(out_dir or self.config.output_dir)
               / (out_subdir if out_subdir is not None else Path(source).stem))
        save_roi = request.save_roi and self.config.save_roi
        result.meta["files"] = exporter.export(
            result, pages, out, save_roi=save_roi, export_cfg=self.config.export)
        return result

    # -------------------------------------------------------------------- 批量
    def batch_runner(self) -> BatchRunner:
        """构造批量执行器（复用本实例的后端与集群协调者）/ build the batch runner."""
        return BatchRunner(self, self.config, coordinator=self.coordinator)

    def process_batch(self, request: BatchRequest | str,
                      out_dir: str | None = None,
                      on_progress: Optional[Callable[[int, int, str], None]] = None,
                      ) -> BatchResult:
        """处理一个文件夹/一组文件：并行跑完并出汇总产物（summary.json + index.html）。"""
        if isinstance(request, str):
            request = BatchRequest(dir=request)
        out = Path(out_dir or self.config.output_dir) / "batch"
        return self.batch_runner().run(request, out, on_progress=on_progress)
