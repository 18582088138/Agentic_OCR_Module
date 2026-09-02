"""质量级联 / quality cascade —— 主后端打底，质量不足的那页才回退备用后端。

流程 / flow（逐页，批为单位调后端）:
    主后端 infer_batch -> 每页质检 -> verdict==poor 的页收集起来 -> 懒加载备用后端重跑这些页
    -> 与主后端结果比分取优 -> 记录 backend_used / fallback_pages

默认组合：主 `ppocr`（PP-OCRv6+OpenVINO，~1.5s/页）+ 备用 `mineru` pipeline（~29s/页，但带
版面/表格/ROI）。为什么不整篇回退：备用后端慢一个量级，整卷都走它就没意义了；`max_pages_ratio`
再兜一层，防止「整份文档都很差」时把慢路径跑满。
Only poor pages are re-run by the backup; `max_pages_ratio` caps how much of a document may
take the slow path.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from ..core.config import Config
from ..core.types import PageResult, QualityReport, Verdict
from ..quality import QualityJudge

logger = logging.getLogger("agentic_ocr.cascade")

ProgressFn = Callable[[str, int, int], None]


class CascadeRunner:
    """把「主后端 + 质检 + 备用后端回退」编排成一次逐页推理 / orchestrates one document."""

    def __init__(self, primary: Any, config: Config,
                 judge: QualityJudge | None = None,
                 fallback_factory: Optional[Callable[[], Any]] = None):
        self.primary = primary
        self.config = config
        self.judge = judge if judge is not None else QualityJudge(config.quality)
        # 注入点：测试用假后端；默认用注册表按 config.fallback.backend 造。
        self._factory = fallback_factory or self._default_factory
        self._fallback: Any = None
        self._fallback_failed = False
        self._lock = threading.Lock()      # 同一后端实例不可并发推理（GPU 非线程安全）

    # ---------------------------------------------------------------- public
    def run(self, pages: list[tuple[int, Any]], *, batch_size: int = 1,
            on_progress: Optional[ProgressFn] = None) -> tuple[list[PageResult], dict]:
        """跑完一份文档的所有页 / process every page of one document.

        返回 (page_results, meta)；meta 含 fallback_pages / quality 统计。
        """
        total = len(pages)
        results: list[PageResult] = []
        step = max(1, int(batch_size or 1))

        # ① 主后端逐批推理 + 逐页质检
        for start in range(0, total, step):
            chunk = pages[start:start + step]
            with self._lock:
                prs = self.primary.infer_batch(chunk)
            for (idx, img), pr in zip(chunk, prs):
                pr.width, pr.height = img.size          # 以真实像素为准 / trust real size
                pr.backend_used = getattr(self.primary, "name", self.config.backend)
                pr.quality = self.judge.judge(pr)
                results.append(pr)
            if on_progress:
                _safe(on_progress, "page", min(start + step, total), total)

        # ② 挑出质量不足的页 / pick pages worth re-running
        poor = [i for i, pr in enumerate(results)
                if pr.quality is not None and pr.quality.verdict == Verdict.poor]
        meta: dict = {
            "fallback_pages": [],
            "quality_scores": [pr.quality.score if pr.quality else None for pr in results],
        }
        fcfg = self.config.fallback
        if not poor or not fcfg.enabled:
            return results, meta

        cap = max(1, int(round(total * float(fcfg.max_pages_ratio))))
        if len(poor) > cap:
            logger.warning("质量不足页数 %d 超过上限 %d（max_pages_ratio=%.2f），只回退最差的 %d 页 / "
                           "capping fallback", len(poor), cap, fcfg.max_pages_ratio, cap)
            meta["fallback_capped"] = {"poor": len(poor), "cap": cap}
            poor.sort(key=lambda i: results[i].quality.score)
            poor = poor[:cap]

        backup = self._get_fallback()
        if backup is None:
            meta["fallback_skipped"] = "备用后端不可用 / fallback backend unavailable"
            return results, meta

        # ③ 只对这些页重跑备用后端，并与主后端结果比分取优 / re-run and keep the better one
        if on_progress:
            _safe(on_progress, "fallback", 0, len(poor))
        for k, i in enumerate(sorted(poor), start=1):
            idx, img = pages[i]
            t0 = time.perf_counter()
            try:
                with self._lock:
                    pr2 = backup.infer_image(img, idx)
            except Exception as e:      # noqa: BLE001 —— 回退失败保留主后端结果，不打断
                logger.warning("备用后端第 %d 页失败，保留主后端结果 / fallback failed: %s: %s",
                               idx, type(e).__name__, e)
                if on_progress:
                    _safe(on_progress, "fallback", k, len(poor))
                continue
            pr2.width, pr2.height = img.size
            pr2.backend_used = getattr(backup, "name", fcfg.backend)
            pr2.quality = self.judge.judge(pr2)
            old = results[i]
            if _score(pr2.quality) >= _score(old.quality):
                results[i] = pr2
                meta["fallback_pages"].append(idx)
                logger.info("第 %d 页已由 %s 回退接管 / page taken over by fallback "
                            "(%s -> %s, %.1fs)", idx, pr2.backend_used,
                            _score(old.quality), _score(pr2.quality),
                            time.perf_counter() - t0)
            else:
                meta.setdefault("fallback_rejected", []).append(idx)
            if on_progress:
                _safe(on_progress, "fallback", k, len(poor))

        if fcfg.unload_after and self._fallback is not None:
            try:
                self._fallback.unload()
            except Exception:      # noqa: BLE001
                pass
            self._fallback = None
        return results, meta

    def summarize(self, results: list[PageResult]) -> QualityReport | None:
        """整篇质量结论（最差页）/ document-level verdict."""
        return QualityJudge.summarize([r.quality for r in results if r.quality])

    # --------------------------------------------------------------- internal
    def _default_factory(self) -> Any:
        """按 config.fallback.backend 造后端 —— 复用现成注册表，不另写加载逻辑。"""
        from ..core.registry import create_backend
        return create_backend(self.config.for_backend(self.config.fallback.backend))

    def _get_fallback(self) -> Any:
        """懒加载备用后端（首次触发才载权重，避免与主后端常驻抢显存）。失败后不再重试。"""
        if self._fallback is not None or self._fallback_failed:
            return self._fallback
        name = self.config.fallback.backend
        try:
            logger.info("加载备用后端 / loading fallback backend: %s", name)
            backup = self._factory()
            backup.ensure_loaded()
        except Exception as e:      # noqa: BLE001
            self._fallback_failed = True
            logger.warning("备用后端不可用，全程使用主后端 / fallback unavailable: %s: %s",
                           type(e).__name__, e)
            return None
        self._fallback = backup
        return backup


def _score(q: QualityReport | None) -> int:
    return q.score if q is not None else 0


def _safe(fn: ProgressFn, stage: str, done: int, total: int) -> None:
    try:
        fn(stage, done, total)
    except Exception:      # noqa: BLE001 —— 进度回调不该影响主流程
        pass
