"""质检门面 / quality-gate facade —— 规则打分，决定该页要不要回退备用后端。

流程 / flow:
    heuristic.score_page() -> score；score < threshold 判 poor -> 触发 fallback 后端。
    `enabled=False` 时恒定 good（等于关掉级联）。

**不接 LLM**：实测轻量判官（0.6B/1.5B）对乱码一律给 90–95 分、毫无判别力，要 ~4B 才可用，
而那个体量与耗时抵消了走轻量 CV 路线的意义 —— 质量真不够时本来就有备用后端兜底。
No LLM judge by design: it would defeat the point of a lightweight CV pipeline.

设计原则：**质检永远不抛异常**。任何失败都降级并把原因写进 issues —— OCR 主流程不受影响。
The gate never raises; failures degrade to "good" and are recorded in `issues`.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from ..core.config import QualityConfig
from ..core.types import QualityReport, Verdict
from . import heuristic

logger = logging.getLogger("agentic_ocr.quality")


class QualityJudge:
    """按 config.quality 组装的质检器 / configured quality gate."""

    def __init__(self, config: QualityConfig | None = None):
        self.config = config or QualityConfig()

    # ---------------------------------------------------------------- public
    def judge(self, page) -> QualityReport:
        """对一页结果打分 / score one PageResult. 永不抛异常。"""
        cfg = self.config
        if not cfg.enabled:
            return QualityReport(score=100, verdict=Verdict.good, judge="none")

        t0 = time.perf_counter()
        try:
            score, issues = heuristic.score_page(page)
        except Exception as e:            # noqa: BLE001 —— 连规则都炸了也不能打断 OCR
            logger.warning("启发式质检异常 / heuristic failed: %s", e)
            return QualityReport(score=100, verdict=Verdict.good, judge="none",
                                 issues=[f"质检异常已跳过 / gate error: {type(e).__name__}"])

        return QualityReport(
            score=score,
            verdict=Verdict.good if score >= cfg.threshold else Verdict.poor,
            issues=issues, judge="heuristic",
            elapsed_s=round(time.perf_counter() - t0, 3))

    @staticmethod
    def summarize(reports: list[QualityReport]) -> Optional[QualityReport]:
        """把逐页报告汇总成整篇结论（取最差的一页）/ worst-page summary."""
        real = [r for r in reports if r is not None]
        if not real:
            return None
        worst = min(real, key=lambda r: r.score)
        poor_n = sum(1 for r in real if r.verdict == Verdict.poor)
        issues = list(worst.issues)
        if poor_n:
            issues.insert(0, f"{poor_n}/{len(real)} 页质量不足 / poor pages")
        return QualityReport(score=worst.score, verdict=worst.verdict, issues=issues[:8],
                             judge=worst.judge,
                             elapsed_s=round(sum(r.elapsed_s for r in real), 3))
