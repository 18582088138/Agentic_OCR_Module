"""质量判定 / quality gate —— 给主后端的输出打分，决定是否回退备用后端。

纯规则、零模型、毫秒级（见 `heuristic`）。Rule-only, no model, sub-millisecond.
"""
from __future__ import annotations

from .judge import QualityJudge

__all__ = ["QualityJudge"]
