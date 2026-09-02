"""编排层 / orchestration —— 质量级联、批量并行、多节点分派、异步任务。

All the "how to run OCR at scale" logic lives here so that backends stay thin
(one page in, one PageResult out) and the engine stays a facade.
"""
from __future__ import annotations

from .batch import BatchRunner
from .cascade import CascadeRunner
from .cluster import ClusterCoordinator, NodeClient
from .jobs import Job, JobStore

__all__ = ["CascadeRunner", "BatchRunner", "ClusterCoordinator", "NodeClient",
           "Job", "JobStore"]
