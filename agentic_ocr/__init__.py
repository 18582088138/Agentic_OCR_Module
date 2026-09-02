"""Agentic OCR Module —— 轻量、可插拔、可本地部署的 OCR 功能模块。

Lightweight, pluggable, locally-deployable OCR module.

设计要点 / design:
- 运行时**只加载一个** OCR 后端（由 config 选定）；多后端通过 pyproject extras 隔离安装。
- 统一数据契约 :class:`OCRResult`（Markdown + JSON + ROI 截图）。
- 既是 Python 库（``OCRModule``），也可起 FastAPI 服务（``server``）与 NiceGUI（``gui``）。
"""
from __future__ import annotations

from .core.types import (
    OCRRequest,
    OCRResult,
    PageResult,
    Block,
    ROI,
    BBox,
    DataType,
    BlockType,
    ROIType,
    QualityReport,
    Verdict,
    BatchRequest,
    BatchResult,
    FileResult,
    JobStatus,
)
from .core.config import Config, load_config
from .engine import OCRModule

__all__ = [
    "OCRModule",
    "Config",
    "load_config",
    "OCRRequest",
    "OCRResult",
    "PageResult",
    "Block",
    "ROI",
    "BBox",
    "DataType",
    "BlockType",
    "ROIType",
    "QualityReport",
    "Verdict",
    "BatchRequest",
    "BatchResult",
    "FileResult",
    "JobStatus",
]

__version__ = "0.0.1"
