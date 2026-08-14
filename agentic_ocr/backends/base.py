"""后端抽象接口 / backend interface.

一个进程只实例化并加载**一个**后端。后端只需实现"单页 PIL 图 -> PageResult"；
多页/PDF 展开、ROI 截图、落盘由上层 engine/io 统一处理，保持后端精简。
One backend per process. A backend only turns a single PIL page into a PageResult;
paging, ROI cropping and export are handled by the engine/io layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..core.config import Config

if TYPE_CHECKING:  # 避免核心层 import 时拉入 PIL 类型
    from PIL.Image import Image
    from ..core.types import PageResult


class OCRBackend(ABC):
    """所有 OCR 后端的统一接口 / unified backend interface."""

    name: str = "base"

    def __init__(self, config: Config):
        self.config = config
        self.options = config.backend_options()
        self.device: str = config.device
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """把模型权重加载到设备（应幂等）。Load weights (idempotent)."""

    @abstractmethod
    def infer_image(self, image: "Image", page_index: int = 0) -> "PageResult":
        """对单页 PIL 图做 OCR，返回 PageResult。OCR one page image."""

    def ensure_loaded(self) -> None:
        """首次使用前确保已加载。Load once, lazily."""
        if not self._loaded:
            self.load()
            self._loaded = True
