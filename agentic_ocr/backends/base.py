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

    # 是否实现了**真**批推理（一次调用吃多页）。默认 False -> 上层按单页循环。
    # Whether infer_batch() is a real batched call rather than a loop.
    supports_batch: bool = False

    def infer_batch(self, pages: list[tuple[int, "Image"]]) -> list["PageResult"]:
        """一批页 [(page_index, img), ...] -> [PageResult, ...]（顺序与入参一致）。

        默认实现就是逐页循环——对不支持真批的后端零行为差异。支持真批的后端（如 MinerU 的
        ``do_parse`` 天然吃 list）应覆写本方法并把 ``supports_batch`` 置 True。
        Default is a plain loop; batching backends override this.
        """
        return [self.infer_image(img, idx) for idx, img in pages]

    def unload(self) -> None:
        """释放权重与显存（可选实现）/ free weights and device memory (optional)."""
        self._loaded = False

    def ensure_loaded(self) -> None:
        """首次使用前确保已加载。Load once, lazily."""
        if not self._loaded:
            self.load()
            self._loaded = True
