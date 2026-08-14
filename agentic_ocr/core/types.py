"""统一数据契约 / Unified data contract.

所有后端最终都产出 :class:`OCRResult`，上层（导出、服务、GUI、Agent）只认这一个 schema。
Every backend emits an :class:`OCRResult`; all consumers depend only on this schema.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DataType(str, Enum):
    """文档数据类型（需求 5：输出含"数据类型"）。Document category."""
    exam_paper = "exam_paper"          # 试卷
    academic_paper = "academic_paper"  # 论文
    report = "report"                  # 报表
    financial = "financial"            # 财务信息
    book = "book"                      # 书
    screenshot = "screenshot"          # 截图
    handwritten = "handwritten"        # 手写字
    generic = "generic"                # 一般文档
    unknown = "unknown"


class BlockType(str, Enum):
    """版面块类型 / layout block type."""
    title = "title"
    text = "text"
    table = "table"
    formula = "formula"
    figure = "figure"
    image = "image"
    chart = "chart"
    caption = "caption"
    header = "header"
    footer = "footer"
    list = "list"
    other = "other"


class ROIType(str, Enum):
    """需截取保存的区域类型 / cropped region type."""
    table = "table"
    formula = "formula"
    chart = "chart"
    figure = "figure"
    image = "image"


class BBox(BaseModel):
    """像素坐标框，左上为原点。Pixel bbox, top-left origin."""
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def as_int(self) -> tuple[int, int, int, int]:
        """(left, upper, right, lower) 供 PIL crop 使用。"""
        return (int(self.x0), int(self.y0), int(round(self.x1)), int(round(self.y1)))


class Block(BaseModel):
    """一个版面块：类型 + 文本 + 可选坐标/阅读序。A layout block."""
    type: BlockType = BlockType.text
    text: str = ""
    bbox: Optional[BBox] = None
    order: Optional[int] = None          # 阅读顺序 / reading order
    confidence: Optional[float] = None


class ROI(BaseModel):
    """感兴趣区域：表格/公式/图表/插图，需截图落盘（需求 5）。Region of interest."""
    type: ROIType
    bbox: BBox
    image_path: Optional[str] = None     # 截图落盘路径 / saved crop path
    caption: Optional[str] = None
    latex: Optional[str] = None          # 公式内容 / formula
    html: Optional[str] = None           # 表格内容 / table
    order: Optional[int] = None


class PageResult(BaseModel):
    """单页 OCR 结果 / per-page result."""
    index: int                           # 0 起页序 / 0-based page index
    width: int = 0
    height: int = 0
    markdown: str = ""
    blocks: list[Block] = Field(default_factory=list)
    rois: list[ROI] = Field(default_factory=list)


class OCRResult(BaseModel):
    """一次 OCR 任务的统一结果。Unified result of one OCR job."""
    source: str = ""                     # 输入标识（文件名等）
    data_type: DataType = DataType.unknown
    backend: str = ""
    device: str = ""
    markdown: str = ""                   # 全文 markdown（各页拼接）
    pages: list[PageResult] = Field(default_factory=list)
    elapsed_s: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)


class OCRRequest(BaseModel):
    """一次 OCR 请求 / an OCR request."""
    path: Optional[str] = None                 # 输入文件路径（图片/PDF）
    image_b64: Optional[str] = None            # 或内联 base64 图片（服务场景）
    filename: Optional[str] = None             # 结果命名用
    data_type: DataType = DataType.unknown     # 可选类型提示 / optional hint
    pages: Optional[list[int]] = None          # PDF 页选择（1 起），None=全部
    save_roi: bool = True
    options: dict[str, Any] = Field(default_factory=dict)  # 后端特定参数透传
