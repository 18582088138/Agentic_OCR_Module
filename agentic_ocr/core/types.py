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


class Verdict(str, Enum):
    """质检结论 / quality verdict."""
    good = "good"                        # 可直接使用 / usable as-is
    poor = "poor"                        # 质量不足，触发备用后端 / trigger fallback backend


class QualityReport(BaseModel):
    """OCR 输出质量评估 / quality assessment of an OCR page.

    纯规则打分（见 `quality/heuristic.py`），覆盖信息完整性 / 乱码形近字 / 退化重复。
    Rule-based scoring — no model involved.
    """
    score: int = 100                     # 0-100，越高越好 / higher is better
    verdict: Verdict = Verdict.good
    issues: list[str] = Field(default_factory=list)   # 命中的问题点 / detected problems
    judge: str = "none"                  # heuristic | none —— 谁给的分
    elapsed_s: float = 0.0


class PageResult(BaseModel):
    """单页 OCR 结果 / per-page result."""
    index: int                           # 0 起页序 / 0-based page index
    width: int = 0
    height: int = 0
    markdown: str = ""
    blocks: list[Block] = Field(default_factory=list)
    rois: list[ROI] = Field(default_factory=list)
    # --- 以下为质量级联新增（**仅追加**，下游按缺省容忍）/ cascade additions ---
    quality: Optional[QualityReport] = None
    backend_used: Optional[str] = None   # 该页最终由哪个后端产出 / backend that produced this page


class OCRResult(BaseModel):
    """一次 OCR 任务的统一结果。Unified result of one OCR job."""
    source: str = ""                     # 输入标识（文件名等）
    data_type: DataType = DataType.unknown
    backend: str = ""
    device: str = ""
    markdown: str = ""                   # 全文 markdown（各页拼接）
    pages: list[PageResult] = Field(default_factory=list)
    elapsed_s: float = 0.0
    quality: Optional[QualityReport] = None   # 全文汇总（取各页最低分）/ worst page score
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


# --------------------------------------------------------------------------------------
# 批量 / batch —— 文件夹或多文件一次提交，服务端并行处理（单节点 multi-batch + 多节点 DP）
# --------------------------------------------------------------------------------------

class JobStatus(str, Enum):
    """批量任务状态 / batch job status."""
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


class BatchRequest(BaseModel):
    """一次批量 OCR 请求 / a batch OCR request.

    `dir` 与 `paths` 二选一：`dir`=服务端可见的目录（递归收集图片/PDF），
    `paths`=显式文件列表（服务端路径；HTTP 多文件上传时由服务端落临时目录后填充）。
    """
    dir: Optional[str] = None
    paths: list[str] = Field(default_factory=list)
    recursive: bool = True
    data_type: DataType = DataType.unknown
    save_roi: bool = True
    workers: Optional[int] = None              # 覆盖 config.parallel.workers
    batch_size: Optional[int] = None           # 覆盖 config.parallel.batch_size
    options: dict[str, Any] = Field(default_factory=dict)


class FileResult(BaseModel):
    """批量中单个文件的结果 / per-file result inside a batch."""
    source: str                                # 文件名 / file name
    status: str = "ok"                         # ok | error
    error: Optional[str] = None
    node: str = "local"                        # 由哪个节点处理 / which node handled it
    elapsed_s: float = 0.0
    result: Optional[OCRResult] = None
    files: dict[str, str] = Field(default_factory=dict)   # 产物路径 / output artifacts

    def summary(self) -> dict[str, Any]:
        """一行摘要 —— 「一个批量条目怎么摘要」的**唯一定义**。

        四个消费方共用它，避免同一套 `result.quality` / `meta["fallback_pages"]` /
        `len(pages)` 的取值散落各处：
          - `io/exporter.export_batch`  -> summary.json 的 results[] 与 index.html 表格
          - `cli._run_batch`            -> 终端表
          - `gui/app._render_batch`     -> NiceGUI 表
          - `scripts/client.py`         -> **不共用代码**（纯 stdlib 单文件，只拿得到 HTTP
            返回的 dict），但读的就是本方法产出的键名，故键名必须保持一致。

        ⚠️ `quality`（dict|None）与 `fallback_pages`（list）是**下游契约**，键名与类型不可改。
        """
        res = self.result
        q = res.quality if res else None
        # 保持原样透传（可能是 None）—— summary.json 的既有形态，不做 None->[] 归一
        fb = res.meta.get("fallback_pages") if res else None
        return {
            # --- 以下键名/类型即 summary.json 的既有契约，顺序也保持一致 ---
            "source": self.source,
            "status": self.status,
            "error": self.error,
            "node": self.node,
            "elapsed_s": self.elapsed_s,
            "pages": len(res.pages) if res else 0,
            "backend": res.backend if res else None,
            "quality": q.model_dump() if q else None,
            "fallback_pages": fb,
            "files": self.files,
            # --- 以下为纯展示派生值（表格用），summary.json 里多出这两个键 ---
            "quality_text": f"{q.verdict.value}({q.score})" if q else "-",
            "fallback_count": len(fb or []),
        }


class BatchResult(BaseModel):
    """一次批量任务的汇总 / batch job summary."""
    job_id: str = ""
    status: JobStatus = JobStatus.pending
    total: int = 0
    done: int = 0
    failed: int = 0
    elapsed_s: float = 0.0
    results: list[FileResult] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)   # summary.json / index.html
    meta: dict[str, Any] = Field(default_factory=dict)
