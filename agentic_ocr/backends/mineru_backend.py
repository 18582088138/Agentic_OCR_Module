"""MinerU 后端 / MinerU backend —— **默认备用后端**（`fallback.backend`）。

定位：比主后端 `ppocr` 慢一个量级（~29s/页 vs ~1.5s/页），但带版面分析、表格 HTML 结构与
ROI 截图，所以用来接管质检判 poor 的页。每页都要表格/截图的场景可直接设为主后端。

移植自 ocr_verify/MinerU/test_mineru_pipeline.py 的核心链路（do_parse -> middle.json ->
blocks/bbox 缩放 -> 类型映射 -> ROI）。**不含**阅卷专用的题号切分——那属业务层。
Ported from the verified pipeline; the exam-specific question segmentation is intentionally
left out (business-layer concern). General ROIs are derived from visual blocks directly.

依赖 / deps: pip install "agentic-ocr[mineru]" + torch(+xpu)；env `ov_env_py312` 已就绪。
env 覆盖: MINERU_BACKEND(vlm-engine|pipeline) / MINERU_DEVICE_MODE(xpu|cpu|cuda) / MINERU_MODEL_SOURCE.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..core.registry import register_backend
from ..core.types import BBox, Block, BlockType, PageResult, ROI, ROIType
from ..utils.hardware import pick_device
from .base import OCRBackend

# MinerU 块类型字符串 -> 统一 BlockType。MinerU type string -> unified BlockType.
_TYPE_MAP = {
    "text": BlockType.text,
    "list": BlockType.list,
    "index": BlockType.list,
    "title": BlockType.title,
    "doc_title": BlockType.title,
    "paragraph_title": BlockType.title,
    "image": BlockType.image,
    "image_body": BlockType.image,
    "chart": BlockType.chart,
    "table": BlockType.table,
    "table_body": BlockType.table,
    "interline_equation": BlockType.formula,
    "equation": BlockType.formula,
    "inline_equation": BlockType.formula,
    "header": BlockType.header,
    "footer": BlockType.footer,
    "caption": BlockType.caption,
    "table_caption": BlockType.caption,
    "image_caption": BlockType.caption,
    "table_footnote": BlockType.caption,
    "image_footnote": BlockType.caption,
}

# 需截取 ROI 的视觉块类型 -> ROIType。Visual block types that become cropped ROIs.
_ROI_MAP = {
    BlockType.table: ROIType.table,
    BlockType.formula: ROIType.formula,
    BlockType.chart: ROIType.chart,
    BlockType.image: ROIType.image,
    BlockType.figure: ROIType.figure,
}


@register_backend("mineru")
class MineruBackend(OCRBackend):
    name = "mineru"
    # do_parse 天然吃 list（pdf_file_names / pdf_bytes_list）-> 真批推理。
    supports_batch = True

    def load(self) -> None:
        # 设备：config 优先，其次 env，最后自动探测 / device resolution
        # strip：env/config 可能带尾随空格 -> torch `Invalid device string: 'xpu '`
        mode = (os.environ.get("MINERU_DEVICE_MODE") or pick_device(self.config.device)).strip()
        os.environ["MINERU_DEVICE_MODE"] = mode          # 写回干净值，供 mineru 内部读取
        # 默认 pipeline（轻量 CV 类，作为级联的主后端）；vlm-engine 更准但慢，按需在 config 切。
        os.environ.setdefault(
            "MINERU_BACKEND", self.options.get("mineru_backend", "pipeline"))
        os.environ.setdefault(
            "MINERU_MODEL_SOURCE", self.options.get("model_source", "huggingface"))
        self.device = mode
        self._mineru_backend = os.environ["MINERU_BACKEND"]
        self._lang = self.options.get("lang", "ch")
        # 懒 import，缺依赖时给清晰错误 / lazy import for a clear error if extra missing
        from mineru.cli.common import do_parse, read_fn  # noqa: F401
        self._do_parse = do_parse
        self._read_fn = read_fn

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        return self.infer_batch([(page_index, image)])[0]

    def infer_batch(self, pages) -> list[PageResult]:
        """真批推理：一次 do_parse 处理多页 —— 摊薄每次调用的固定开销。

        Real batching: `do_parse` accepts parallel lists, so N pages cost one call.
        """
        if not pages:
            return []
        with tempfile.TemporaryDirectory(prefix="aocr_mineru_") as td:
            work = Path(td)
            names, bytes_list = [], []
            for idx, image in pages:
                img_path = work / f"page_{idx:04d}.png"
                image.save(img_path)
                names.append(img_path.stem)
                bytes_list.append(self._read_fn(str(img_path)))   # 图片 -> 单页 PDF 字节

            self._do_parse(
                output_dir=str(work / "out"),
                pdf_file_names=names,
                pdf_bytes_list=bytes_list,
                p_lang_list=[self._lang] * len(names),
                backend=self._mineru_backend,
                parse_method="auto",
                f_draw_layout_bbox=False,
                f_draw_span_bbox=False,
                f_dump_md=True,
                f_dump_middle_json=True,
                f_dump_content_list=False,
                f_dump_model_output=False,
                f_dump_orig_pdf=False,
            )
            out = work / "out"
            results: list[PageResult] = []
            for (idx, image), name in zip(pages, names):
                middle = _load_one(out, name, "_middle.json")
                md_hits = list((out / name).rglob(f"{name}.md"))
                markdown = md_hits[0].read_text(encoding="utf-8") if md_hits else ""
                results.append(_to_page_result(middle, image.size, idx, markdown))
        return results


def _load_one(work_dir: Path, name: str, suffix: str) -> dict:
    """MinerU 产物路径视后端为 auto|vlm 子目录，用 rglob 容错。"""
    hits = list((work_dir / name).rglob(f"{name}{suffix}"))
    if not hits:
        raise FileNotFoundError(f"MinerU 未产出 {name}{suffix}（work={work_dir}）")
    return json.loads(hits[0].read_text(encoding="utf-8"))


def _block_text(block: dict) -> str:
    parts: list[str] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            c = span.get("content")
            if c:
                parts.append(c)
    text = "".join(parts)
    if not text and block.get("blocks"):          # 视觉块文字在子块里
        text = "".join(_block_text(sb) for sb in block["blocks"])
    return text


def _to_page_result(middle: dict, img_size, page_index: int, markdown: str) -> PageResult:
    """middle.json 的第一页 -> PageResult（bbox 缩放到像素，类型映射，派生 ROI）。"""
    img_w, img_h = img_size
    pages = middle.get("pdf_info") or []
    if not pages:
        return PageResult(index=page_index, width=img_w, height=img_h, markdown=markdown)
    page = pages[0]

    psize = page.get("page_size")
    sx = img_w / float(psize[0]) if psize and psize[0] else 1.0
    sy = img_h / float(psize[1]) if psize and psize[1] else 1.0

    raw = page.get("para_blocks") or page.get("preproc_blocks") or []
    blocks: list[Block] = []
    rois: list[ROI] = []
    for b in raw:
        bbox = b.get("bbox")
        if not bbox:
            continue
        px = BBox(x0=bbox[0] * sx, y0=bbox[1] * sy, x1=bbox[2] * sx, y1=bbox[3] * sy)
        btype = _TYPE_MAP.get(b.get("type", "text"), BlockType.other)
        order = b.get("index", len(blocks))
        blocks.append(Block(type=btype, text=_block_text(b), bbox=px, order=order))
        roi_type = _ROI_MAP.get(btype)
        if roi_type is not None:
            rois.append(ROI(type=roi_type, bbox=px, order=order))

    blocks.sort(key=lambda blk: (blk.order if blk.order is not None else 0,
                                 blk.bbox.y0 if blk.bbox else 0))
    if not markdown:                               # 兜底：无原生 md 则拼块
        markdown = "\n\n".join(b.text for b in blocks if b.text)

    return PageResult(
        index=page_index, width=img_w, height=img_h,
        markdown=markdown, blocks=blocks, rois=rois,
    )
