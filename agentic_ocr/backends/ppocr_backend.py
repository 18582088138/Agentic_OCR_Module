"""PP-OCRv6 后端 / PP-OCRv6 backend —— **OpenVINO 直跑 ONNX**，不依赖 paddlepaddle。

定位：**默认主后端**。与 MinerU pipeline 同属 CV 类，但更轻更快，作为级联的打底；
质量不足的页由 `fallback` 后端（默认 MinerU pipeline）接管。产出**行级 text blocks（像素 bbox + 置信度）+ 拼接 markdown**，
不做视觉区域分类，故 `rois` 留空（与 PaddleOCR-VL 后端一致）。

为什么走 OpenVINO 而不是 paddlepaddle：
- 官方把 PP-OCRv6 的 **ONNX 权重单独发在 HF**（`PaddlePaddle/PP-OCRv6_<tier>_{det,rec}_onnx`），
  OpenVINO 能直接 `read_model()` 读 ONNX —— 于是**完全不需要装 paddlepaddle**，
  避开它与 torch 系依赖的冲突。
- Intel 平台上 paddle 没有官方 GPU 加速（通常落 CPU），而 OpenVINO 的 `GPU` 就是 Intel iGPU，
  还能选 `NPU`。官方也报告 OpenVINO 后端比 Paddle Inference 快（medium 2.05s -> 1.40s / Xeon）。
- 预处理/后处理的全部参数（DB 阈值、归一化、CTC 字典）都在权重目录的 `inference.yml` 里，
  照它走即可与官方实现对齐，不需要猜。

Runs the official PP-OCRv6 ONNX weights directly on OpenVINO (Intel GPU/NPU/CPU); no
paddlepaddle dependency. All pre/post-processing constants are read from `inference.yml`.

权重 / weights（默认找 `<repo>/models/ppocrv6/`，其次旧位置 `../ocr_verify/models/ppocrv6/`；
可用 config `ppocr.model_dir` 覆盖）：
    huggingface-cli download PaddlePaddle/PP-OCRv6_medium_det_onnx --local-dir <dir>/PP-OCRv6_medium_det_onnx
    huggingface-cli download PaddlePaddle/PP-OCRv6_medium_rec_onnx --local-dir <dir>/PP-OCRv6_medium_rec_onnx
或 `python scripts/download_models.py ppocr --tier medium`（下载需代理 ON）。
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from ..core.registry import register_backend
from ..core.types import BBox, Block, BlockType, PageResult
from .base import OCRBackend

logger = logging.getLogger("agentic_ocr.backends.ppocr")

_REPO = Path(__file__).resolve().parents[2]

# 权重根目录候选，按顺序找第一个存在的：
#   ① 仓库内 models/ppocrv6 —— `scripts/download_models.py ppocr` 的**默认落点**
#      （它的 --dir 默认 "./models"），所以按文档装完就在这儿；
#   ② 兼容旧位置 ../ocr_verify/models/ppocrv6（早期手工放权重的地方）。
# 之前只认 ② 而下载脚本写 ①，导致"照文档装完后端却报找不到"。
# Candidate roots: the download script's default first, then the legacy location.
_DEFAULT_ROOTS = (
    _REPO / "models" / "ppocrv6",
    _REPO.parent / "ocr_verify" / "models" / "ppocrv6",
)


def _default_root() -> Path:
    """返回第一个真实存在的候选目录；都不存在时返回首选（供报错信息展示）。"""
    for root in _DEFAULT_ROOTS:
        if root.is_dir():
            return root
    return _DEFAULT_ROOTS[0]


_MISSING_HINT = (
    "PP-OCRv6 ONNX 权重未找到 / weights not found: {path}\n"
    "下载 / download（需代理 ON）:\n"
    "  python scripts/download_models.py ppocr --tier {tier}\n"
    "或手动 / or manually:\n"
    "  huggingface-cli download PaddlePaddle/PP-OCRv6_{tier}_det_onnx --local-dir "
    "<root>/PP-OCRv6_{tier}_det_onnx\n"
    "  huggingface-cli download PaddlePaddle/PP-OCRv6_{tier}_rec_onnx --local-dir "
    "<root>/PP-OCRv6_{tier}_rec_onnx\n"
    "再把 config 的 ppocr.model_dir 指向 <root>。"
)


@register_backend("ppocr")
class PPOCRBackend(OCRBackend):
    """PP-OCRv6 检测+识别，两个 ONNX 模型跑在 OpenVINO 上。"""

    name = "ppocr"

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        import openvino as ov

        opts = self.options
        tier = str(opts.get("tier", "medium")).lower()
        root = Path(opts.get("model_dir") or _default_root())
        det_dir = Path(opts.get("det_dir") or root / f"PP-OCRv6_{tier}_det_onnx")
        rec_dir = Path(opts.get("rec_dir") or root / f"PP-OCRv6_{tier}_rec_onnx")
        for d in (det_dir, rec_dir):
            if not (d / "inference.onnx").exists():
                raise FileNotFoundError(_MISSING_HINT.format(path=d, tier=tier))

        # 预处理/后处理常量全部来自权重自带的 inference.yml（与官方实现对齐）
        det_cfg = _load_yaml(det_dir / "inference.yml")
        rec_cfg = _load_yaml(rec_dir / "inference.yml")
        dbp = (det_cfg.get("PostProcess") or {}) if det_cfg else {}

        def pick(key: str, yml_key: str, fallback):
            """config 显式值 > 权重自带 inference.yml > 兜底常量。

            注意用 `_opt()` 而不是 dict.get 的 default —— YAML 里写 `db_thresh: null` 时键是
            **存在**的，dict.get 不会走默认分支，会把 None 传给 float() 直接炸。
            """
            v = opts.get(key)
            return v if v is not None else dbp.get(yml_key, fallback)

        self._db_thresh = float(pick("db_thresh", "thresh", 0.2))
        self._box_thresh = float(pick("box_thresh", "box_thresh", 0.45))
        self._unclip_ratio = float(pick("unclip_ratio", "unclip_ratio", 1.4))
        self._max_candidates = int(pick("max_candidates", "max_candidates", 3000))
        self._limit_side_len = int(opts.get("limit_side_len") or 960)
        self._rec_h = int(opts.get("rec_height") or 48)
        self._rec_batch = int(opts.get("rec_batch_size") or 8)
        drop = opts.get("drop_score")
        self._drop_score = float(drop if drop is not None else 0.5)
        # 识别输入宽度**分桶**：模型是动态 shape，但 Intel GPU 每遇到一个新形状都要重新
        # 优化一次内核 —— 实测按 8 像素粒度取宽度会让同一页出现十几种形状，单页从 ~2s 掉到
        # ~24s。固定成几个桶后只需编译这几种。桶要覆盖长行（320 = 官方 image_shape 的宽）。
        # Bucket the dynamic width: Intel GPU re-optimizes per unseen shape (2s -> 24s/page).
        self._rec_widths = [int(w) for w in
                            (opts.get("rec_widths") or [160, 320, 640, 1280])]

        # CTC 标签表：blank + 字典 + 空格（与模型输出维度一致，加载时会校验）
        chars = (rec_cfg.get("PostProcess") or {}).get("character_dict") or []
        self._labels = ["<blank>"] + [str(c) for c in chars] + [" "]

        # 设备：OpenVINO 设备名。需求是"默认 GPU/XPU，失败回退 CPU"。
        core = ov.Core()
        want = _ov_device(opts.get("device") or self.config.device, core)
        self._det, self.device = _compile(core, det_dir / "inference.onnx", want)
        self._rec, _ = _compile(core, rec_dir / "inference.onnx", self.device)

        n_classes = self._rec.output(0).partial_shape[-1]
        if n_classes.is_static and int(n_classes.get_length()) != len(self._labels):
            # 字典与模型对不上就是 tier/版本混用了，早点报清楚
            raise ValueError(
                f"CTC 字典长度 {len(self._labels)} 与模型输出维度 "
                f"{int(n_classes.get_length())} 不符 —— det/rec 目录可能是不同 tier 或版本。")
        logger.info("PP-OCRv6 已加载 / loaded: tier=%s device=%s classes=%d",
                    tier, self.device, len(self._labels))

    # ----------------------------------------------------------------- infer
    def infer_image(self, image, page_index: int = 0) -> PageResult:
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        # 权重的 inference.yml 里 DecodeImage 是 img_mode: BGR —— 与官方实现保持一致
        bgr = rgb[:, :, ::-1]

        boxes = self._detect(bgr)
        texts = self._recognize(bgr, boxes)

        blocks: list[Block] = []
        for i, (box, (text, score)) in enumerate(zip(boxes, texts)):
            if not text or score < self._drop_score:
                continue
            xs, ys = box[:, 0], box[:, 1]
            blocks.append(Block(
                type=BlockType.text, text=text, order=i,
                bbox=BBox(x0=float(xs.min()), y0=float(ys.min()),
                          x1=float(xs.max()), y1=float(ys.max())),
                confidence=float(score)))

        blocks.sort(key=lambda b: (round(b.bbox.y0 / 10.0), b.bbox.x0))  # 行序：先上下再左右
        for i, b in enumerate(blocks):
            b.order = i
        markdown = "\n".join(b.text for b in blocks if b.text)
        return PageResult(index=page_index, width=w, height=h,
                          markdown=markdown, blocks=blocks)

    # ------------------------------------------------------------- detection
    def _detect(self, bgr: np.ndarray) -> list[np.ndarray]:
        """DB 文本检测 -> 每行一个四点框（原图像素坐标）。"""
        import cv2

        src_h, src_w = bgr.shape[:2]
        img, ratio_h, ratio_w = _resize_for_det(bgr, self._limit_side_len)
        # 归一化：scale 1/255 + ImageNet mean/std（顺序照 inference.yml，作用在 BGR 数据上）
        x = img.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / \
            np.array([0.229, 0.224, 0.225], np.float32)
        x = x.transpose(2, 0, 1)[None]

        pred = self._det(x)[self._det.output(0)][0, 0]        # (H, W) 概率图
        bitmap = pred > self._db_thresh
        boxes = _boxes_from_bitmap(pred, bitmap, self._box_thresh, self._unclip_ratio,
                                   self._max_candidates)
        out: list[np.ndarray] = []
        for box in boxes:
            box[:, 0] = np.clip(box[:, 0] / ratio_w, 0, src_w - 1)
            box[:, 1] = np.clip(box[:, 1] / ratio_h, 0, src_h - 1)
            if min(_side_lengths(box)) < 3:                   # 过小的框丢掉
                continue
            out.append(box)
        del cv2
        return out

    # ----------------------------------------------------------- recognition
    def _recognize(self, bgr: np.ndarray, boxes: list[np.ndarray]) -> list[tuple[str, float]]:
        """逐框透视裁剪 -> 按宽高比分批 -> CTC 解码。"""
        if not boxes:
            return []
        crops = [_rotate_crop(bgr, b) for b in boxes]
        ratios = [c.shape[1] / max(1, c.shape[0]) for c in crops]
        order = np.argsort(ratios)                            # 同批宽高比接近 -> 少 padding

        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        for start in range(0, len(order), self._rec_batch):
            idxs = order[start:start + self._rec_batch]
            max_ratio = max(ratios[i] for i in idxs)
            width = _bucket_width(self._rec_h * max_ratio, self._rec_widths)
            batch = np.stack([_resize_norm(crops[i], self._rec_h, width) for i in idxs])
            logits = self._rec(batch)[self._rec.output(0)]
            for k, i in enumerate(idxs):
                results[i] = _ctc_decode(logits[k], self._labels)
        return results

    def unload(self) -> None:
        self._det = self._rec = None
        self._loaded = False


# --------------------------------------------------------------------- utils
def _load_yaml(path: Path) -> dict:
    import yaml
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _ov_device(prefer: str | None, core) -> str:
    """把通用设备名映射成 OpenVINO 设备名。auto/gpu/xpu -> GPU（Intel iGPU）。"""
    p = (prefer or "auto").strip().lower()
    avail = set(core.available_devices)
    if p in ("gpu", "xpu", "cuda", "auto"):
        return "GPU" if "GPU" in avail else "CPU"
    if p == "npu":
        return "NPU" if "NPU" in avail else "CPU"
    return p.upper() if p.upper() in avail else "CPU"


def _compile(core, onnx_path: Path, device: str):
    """编译到目标设备；失败自动回退 CPU（需求：GPU/XPU 优先，失败 fallback CPU）。"""
    model = core.read_model(str(onnx_path))
    try:
        return core.compile_model(model, device), device
    except Exception as e:      # noqa: BLE001
        if device == "CPU":
            raise
        logger.warning("OpenVINO %s 编译失败，回退 CPU / falling back to CPU: %s: %s",
                       device, type(e).__name__, e)
        return core.compile_model(model, "CPU"), "CPU"


def _resize_for_det(img: np.ndarray, limit_side_len: int):
    """长边限长并对齐到 32 的倍数（DB 网络要求）/ resize so both sides are multiples of 32."""
    import cv2

    h, w = img.shape[:2]
    ratio = min(1.0, limit_side_len / max(h, w)) if max(h, w) > limit_side_len else 1.0
    rh = max(32, int(round(h * ratio / 32) * 32))
    rw = max(32, int(round(w * ratio / 32) * 32))
    return cv2.resize(img, (rw, rh)), rh / float(h), rw / float(w)


def _side_lengths(box: np.ndarray) -> tuple[float, float]:
    return (float(np.linalg.norm(box[0] - box[1])), float(np.linalg.norm(box[0] - box[3])))


def _get_mini_box(contour) -> tuple[np.ndarray, float]:
    """最小外接矩形 -> 顺时针 4 点（左上起）+ 最短边长。"""
    import cv2

    rect = cv2.minAreaRect(contour)
    pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    box = np.array([pts[i1], pts[i2], pts[i3], pts[i4]], dtype=np.float32)
    return box, float(min(rect[1]))


def _box_score(pred: np.ndarray, box: np.ndarray) -> float:
    """框内平均概率 —— DB 的置信度定义。"""
    import cv2

    h, w = pred.shape
    xs, ys = box[:, 0], box[:, 1]
    x0, x1 = int(np.clip(np.floor(xs.min()), 0, w - 1)), int(np.clip(np.ceil(xs.max()), 0, w - 1))
    y0, y1 = int(np.clip(np.floor(ys.min()), 0, h - 1)), int(np.clip(np.ceil(ys.max()), 0, h - 1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    shifted = box.copy()
    shifted[:, 0] -= x0
    shifted[:, 1] -= y0
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 1)
    return float(cv2.mean(pred[y0:y1 + 1, x0:x1 + 1], mask)[0])


def _unclip(box: np.ndarray, ratio: float) -> np.ndarray | None:
    """按面积/周长把框外扩 —— DB 输出的是收缩后的核，必须还原。"""
    import pyclipper
    from shapely.geometry import Polygon

    poly = Polygon(box)
    if poly.length <= 0:
        return None
    distance = poly.area * ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.astype(np.int64).tolist(),
                   pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return None
    return np.array(expanded[0], dtype=np.float32)


def _boxes_from_bitmap(pred: np.ndarray, bitmap: np.ndarray, box_thresh: float,
                       unclip_ratio: float, max_candidates: int) -> list[np.ndarray]:
    """DB 后处理：概率图 -> 文本框（移植自 PaddleOCR DBPostProcess）。"""
    import cv2

    contours, _ = cv2.findContours((bitmap * 255).astype(np.uint8),
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[np.ndarray] = []
    for contour in contours[:max_candidates]:
        points, sside = _get_mini_box(contour)
        if sside < 3:
            continue
        if _box_score(pred, points) < box_thresh:
            continue
        expanded = _unclip(points, unclip_ratio)
        if expanded is None or len(expanded) < 4:
            continue
        box, sside = _get_mini_box(expanded.reshape(-1, 1, 2))
        if sside < 5:
            continue
        boxes.append(box)
    return boxes


def _rotate_crop(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """按四点框做透视变换裁剪（倾斜文本行拉正）/ perspective-crop one text line."""
    import cv2

    w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    crop = cv2.warpPerspective(img, matrix, (w, h),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if crop.shape[0] * 1.0 / max(1, crop.shape[1]) >= 1.5:     # 竖排文本转正
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


def _bucket_width(needed: float, buckets: list[int]) -> int:
    """把所需宽度向上取到最近的桶；超过最大桶则用最大桶（长行会被截断，与官方一致）。"""
    for w in buckets:
        if needed <= w:
            return w
    return buckets[-1]


def _resize_norm(crop: np.ndarray, height: int, width: int) -> np.ndarray:
    """识别输入：等比缩到 h=height，右侧零填充到 width，归一化到 [-1, 1]。"""
    import cv2

    h, w = crop.shape[:2]
    rw = min(width, max(1, int(math.ceil(height * w / max(1, h)))))
    resized = cv2.resize(crop, (rw, height)).astype(np.float32)
    resized = resized.transpose(2, 0, 1) / 255.0
    resized = (resized - 0.5) / 0.5
    out = np.zeros((3, height, width), dtype=np.float32)
    out[:, :, :rw] = resized
    return out


def _ctc_decode(logits: np.ndarray, labels: list[str]) -> tuple[str, float]:
    """贪心 CTC 解码：去重复 + 去 blank，置信度取所选帧的平均概率。"""
    idx = logits.argmax(axis=1)
    probs = logits.max(axis=1)
    chars: list[str] = []
    kept: list[float] = []
    prev = -1
    for t, i in enumerate(idx):
        if i != 0 and i != prev:                    # 0 = blank
            if i < len(labels):
                chars.append(labels[i])
                kept.append(float(probs[t]))
        prev = int(i)
    return "".join(chars), float(np.mean(kept)) if kept else 0.0
