"""设备选择 / device selection —— Intel XPU 优先，其次 CUDA，兜底 CPU。

移植自 ocr_verify/common.py。OpenVINO 设备（GPU/NPU）不走这里 —— `ppocr` 后端自己映射
（见 `backends/ppocr_backend.py:_ov_device`），因为 OpenVINO 的设备名与 torch 的不是一套。
Torch device picking only; OpenVINO backends map their own device names.
"""
from __future__ import annotations


def pick_device(prefer: str | None = None) -> str:
    """解析设备字符串。'auto' -> xpu>cuda>cpu；'gpu'(Intel 平台)映射为 xpu。

    对输入 strip：外部 env/config 可能带尾随空格（曾致 torch `Invalid device string: 'xpu '`）。
    """
    p = (prefer or "").strip().lower()
    if p and p != "auto":
        return "xpu" if p == "gpu" else p   # Intel 平台默认 GPU=XPU
    try:
        import torch
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
