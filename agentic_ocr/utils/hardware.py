"""设备选择 / device selection —— Intel XPU 优先，其次 CUDA，兜底 CPU。

移植自 ocr_verify/common.py。NPU（OpenVINO）留待后续里程碑。
Ported from ocr_verify/common.py. NPU (OpenVINO) is a later milestone.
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


def torch_dtype_for(device: str):
    """XPU/CUDA 用 fp16，CPU 用 fp32。"""
    import torch
    return torch.float16 if device in ("xpu", "cuda") else torch.float32


def empty_cache(device: str) -> None:
    try:
        import torch
        if device == "xpu":
            torch.xpu.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass
