"""后端注册表 / backend registry —— 按名字懒加载后端，只 import 选中后端的重依赖。

Lazy registry so importing agentic_ocr never pulls torch/transformers unless a real
backend is actually selected.
"""
from __future__ import annotations

import importlib
from typing import Callable

from .config import Config

_REGISTRY: dict[str, Callable[[Config], object]] = {}

# 后端名 -> 实现模块（懒 import）。Backend name -> impl module.
_MODULES = {
    "mineru": "agentic_ocr.backends.mineru_backend",
    "ppocr": "agentic_ocr.backends.ppocr_backend",
    "paddleocr": "agentic_ocr.backends.ppocr_backend",
    "glmocr": "agentic_ocr.backends.glmocr_backend",
    "paddleocr_vl": "agentic_ocr.backends.paddleocr_vl_backend",
    "paddleocr-vl": "agentic_ocr.backends.paddleocr_vl_backend",
    "api": "agentic_ocr.backends.api_backend",
}


def register_backend(name: str):
    """类装饰器：把后端注册到全局表。Class decorator to register a backend."""
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def available_backends() -> list[str]:
    """已注册（已 import）的后端名。Currently-registered backends."""
    return sorted(_REGISTRY)


def create_backend(config: Config):
    """按 config.backend 实例化后端；必要时先懒 import 其模块。"""
    name = config.backend
    if name not in _REGISTRY:
        mod = _MODULES.get(name)
        if mod:
            importlib.import_module(mod)  # 触发 @register_backend
    if name not in _REGISTRY:
        raise ValueError(
            f"未知/未安装后端 / unknown or missing backend '{name}'. "
            f"已可用 / available: {available_backends()}. "
            f"提示：真实后端需按 extra 安装，如 pip install 'agentic-ocr[{name}]'"
        )
    return _REGISTRY[name](config)
