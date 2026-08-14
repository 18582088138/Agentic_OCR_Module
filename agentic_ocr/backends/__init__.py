"""后端层 / backends.

真实后端（mineru/glmocr/paddleocr_vl/api）按 extra 隔离安装、由 registry 懒加载；
只有零依赖的 dummy 在此处即时注册，供离线自测。
Real backends are lazily imported by the registry; only the dependency-free `dummy`
backend is registered eagerly here for offline tests.
"""
from __future__ import annotations

from .base import OCRBackend
from . import dummy_backend  # noqa: F401  —— 即时注册 dummy / eager-register dummy

__all__ = ["OCRBackend"]
