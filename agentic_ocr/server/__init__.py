"""HTTP 服务层 / HTTP service —— 单后端 FastAPI（request 方式响应，需求 1）。"""
from __future__ import annotations

from .app import create_app

__all__ = ["create_app"]
