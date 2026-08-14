"""配置加载 / config loading —— 决定加载哪个后端与运行参数。

优先级：环境变量 > YAML 文件 > 内置默认。
Precedence: env vars > YAML file > built-in defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

# configs/config.yaml 相对仓库根 / repo-root default config
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


class Config(BaseModel):
    """运行时配置。Runtime config."""
    backend: str = "mineru"              # mineru | glmocr | paddleocr_vl | api | dummy
    device: str = "auto"                 # auto | xpu | gpu | cuda | npu | cpu
    models_dir: Optional[str] = None     # 权重根目录；None=后端默认
    output_dir: str = "./outputs"
    pdf_dpi: int = 200
    save_roi: bool = True

    # 后端特定子配置（原样透传给对应后端）。Per-backend sub-config, passed through.
    mineru: dict[str, Any] = Field(default_factory=dict)
    glmocr: dict[str, Any] = Field(default_factory=dict)
    paddleocr_vl: dict[str, Any] = Field(default_factory=dict)
    api: dict[str, Any] = Field(default_factory=dict)

    def backend_options(self) -> dict[str, Any]:
        """当前 backend 的子配置字典。Sub-config for the selected backend."""
        return getattr(self, self.backend.replace("-", "_"), {}) or {}


def load_config(path: str | os.PathLike | None = None) -> Config:
    """加载 YAML 配置；缺文件则用内置默认。环境变量可覆盖 backend/device。"""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if os.environ.get("AGENTIC_OCR_BACKEND"):
        data["backend"] = os.environ["AGENTIC_OCR_BACKEND"]
    if os.environ.get("AGENTIC_OCR_DEVICE"):
        data["device"] = os.environ["AGENTIC_OCR_DEVICE"]
    return Config(**data)
