"""配置加载 / config loading —— 决定加载哪个后端与运行参数。

优先级：环境变量 > YAML 文件 > 内置默认。
Precedence: env vars > YAML file > built-in defaults.

分段 / sections:
- 顶层        —— backend(主 OCR) / device / output_dir / pdf_dpi / save_roi
- `quality`   —— 主后端输出质检（纯规则，零模型）
- `fallback`  —— 质检不合格时回退的备用后端
- `parallel`  —— 单节点并行（文件级 workers + 页级 batch_size）
- `cluster`   —— 多节点数据并行（coordinator 分派到 worker 节点）
- `export`    —— 产物格式（md / html / json）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# configs/config.yaml 相对仓库根 / repo-root default config
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


class QualityConfig(BaseModel):
    """主后端输出的质量判定 —— 纯规则、零模型 / rule-only quality gate.

    刻意不接 LLM：判官要 ~4B 才对乱码有判别力，那个体量抵消了走轻量 CV 路线的意义；
    质量真不够时有 `fallback` 后端兜底。Rules only — an LLM judge would defeat the
    point of a lightweight CV pipeline, and the fallback backend already covers it.
    """
    enabled: bool = True
    threshold: int = 70                  # 低于此分判 poor -> 触发 fallback 后端


class FallbackConfig(BaseModel):
    """质检不合格时的备用后端 / backup backend for pages the gate rejects."""
    enabled: bool = True
    backend: str = "mineru"              # 任何已注册后端名 / any registered backend
    unload_after: bool = False           # 每次回退后释放显存（省显存但每次重载，慢）
    max_pages_ratio: float = 0.5         # 单文件回退页数占比上限，超出则不再回退


class ParallelConfig(BaseModel):
    """单节点并行 / single-node parallelism."""
    workers: int = 2                     # 文件级线程池大小 / file-level thread pool
    batch_size: int = 4                  # 页级批大小（支持真批的后端才有加速）


class ClusterConfig(BaseModel):
    """多节点数据并行 / multi-node data parallelism."""
    role: str = "standalone"             # standalone | coordinator
    nodes: list[str] = Field(default_factory=list)   # ["http://10.239.153.101:8000", ...]
    include_self: bool = True            # 协调者自身也参与计算 / coordinator also computes
    health_timeout_s: float = 5.0
    request_timeout_s: float = 1800.0
    retry_on_other_node: bool = True     # 单节点失败时改投其它存活节点一次

    def active_nodes(self) -> list[str]:
        """去重且去掉尾斜杠的节点列表 / normalized node list."""
        seen, out = set(), []
        for n in self.nodes:
            u = str(n).strip().rstrip("/")
            if u and u not in seen:
                seen.add(u)
                out.append(u)
        return out


class ExportConfig(BaseModel):
    """产物格式 / output artifacts."""
    formats: list[str] = Field(default_factory=lambda: ["md", "html", "json"])
    html_standalone: bool = True         # true=ROI 内联 base64（单文件可分享）；false=相对路径

    def wants(self, fmt: str) -> bool:
        return fmt in {f.strip().lower() for f in self.formats}


class Config(BaseModel):
    """运行时配置。Runtime config."""
    backend: str = "ppocr"               # ppocr | mineru | paddleocr_vl | glmocr | api | dummy
    device: str = "auto"                 # auto | xpu | gpu | cuda | npu | cpu
    output_dir: str = "./outputs"
    pdf_dpi: int = 200
    save_roi: bool = True

    # 功能分段 / feature sections
    quality: QualityConfig = Field(default_factory=QualityConfig)
    fallback: FallbackConfig = Field(default_factory=FallbackConfig)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    cluster: ClusterConfig = Field(default_factory=ClusterConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)

    # 后端特定子配置（原样透传给对应后端）。Per-backend sub-config, passed through.
    mineru: dict[str, Any] = Field(default_factory=dict)
    ppocr: dict[str, Any] = Field(default_factory=dict)
    glmocr: dict[str, Any] = Field(default_factory=dict)
    paddleocr_vl: dict[str, Any] = Field(default_factory=dict)
    api: dict[str, Any] = Field(default_factory=dict)

    def backend_options(self, name: str | None = None) -> dict[str, Any]:
        """指定后端（默认当前 backend）的子配置字典。Sub-config for a backend."""
        key = (name or self.backend).replace("-", "_")
        return getattr(self, key, {}) or {}

    def for_backend(self, name: str) -> "Config":
        """派生一个「只换主后端」的副本 —— 供回退后端复用 create_backend()。

        Derive a copy with a different primary backend (used by the fallback so it can
        reuse the existing registry/loader path instead of duplicating it).
        """
        clone = self.model_copy(deep=True)
        clone.backend = name
        return clone


def _env_override(data: dict[str, Any]) -> dict[str, Any]:
    """环境变量覆盖（部署时不改文件即可切换）/ env overrides for deployment."""
    if os.environ.get("AGENTIC_OCR_BACKEND"):
        data["backend"] = os.environ["AGENTIC_OCR_BACKEND"]
    if os.environ.get("AGENTIC_OCR_DEVICE"):
        data["device"] = os.environ["AGENTIC_OCR_DEVICE"]
    if os.environ.get("AGENTIC_OCR_OUTPUT_DIR"):
        data["output_dir"] = os.environ["AGENTIC_OCR_OUTPUT_DIR"]
    # 只跑主后端：AGENTIC_OCR_FALLBACK=0 关掉备用后端回退。
    # 用途：只想评测主后端本身的效果，或备用后端在该机器上装不起来（如缺 torchvision 的
    # MinerU）时避免每个 poor 页都白试一次。/ primary-only runs, or when the backup can't load.
    fb = os.environ.get("AGENTIC_OCR_FALLBACK")
    if fb is not None:
        cur = dict(data.get("fallback") or {})
        cur["enabled"] = str(fb).strip().lower() not in {"0", "false", "no", "off", ""}
        data["fallback"] = cur
    # 集群：AGENTIC_OCR_ROLE=coordinator，AGENTIC_OCR_NODES="http://a:8000,http://b:8000"
    role, nodes = os.environ.get("AGENTIC_OCR_ROLE"), os.environ.get("AGENTIC_OCR_NODES")
    if role or nodes:
        cluster = dict(data.get("cluster") or {})
        if role:
            cluster["role"] = role
        if nodes:
            cluster["nodes"] = [n.strip() for n in nodes.split(",") if n.strip()]
        data["cluster"] = cluster
    return data


def load_config(path: str | os.PathLike | None = None) -> Config:
    """加载 YAML 配置；缺文件则用内置默认。环境变量可覆盖 backend/device/集群设置。"""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return Config(**_env_override(data))
