"""多节点数据并行 / multi-node data parallelism —— coordinator 把文件分派到 worker 节点。

worker 节点就是**没改过的本模块 server**（`POST /ocr/upload`），所以扩容 = 多起一个进程/机器
并把地址填进 `cluster.nodes`。协调者负责探活、分派、汇总，用户只跟协调者一个地址打交道。
A worker is just an unmodified server of this module; scaling out = add its URL to config.

要点 / notes:
- 纯标准库 HTTP（不引 requests/httpx），且**强制空代理**——内网 IP 被公司代理拦是本项目
  踩过最贵的坑（见 K12 的 proxy-bypass 修复）。
- 节点不可达 -> 探活阶段剔除并 log，不报错；全部不可达 -> 退化为纯本地处理。

⚠️ 下面的 multipart 拼装与空 ProxyHandler 与 `scripts/client.py` **刻意重复**，不要合并 ——
那个文件要保持"拷一个文件就能在未装 agentic_ocr 的节点上测"的属性。任一处改动请同步另一处。
Deliberate duplication with scripts/client.py; keep both in sync.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core.config import ClusterConfig

logger = logging.getLogger("agentic_ocr.cluster")

# 强制不走代理（空 ProxyHandler）—— 目标是内网 IP 时最关键 / never proxy internal IPs
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class NodeClient:
    """一个 worker 节点的最小 HTTP 客户端 / minimal client for one worker node."""

    def __init__(self, base_url: str, timeout: float = 1800.0,
                 health_timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.health_timeout = health_timeout

    def __repr__(self) -> str:      # 便于日志与测试断言
        return f"NodeClient({self.base_url})"

    def health(self) -> dict | None:
        """探活；不可达返回 None（不抛）/ probe, None when unreachable."""
        try:
            with _OPENER.open(self.base_url + "/health", timeout=self.health_timeout) as r:
                return json.loads(r.read().decode("utf-8", "ignore"))
        except Exception as e:      # noqa: BLE001
            logger.warning("节点不可达 / node unreachable %s: %s: %s",
                           self.base_url, type(e).__name__, e)
            return None

    def upload(self, path: str | Path) -> dict:
        """把一个文件 POST 到该节点的 /ocr/upload，返回其 OCRResult JSON。失败抛异常。"""
        p = Path(path)
        payload = p.read_bytes()
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        boundary = "----aocrnode" + uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{p.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            self.base_url + "/ocr/upload", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with _OPENER.open(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "ignore")[:400]
            except Exception:      # noqa: BLE001
                pass
            raise RuntimeError(f"节点 {self.base_url} 返回 HTTP {e.code}: {detail}") from e


class ClusterCoordinator:
    """按 config.cluster 维护可用 worker 列表 / keeps the live worker list."""

    def __init__(self, config: ClusterConfig | None = None):
        self.config = config or ClusterConfig()
        self._live: list[NodeClient] | None = None

    @property
    def enabled(self) -> bool:
        return (self.config.role or "standalone").lower() == "coordinator"

    def live_nodes(self, refresh: bool = False) -> list[NodeClient]:
        """并发探活，返回存活节点（结果缓存，refresh=True 强制重探）。"""
        if self._live is not None and not refresh:
            return self._live
        if not self.enabled:
            self._live = []
            return self._live
        urls = self.config.active_nodes()
        if not urls:
            logger.info("cluster.role=coordinator 但 nodes 为空 -> 纯本地处理 / no nodes configured")
            self._live = []
            return self._live

        clients = [NodeClient(u, self.config.request_timeout_s, self.config.health_timeout_s)
                   for u in urls]
        with ThreadPoolExecutor(max_workers=min(8, len(clients))) as ex:
            oks = list(ex.map(lambda c: c.health() is not None, clients))
        self._live = [c for c, ok in zip(clients, oks) if ok]
        logger.info("集群探活 / cluster probe: %d/%d 节点存活 %s",
                    len(self._live), len(clients), [c.base_url for c in self._live])
        return self._live

    def status(self) -> dict:
        """给 /cluster/health 用的摘要 / summary for the HTTP endpoint."""
        urls = self.config.active_nodes()
        if not self.enabled:
            return {"role": self.config.role, "nodes": [], "live": 0, "total": 0,
                    "include_self": True}
        live = {c.base_url for c in self.live_nodes(refresh=True)}
        return {
            "role": self.config.role,
            "include_self": self.config.include_self,
            "total": len(urls),
            "live": len(live),
            "nodes": [{"url": u, "alive": u in live} for u in urls],
        }
