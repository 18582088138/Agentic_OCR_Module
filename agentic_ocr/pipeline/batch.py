"""批量执行 / batch execution —— 文件夹或多文件一次跑完，单节点并行 + 多节点数据并行。

调度模型：**车道 (lane) + 共享队列**。
- 本地车道 `parallel.workers` 条（`include_self` 时才有），每条串行调本进程的 OCR；
- 远端车道每个存活节点 1 条，串行往该节点 POST（节点内部自己再并行）。
所有车道从同一个文件队列里抢任务 —— 天然就是「谁快谁多干」的最少在途调度，不需要预分片。
Lanes pull from one shared queue, so faster nodes naturally take more work.

⚠️ 诚实的边界：同一张 GPU 上的模型实例是加锁串行的（见 CascadeRunner._lock）。
`workers>1` 的收益来自 PDF 栅格化 / 质检 / ROI 裁剪 / 导出 / 跨节点转发，**不是**单卡并发推理。
单卡真正的吞吐提升靠 `parallel.batch_size`（后端真批）与多节点。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.config import Config
from ..core.types import (
    BatchRequest, BatchResult, FileResult, JobStatus, OCRRequest, OCRResult,
)
from ..io import exporter, loader
from .cluster import ClusterCoordinator

logger = logging.getLogger("agentic_ocr.batch")

# 批量进度回调 / batch progress: (done, total, last_source)
BatchProgressFn = Callable[[int, int, str], None]


class BatchRunner:
    """把一批文件跑完并汇总 / run a list of files and summarize."""

    def __init__(self, module: Any, config: Config,
                 coordinator: ClusterCoordinator | None = None):
        self.module = module                     # OCRModule（本地执行用）
        self.config = config
        self.coordinator = coordinator if coordinator is not None \
            else ClusterCoordinator(config.cluster)

    @property
    def cluster(self):
        """集群设置的**唯一**来源 = 协调者持有的那份。

        注意别读 `self.config.cluster` —— 注入自定义 coordinator（测试/多实例）时两者会不一致，
        曾导致 include_self 误判、本地车道把远端节点的活抢走。
        Single source of truth for cluster settings: the coordinator's own config.
        """
        return self.coordinator.config

    # ---------------------------------------------------------------- public
    def resolve_inputs(self, request: BatchRequest) -> list[Path]:
        """把 BatchRequest 展开成实际文件列表 / expand into concrete files."""
        files: list[Path] = []
        if request.dir:
            files.extend(loader.collect_inputs(request.dir, request.recursive))
        for p in request.paths:
            files.extend(loader.collect_inputs(p, request.recursive))
        # 去重保序 / dedupe, keep order
        seen, out = set(), []
        for f in files:
            key = str(f.resolve()).lower()
            if key not in seen:
                seen.add(key)
                out.append(f)
        return out

    def run(self, request: BatchRequest, out_root: str | Path,
            *, job_id: str = "", on_progress: Optional[BatchProgressFn] = None,
            cancel: Optional[threading.Event] = None) -> BatchResult:
        """执行一次批量任务 / run one batch job. 单文件失败不影响其余文件。"""
        t0 = time.perf_counter()
        files = self.resolve_inputs(request)
        out_root = Path(out_root)
        out_root.mkdir(parents=True, exist_ok=True)

        batch = BatchResult(job_id=job_id, status=JobStatus.running, total=len(files))
        if not files:
            batch.status = JobStatus.done
            batch.elapsed_s = round(time.perf_counter() - t0, 2)
            batch.files = exporter.export_batch(batch, out_root, export_cfg=self.config.export)
            return batch

        # 每个文件一个**唯一**产物子目录：不同子目录下的同名文件（page_001.png 很常见）
        # 否则会互相覆盖。/ unique output subdir per file; same-named files are common.
        subdirs = _unique_subdirs(files)

        q: "queue.Queue[tuple[int, Path]]" = queue.Queue()
        for i, f in enumerate(files):
            q.put((i, f))
        slots: list[Optional[FileResult]] = [None] * len(files)
        lock = threading.Lock()
        counter = {"done": 0}

        # 每次批量开始前**重新探活**：节点存活是会变的，进程启动时探一次然后一直用会
        # 把已经宕掉的节点继续排进车道（实测复现过）。探活是并发的，相对整批开销可忽略。
        # Re-probe per job: cached liveness goes stale and keeps dispatching to dead nodes.
        if self.coordinator.enabled:
            self.coordinator.live_nodes(refresh=True)
        lanes = self._build_lanes(request)
        logger.info("批量开始 / batch start: %d 文件, %d 车道 %s",
                    len(files), len(lanes), [name for name, _ in lanes])
        batch.meta["lanes"] = [name for name, _ in lanes]

        def worker(node_name: str, node) -> None:
            while True:
                if cancel is not None and cancel.is_set():
                    return
                try:
                    i, path = q.get_nowait()
                except queue.Empty:
                    return
                fr = self._run_one(path, out_root, request, node_name, node,
                                   subdirs[path])
                with lock:
                    slots[i] = fr
                    counter["done"] += 1
                    done = counter["done"]
                if on_progress:
                    try:
                        on_progress(done, len(files), fr.source)
                    except Exception:      # noqa: BLE001
                        pass

        threads = [threading.Thread(target=worker, args=lane, daemon=True) for lane in lanes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        batch.results = [s for s in slots if s is not None]
        batch.done = sum(1 for r in batch.results if r.status == "ok")
        batch.failed = sum(1 for r in batch.results if r.status != "ok")
        batch.status = JobStatus.cancelled if (cancel is not None and cancel.is_set()) \
            else JobStatus.done
        batch.elapsed_s = round(time.perf_counter() - t0, 2)
        batch.files = exporter.export_batch(batch, out_root, export_cfg=self.config.export)
        logger.info("批量完成 / batch done: %d ok, %d failed, %.1fs",
                    batch.done, batch.failed, batch.elapsed_s)
        return batch

    # --------------------------------------------------------------- internal
    def _build_lanes(self, request: BatchRequest) -> list[tuple[str, Any]]:
        """组装车道：本地 N 条 + 每个存活远端节点 1 条 / local lanes + one per live node.

        车道里放的是 NodeClient（远端）或 None（本地），不是绑定方法 —— 绑定方法每次取值
        都是新对象，无法用于「换个节点重试」时的身份比较。
        """
        lanes: list[tuple[str, Any]] = []
        remote = self.coordinator.live_nodes() if self.coordinator.enabled else []
        for node in remote:
            lanes.append((node.base_url, node))

        include_self = (not self.coordinator.enabled) or self.cluster.include_self
        if include_self or not lanes:
            n = int(request.workers or self.config.parallel.workers or 1)
            for _ in range(max(1, n)):
                lanes.append(("local", None))
        return lanes

    def _run_one(self, path: Path, out_root: Path, request: BatchRequest,
                 node_name: str, node, subdir: str) -> FileResult:
        """处理单个文件；异常一律收敛成 FileResult(status="error")。"""
        t0 = time.perf_counter()
        try:
            if node is None:
                result = self._process_local(path, out_root, request, subdir)
                files = dict(result.meta.get("files") or {})
            else:
                result, files, node_name = self._process_remote(
                    path, out_root, request, node, subdir)
            return FileResult(source=path.name, status="ok", node=node_name,
                              elapsed_s=round(time.perf_counter() - t0, 2),
                              result=result, files=files)
        except Exception as e:      # noqa: BLE001 —— 一个文件坏不该拖垮整批
            logger.warning("文件处理失败 / file failed %s on %s: %s: %s",
                           path.name, node_name, type(e).__name__, e)
            return FileResult(source=path.name, status="error", node=node_name,
                              error=f"{type(e).__name__}: {e}",
                              elapsed_s=round(time.perf_counter() - t0, 2))

    def _process_local(self, path: Path, out_root: Path,
                       request: BatchRequest, subdir: str) -> OCRResult:
        req = OCRRequest(path=str(path), filename=path.name,
                         data_type=request.data_type, save_roi=request.save_roi,
                         options=request.options)
        return self.module.process(req, out_dir=str(out_root),
                                   batch_size=request.batch_size,
                                   out_subdir=subdir)

    def _process_remote(self, path: Path, out_root: Path, request: BatchRequest,
                        node, subdir: str) -> tuple[OCRResult, dict[str, str], str]:
        """远端跑、**本地导出** —— 用户只需从协调者一处取产物。

        降级顺序：本节点 -> 其它存活节点 -> **本地自己跑**。最后这一步很关键：批量跑到一半
        节点掉线时，不该让那几个文件直接判错（实测复现过：杀掉 worker 后有文件 error）。
        Degrade: this node -> another live node -> run it locally. Never fail just because
        a worker died mid-batch.
        """
        used = node.base_url
        try:
            data = node.upload(path)
        except Exception as first:      # noqa: BLE001
            if not self.cluster.retry_on_other_node:
                raise
            other = [n for n in self.coordinator.live_nodes() if n is not node]
            if other:
                used = other[0].base_url
                logger.info("改投其它节点重试 / retrying %s on %s", path.name, used)
                data = other[0].upload(path)
            else:
                logger.warning("节点 %s 不可用且无其它节点，改在本地处理 %s / "
                               "falling back to local: %s",
                               node.base_url, path.name, first)
                result = self._process_local(path, out_root, request, subdir)
                return result, dict(result.meta.get("files") or {}), "local(fallback)"

        result = OCRResult.model_validate(data)
        result.source = path.name
        # 远端产物留在远端；本地按同一格式重出一份（ROI 图不在本地，故不重裁）。
        out = out_root / subdir
        files = exporter.export(result, [], out, save_roi=False,
                                export_cfg=self.config.export)
        result.meta["files"] = files
        return result, files, used


def _unique_subdirs(files: list[Path]) -> dict[Path, str]:
    """给每个输入文件分配唯一的产物子目录名 / one unique output subdir per input.

    默认用文件名（不含扩展名）；重名时追加 `_2`、`_3`… —— 扫描件里 `sub_a/page_001.png` 与
    `sub_b/page_001.png` 同时出现是常态，不去重会互相覆盖产物。
    """
    used: dict[str, int] = {}
    out: dict[Path, str] = {}
    for f in files:
        base = f.stem or "file"
        n = used.get(base, 0) + 1
        used[base] = n
        out[f] = base if n == 1 else f"{base}_{n}"
    return out
