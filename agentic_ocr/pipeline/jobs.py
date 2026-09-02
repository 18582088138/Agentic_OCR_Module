"""异步批量任务 / async batch jobs —— 提交即返回 job_id，进度与结果轮询取。

大文件夹同步返回必然撞 HTTP 超时（真实扫描件 VLM 单页可达百秒），故批量默认异步：
    POST /ocr/batch        -> {job_id}
    GET  /ocr/jobs/{id}    -> 进度 + 结果
    GET  /ocr/jobs/{id}/download -> 产物 zip

实现刻意简单：内存字典 + 后台线程，产物落 `<output_dir>/jobs/<job_id>/`。
服务重启后 job 记录丢失（**产物仍在磁盘**）；POC 阶段不引 redis/celery。
Deliberately simple: in-memory registry + worker thread; artifacts persist on disk.
"""
from __future__ import annotations

import io
import logging
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Optional

from ..core.types import BatchRequest, BatchResult, JobStatus

logger = logging.getLogger("agentic_ocr.jobs")


class Job:
    """一次批量任务的可观测状态 / observable state of one batch job."""

    def __init__(self, job_id: str, request: BatchRequest, out_dir: Path):
        self.id = job_id
        self.request = request
        self.out_dir = out_dir
        self.created_at = time.time()
        self.status: JobStatus = JobStatus.pending
        self.done = 0
        self.total = 0
        self.last = ""                       # 最近完成的文件名 / last finished file
        self.error: Optional[str] = None
        self.result: Optional[BatchResult] = None
        self.cancel = threading.Event()

    def snapshot(self) -> dict:
        """线程安全的只读快照（字段都是原子读）/ progress snapshot."""
        d = {
            "job_id": self.id,
            "status": self.status.value,
            "done": self.done,
            "total": self.total,
            "last": self.last,
            "error": self.error,
            "out_dir": str(self.out_dir),
            "created_at": self.created_at,
        }
        if self.result is not None:
            d["result"] = self.result.model_dump(mode="json")
        return d


class JobStore:
    """内存 job 注册表 + 后台执行 / in-memory job registry with a worker thread."""

    def __init__(self, runner, output_dir: str | Path):
        self.runner = runner                 # BatchRunner
        self.root = Path(output_dir) / "jobs"
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- public
    def submit(self, request: BatchRequest, *, wait: bool = False) -> Job:
        """提交任务。wait=True 时同步跑完再返回（小批量用）。"""
        job_id = uuid.uuid4().hex[:12]
        job = Job(job_id, request, self.root / job_id)
        with self._lock:
            self._jobs[job_id] = job
        if wait:
            self._execute(job)
        else:
            threading.Thread(target=self._execute, args=(job,), daemon=True,
                             name=f"aocr-job-{job_id}").start()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[dict]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [{"job_id": j.id, "status": j.status.value, "done": j.done,
                 "total": j.total, "created_at": j.created_at} for j in jobs]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.status in (JobStatus.done, JobStatus.failed):
            return False
        job.cancel.set()
        return True

    def delete(self, job_id: str) -> bool:
        """移除记录并删除产物目录 / drop the record and its artifacts."""
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        job.cancel.set()
        import shutil
        shutil.rmtree(job.out_dir, ignore_errors=True)
        return True

    def zip_artifacts(self, job_id: str) -> Optional[bytes]:
        """把该 job 的产物目录打包成 zip 字节 / zip the job output directory."""
        job = self.get(job_id)
        if job is None or not job.out_dir.exists():
            return None
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(job.out_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(job.out_dir).as_posix())
        return buf.getvalue()

    # --------------------------------------------------------------- internal
    def _execute(self, job: Job) -> None:
        job.status = JobStatus.running
        try:
            job.total = len(self.runner.resolve_inputs(job.request))
        except Exception as e:      # noqa: BLE001 —— 输入解析失败即判 failed
            job.status = JobStatus.failed
            job.error = f"{type(e).__name__}: {e}"
            logger.warning("任务输入解析失败 / job input error %s: %s", job.id, job.error)
            return

        def on_progress(done: int, total: int, last: str) -> None:
            job.done, job.total, job.last = done, total, last

        try:
            job.result = self.runner.run(job.request, job.out_dir, job_id=job.id,
                                         on_progress=on_progress, cancel=job.cancel)
            job.status = job.result.status
            job.done = job.result.done + job.result.failed
        except Exception as e:      # noqa: BLE001
            job.status = JobStatus.failed
            job.error = f"{type(e).__name__}: {e}"
            logger.exception("批量任务失败 / job failed %s", job.id)
