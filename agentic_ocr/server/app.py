"""FastAPI 应用 / FastAPI app —— 启动时按 config 加载**一个**主后端，request 响应。

端点 / endpoints:
  GET    /health                    —— 存活 + 后端/设备/质检/回退/并行/集群摘要
  GET    /backends                  —— 已注册后端 + 当前激活
  POST   /ocr                       —— JSON body: OCRRequest(path 或 image_b64)
  POST   /ocr/upload                —— multipart 单文件上传（图片/PDF）
  POST   /ocr/batch                 —— 多文件上传 或 JSON{dir}；异步返回 job_id（?wait=true 同步）
  GET    /ocr/jobs                  —— 任务列表
  GET    /ocr/jobs/{job_id}         —— 任务进度 + 结果
  GET    /ocr/jobs/{job_id}/download—— 该任务全部产物打包 zip
  DELETE /ocr/jobs/{job_id}         —— 取消并清理产物
  GET    /cluster/health            —— 各 worker 节点存活情况（coordinator 角色）

⚠️ `/ocr` 与 `/ocr/upload` 的响应 schema **只增字段不改形状** —— 下游（如 K12 的
`ocr_service_client`）按 `pages[].{index,width,height,markdown,blocks[].bbox}` 取值。
Response shape of the single-file endpoints is append-only; downstreams depend on it.

后端只加载一次（懒加载：首个请求时真正 load 权重）。One backend, loaded once (lazily).
"""
from __future__ import annotations

import base64
import tempfile
import traceback
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from ..core.config import Config, load_config
from ..core.types import BatchRequest, OCRRequest, OCRResult
from ..engine import OCRModule
from ..pipeline.jobs import JobStore


def create_app(config: Config | str | None = None):
    cfg = config if isinstance(config, Config) else load_config(config)
    module = OCRModule(cfg)
    jobs = JobStore(module.batch_runner(), cfg.output_dir)

    app = FastAPI(title="Agentic OCR Module", version="0.1.0")
    app.state.module = module
    app.state.jobs = jobs

    def _torch_probe() -> dict:
        """服务进程内实际看到的 torch/加速器状态（诊断 CPU/XPU 判定用）。"""
        try:
            import torch
            return {
                "torch": torch.__version__,
                "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
                "cuda_available": bool(torch.cuda.is_available()),
            }
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "backend": cfg.backend,
            "config_device": cfg.device,                       # config 里请求的设备
            "resolved_device": getattr(module.backend, "device", cfg.device),  # 实际用的设备
            "loaded": module.backend._loaded,
            "torch": _torch_probe(),                           # 服务进程内实测
            # 以下为能力摘要，便于客户端/运维一眼看清这台节点怎么配的
            "quality": {"enabled": cfg.quality.enabled, "judge": cfg.quality.judge,
                        "threshold": cfg.quality.threshold},
            "vlm_fallback": {"enabled": cfg.vlm_fallback.enabled,
                             "backend": cfg.vlm_fallback.backend},
            "parallel": {"workers": cfg.parallel.workers,
                         "batch_size": cfg.parallel.batch_size},
            "cluster": {"role": cfg.cluster.role, "nodes": len(cfg.cluster.active_nodes())},
            "export": {"formats": cfg.export.formats},
        }

    @app.get("/backends")
    def backends() -> dict:
        from ..core.registry import available_backends
        return {"active": cfg.backend, "available": available_backends()}

    @app.post("/ocr", response_model=OCRResult)
    def ocr(request: OCRRequest) -> OCRResult:
        """JSON 请求：path（服务端本地路径）或 image_b64（内联图片）。"""
        if not request.path and not request.image_b64:
            raise HTTPException(400, "需要 path 或 image_b64 / need path or image_b64")
        try:
            return module.process(request)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()      # 完整堆栈打到服务端控制台 / full stack to server console
            raise HTTPException(500, f"{type(e).__name__}: {e}")

    @app.post("/ocr/upload", response_model=OCRResult)
    def ocr_upload(
        file: UploadFile = File(...),
        data_type: str = Form("unknown"),
        save_roi: bool = Form(True),
    ) -> OCRResult:
        """multipart 文件上传：图片直传 base64，PDF 落临时文件再处理。"""
        raw = file.file.read()
        name = file.filename or "upload"
        if name.lower().endswith(".pdf"):
            tmp = Path(tempfile.gettempdir()) / f"aocr_upload_{name}"
            tmp.write_bytes(raw)
            req = OCRRequest(path=str(tmp), filename=name,
                             data_type=data_type, save_roi=save_roi)
        else:
            req = OCRRequest(image_b64=base64.b64encode(raw).decode(),
                             filename=name, data_type=data_type, save_roi=save_roi)
        try:
            return module.process(req)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()      # 完整堆栈打到服务端控制台 / full stack to server console
            raise HTTPException(500, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------ 批量
    @app.post("/ocr/batch")
    async def ocr_batch(
        files: list[UploadFile] | None = File(None),
        dir: str | None = Form(None),          # noqa: A002 —— 对应 BatchRequest.dir
        recursive: bool = Form(True),
        data_type: str = Form("unknown"),
        save_roi: bool = Form(True),
        workers: int | None = Form(None),
        batch_size: int | None = Form(None),
        wait: bool = False,                     # ?wait=true -> 同步跑完再返回
    ) -> dict:
        """文件夹批量 / 多文件上传。默认异步返回 job_id（大批量必须异步，否则 HTTP 超时）。

        两种投喂方式：① multipart 传多个 `files`；② `dir` = **服务端可见**的目录路径。
        """
        paths: list[str] = []
        if files:
            # 上传的文件落到该 job 的暂存目录 —— 服务端统一管理，客户端不用管路径。
            staging = Path(tempfile.mkdtemp(prefix="aocr_batch_"))
            for f in files:
                if not f.filename:
                    continue
                dest = staging / Path(f.filename).name
                dest.write_bytes(await f.read())
                paths.append(str(dest))
        if not paths and not dir:
            raise HTTPException(400, "需要上传 files 或指定服务端 dir / need files or dir")

        req = BatchRequest(dir=dir, paths=paths, recursive=recursive,
                           data_type=data_type, save_roi=save_roi,
                           workers=workers, batch_size=batch_size)
        try:
            job = jobs.submit(req, wait=wait)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        return job.snapshot()

    @app.get("/ocr/jobs")
    def list_jobs() -> dict:
        return {"jobs": jobs.list()}

    @app.get("/ocr/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"未知任务 / unknown job: {job_id}")
        return job.snapshot()

    @app.get("/ocr/jobs/{job_id}/download")
    def download_job(job_id: str) -> Response:
        blob = jobs.zip_artifacts(job_id)
        if blob is None:
            raise HTTPException(404, f"任务或产物不存在 / no artifacts for job: {job_id}")
        return Response(
            content=blob, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.zip"'})

    @app.delete("/ocr/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        ok = jobs.delete(job_id)
        if not ok:
            raise HTTPException(404, f"未知任务 / unknown job: {job_id}")
        return {"deleted": job_id}

    # ---------------------------------------------------------------- 集群
    @app.get("/cluster/health")
    def cluster_health() -> dict:
        return module.coordinator.status()

    return app
