"""FastAPI 应用 / FastAPI app —— 启动时按 config 加载**一个**后端，request 响应。

端点 / endpoints:
  GET  /health            —— 存活 + 当前后端/设备
  GET  /backends          —— 已注册后端 + 当前激活
  POST /ocr               —— JSON body: OCRRequest(path 或 image_b64)
  POST /ocr/upload        —— multipart 文件上传（图片/PDF）

后端只加载一次（懒加载：首个请求时真正 load 权重）。One backend, loaded once (lazily).
"""
from __future__ import annotations

import base64
import traceback

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from ..core.config import Config, load_config
from ..core.types import OCRRequest, OCRResult
from ..engine import OCRModule


def create_app(config: Config | str | None = None):
    cfg = config if isinstance(config, Config) else load_config(config)
    module = OCRModule(cfg)

    app = FastAPI(title="Agentic OCR Module", version="0.0.1")
    app.state.module = module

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
            import tempfile
            from pathlib import Path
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

    return app
