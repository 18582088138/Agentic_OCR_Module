"""NiceGUI 界面 / NiceGUI app —— 上传图片或 PDF -> 跑当前后端 -> 展示 Markdown + ROI 缩略图。

轻量验证工具：后端由 config 选定（GUI 不做运行时切换，与整体设计一致）。
Lightweight demo tool. Backend is fixed by config (no runtime switching), matching the design.
"""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from ..core.config import Config, load_config
from ..core.types import OCRRequest
from ..engine import OCRModule


def create_gui(config: Config | str | None = None):
    """构建 GUI（注册页面），返回 nicegui.ui。不调用 ui.run（便于测试/嵌入）。"""
    from nicegui import run, ui

    cfg = config if isinstance(config, Config) else load_config(config)
    holder: dict = {"module": None}

    def get_module() -> OCRModule:
        if holder["module"] is None:
            holder["module"] = OCRModule(cfg)      # 懒加载后端 / lazy backend load
        return holder["module"]

    def _run_ocr(req: OCRRequest):
        return get_module().process(req)

    @ui.page("/")
    def index():  # noqa: ANN202
        ui.label("Agentic OCR Module").classes("text-2xl font-bold")
        ui.label(f"backend: {cfg.backend}  ·  device: {cfg.device}").classes("text-sm text-gray-500")

        status = ui.label("").classes("text-sm")
        md_view = ui.markdown("").classes("w-full border p-2 rounded bg-gray-50")
        roi_title = ui.label("").classes("text-sm font-semibold")
        roi_row = ui.row().classes("flex-wrap gap-2")

        async def handle_upload(e):  # noqa: ANN001
            status.text = f"处理中 / running ({cfg.backend})… 首次会加载模型，请稍候"
            md_view.content = ""
            roi_row.clear()
            roi_title.text = ""
            data = e.content.read()
            name = e.name or "upload"

            if name.lower().endswith(".pdf"):
                tmp = Path(tempfile.gettempdir()) / f"aocr_gui_{name}"
                tmp.write_bytes(data)
                req = OCRRequest(path=str(tmp), filename=name)
            else:
                req = OCRRequest(image_b64=base64.b64encode(data).decode(), filename=name)

            try:
                res = await run.io_bound(_run_ocr, req)          # 不阻塞事件循环
            except Exception as ex:  # noqa: BLE001
                status.text = f"失败 / error: {type(ex).__name__}: {ex}"
                return

            status.text = (f"完成 / done: {len(res.pages)} 页, {res.elapsed_s}s, "
                           f"device={res.device}")
            md_view.content = res.markdown or "*(无文本 / no text)*"

            rois = [r for p in res.pages for r in p.rois if r.image_path]
            if rois:
                roi_title.text = f"ROI 截图 / crops ({len(rois)})"
                for r in rois:
                    with roi_row:
                        with ui.card().tight():
                            ui.image(r.image_path).classes("w-32 h-32 object-contain")
                            ui.label(r.type.value).classes("text-xs text-center")

        ui.upload(on_upload=handle_upload, auto_upload=True, label="上传图片/PDF / upload") \
            .classes("w-full").props("accept='image/*,.pdf'")

    return ui


def run_gui(config: Config | str | None = None, *, host: str = "127.0.0.1",
            port: int = 8080, show: bool = True) -> None:
    """启动 GUI（阻塞）。Launch the GUI (blocking)."""
    ui = create_gui(config)
    ui.run(host=host, port=port, show=show, title="Agentic OCR Module", reload=False)
