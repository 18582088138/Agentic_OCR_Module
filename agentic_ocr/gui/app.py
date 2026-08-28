"""NiceGUI 界面 / NiceGUI app —— 上传图片或 PDF -> 跑当前后端 -> 展示 Markdown + ROI 缩略图。

支持**多文件一次上传**：多于一个文件时走批量流水线（并行 + 汇总表），单文件仍走原来的
单文件视图（Markdown + ROI 缩略图）。

带进度反馈：进度条 + 加载动画 + 分步日志（读取→加载模型→逐页识别→质检→回退→导出）。
OCR 在后台线程跑（不阻塞事件循环），用 ui.timer 轮询共享状态安全刷新 UI。
后端由 config 选定（GUI 不做运行时切换，与整体设计一致）。
"""
from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

from ..core.config import Config, load_config
from ..core.types import OCRRequest
from ..engine import OCRModule


def create_gui(config: Config | str | None = None):
    """构建 GUI（注册页面），返回 nicegui.ui。不调用 ui.run（便于测试/嵌入）。"""
    from nicegui import ui

    cfg = config if isinstance(config, Config) else load_config(config)
    holder: dict = {"module": None}

    def get_module() -> OCRModule:
        if holder["module"] is None:
            holder["module"] = OCRModule(cfg)      # 懒加载后端 / lazy backend load
        return holder["module"]

    @ui.page("/")
    def index():  # noqa: ANN202
        ui.label("Agentic OCR Module").classes("text-2xl font-bold")
        ui.label(f"backend: {cfg.backend}  ·  device: {cfg.device}") \
            .classes("text-sm text-gray-500")

        with ui.row().classes("items-center gap-3 w-full"):
            spinner = ui.spinner(size="lg")
            spinner.visible = False
            status = ui.label("等待上传 / waiting for upload").classes("text-sm")
        progress = ui.linear_progress(value=0, show_value=False).classes("w-full")
        progress.visible = False

        # 两阶段计时 / per-stage timers（加载模型 vs 模型推理，分别统计耗时）
        with ui.row().classes("gap-6"):
            load_stat = ui.label("模型加载 / load: —").classes("text-sm font-mono")
            infer_stat = ui.label("模型推理 / inference: —").classes("text-sm font-mono")

        log = ui.log(max_lines=60).classes("w-full h-32 text-xs")

        md_view = ui.markdown("").classes("w-full border p-2 rounded bg-gray-50")
        roi_title = ui.label("").classes("text-sm font-semibold")
        roi_row = ui.row().classes("flex-wrap gap-2")

        batch_table = ui.column().classes("w-full")

        _STAGE_MSG = {
            "load": "加载模型中（首次较慢）… / loading model…",
            "export": "导出 Markdown / HTML / JSON / ROI… / exporting…",
        }

        # ---------------------------------------------------------- 多文件批量
        # 多于 1 个文件 -> 批量流水线；共享同一后端实例，产物落 <output>/gui_batch/。
        pending: dict = {"files": [], "timer": None}

        def _run_batch(paths: list[str]) -> None:
            """把已落盘的多个文件交给批量执行器，表格展示每文件质量/耗时/节点。"""
            from ..core.types import BatchRequest

            spinner.visible = True
            progress.visible = True
            progress.value = 0
            log.push(f"批量模式 / batch mode: {len(paths)} 个文件")
            st: dict = {"done": 0, "total": len(paths), "last": "",
                        "result": None, "error": None, "finished": False,
                        "t0": time.perf_counter()}

            def on_progress(done: int, total: int, last: str) -> None:
                st["done"], st["total"], st["last"] = done, total, last

            def work() -> None:
                try:
                    req = BatchRequest(paths=paths)
                    st["result"] = get_module().process_batch(
                        req, out_dir=str(Path(cfg.output_dir) / "gui"),
                        on_progress=on_progress)
                except Exception as ex:  # noqa: BLE001
                    st["error"] = ex
                finally:
                    st["finished"] = True

            threading.Thread(target=work, daemon=True).start()

            def tick() -> None:
                el = time.perf_counter() - st["t0"]
                if st["total"]:
                    progress.value = st["done"] / st["total"]
                status.text = (f"批量运行中 / running {el:.0f}s · "
                               f"{st['done']}/{st['total']} · {st['last']}")
                if not st["finished"]:
                    return
                timer.active = False
                spinner.visible = False
                if st["error"] is not None:
                    status.text = f"失败 / error: {type(st['error']).__name__}: {st['error']}"
                    log.push(str(st["error"]))
                    return
                res = st["result"]
                progress.value = 1.0
                status.text = (f"完成 / done · {res.done} ok / {res.failed} failed / "
                               f"{res.total} total · {res.elapsed_s}s")
                _render_batch(res)

            timer = ui.timer(0.2, tick)

        def _render_batch(res) -> None:
            """批量结果表 —— 每文件：状态 / 质量 / 回退页数 / 页数 / 耗时 / 节点。"""
            batch_table.clear()
            with batch_table:
                ui.label(f"批量结果 / batch results ({res.total})") \
                    .classes("text-sm font-semibold")
                rows = []
                for r in res.results:
                    q = r.result.quality if r.result else None
                    fb = (r.result.meta.get("fallback_pages") if r.result else None) or []
                    rows.append({
                        "file": r.source,
                        "status": r.error or r.status,
                        "quality": f"{q.verdict.value}({q.score})" if q else "-",
                        "fallback": len(fb),
                        "pages": len(r.result.pages) if r.result else 0,
                        "elapsed": f"{r.elapsed_s:.1f}s",
                        "node": r.node,
                    })
                ui.table(columns=[
                    {"name": k, "label": lbl, "field": k, "align": "left"}
                    for k, lbl in [("file", "文件 / file"), ("status", "状态 / status"),
                                   ("quality", "质量 / quality"),
                                   ("fallback", "回退页 / fallback"),
                                   ("pages", "页 / pages"),
                                   ("elapsed", "耗时 / elapsed"), ("node", "节点 / node")]
                ], rows=rows).classes("w-full")
                for k, v in (res.files or {}).items():
                    ui.label(f"{k}: {v}").classes("text-xs font-mono text-gray-500")

        async def handle_upload(e):  # noqa: ANN001
            """每个文件触发一次；先落盘暂存，防抖后再决定走单文件还是批量。

            NiceGUI 的多选上传是**逐个文件**回调的，所以这里不能立刻开跑 —— 等 0.8s
            没有新文件到达，才知道用户到底传了几个。
            """
            data = await e.file.read()                 # NiceGUI 3.x: e.file.read() 是 async
            name = e.file.name or "upload"
            staged = Path(tempfile.gettempdir()) / f"aocr_gui_{name}"
            staged.write_bytes(data)
            pending["files"].append(str(staged))

            if not pending["files"][:-1]:              # 本轮第一个文件 -> 重置 UI
                log.clear()
                md_view.content = ""
                roi_row.clear()
                roi_title.text = ""
                batch_table.clear()
            log.push(f"读取文件 / read: {name} ({len(data)} bytes)")
            status.text = f"已接收 {len(pending['files'])} 个文件… / received"

            if pending["timer"] is not None:
                pending["timer"].active = False
            pending["timer"] = ui.timer(0.8, _dispatch, once=True)

        def _dispatch() -> None:
            """防抖结束：1 个文件走单文件视图，多个走批量流水线。"""
            files, pending["files"], pending["timer"] = pending["files"], [], None
            if not files:
                return
            if len(files) == 1:
                _run_single(files[0])
            else:
                _run_batch(files)

        def _run_single(path: str) -> None:
            name = Path(path).name.replace("aocr_gui_", "", 1)
            spinner.visible = True
            progress.visible = True
            progress.value = 0
            req = OCRRequest(path=path, filename=name)

            # 共享状态（worker 线程写，timer 主线程读）/ shared progress state
            # ts[stage] = 该阶段边界的精确时间戳（在回调里 stamp，非轮询，避免 0.2s 误差）
            st: dict = {"stage": "start", "done": 0, "total": 0,
                        "result": None, "error": None, "finished": False,
                        "t0": time.perf_counter(), "seen": set(),
                        "ts": {}, "t_end": None}

            def on_progress(stage: str, done: int, total: int) -> None:
                st["stage"], st["done"], st["total"] = stage, done, total
                st["ts"].setdefault(stage, time.perf_counter())   # 首次到达即打点

            def work() -> None:
                try:
                    st["result"] = get_module().process(req, on_progress=on_progress)
                except Exception as ex:  # noqa: BLE001
                    st["error"] = ex
                finally:
                    st["t_end"] = time.perf_counter()
                    st["finished"] = True

            threading.Thread(target=work, daemon=True).start()

            def _fmt(dur: float | None) -> str:
                return f"{dur:.1f}s" if dur is not None else "…"

            def _update_stats(now: float) -> None:
                ts = st["ts"]
                # 模型加载耗时 = load -> infer；未到 infer 则用 now 显示实时值
                if "load" in ts:
                    end = ts.get("infer", now)
                    running = "infer" not in ts
                    load_stat.text = (f"模型加载 / load: {_fmt(end - ts['load'])}"
                                      + (" ⏳" if running else " ✓"))
                # 模型推理耗时 = infer -> export；未到 export 则用 now
                if "infer" in ts:
                    end = ts.get("export", now)
                    running = "export" not in ts
                    infer_stat.text = (
                        f"模型推理 / inference: {_fmt(end - ts['infer'])} "
                        f"({st['done']}/{st['total']} 页)"
                        + (" ⏳" if running else " ✓"))

            def tick() -> None:
                now = time.perf_counter()
                el = now - st["t0"]
                if st["total"]:
                    if st["stage"] == "page":
                        progress.value = st["done"] / st["total"]
                    elif st["stage"] == "export":
                        progress.value = 1.0
                _update_stats(now)
                # 记录阶段变化到日志（去重）/ log stage transitions once
                key = (st["stage"], st["done"])
                if key not in st["seen"]:
                    st["seen"].add(key)
                    ts = st["ts"]
                    if st["stage"] == "infer":
                        log.push(f"模型加载完成 / model loaded in "
                                 f"{_fmt(ts['infer'] - ts['load'])}")
                    elif st["stage"] == "page":
                        log.push(f"推理第 {st['done']}/{st['total']} 页… / page {st['done']}")
                    elif st["stage"] in _STAGE_MSG:
                        log.push(_STAGE_MSG[st["stage"]])
                phase = {"load": "加载模型", "infer": "推理", "page": "推理",
                         "export": "导出"}.get(st["stage"], st["stage"])
                status.text = f"运行中 / running {el:.0f}s · {phase}"

                if st["finished"]:
                    timer.active = False
                    spinner.visible = False
                    _update_stats(st["t_end"] or now)
                    if st["error"] is not None:
                        status.text = f"失败 / error: {type(st['error']).__name__}: {st['error']}"
                        log.push(str(st["error"]))
                        return
                    res = st["result"]
                    progress.value = 1.0
                    ld = st["ts"].get("infer", 0) - st["ts"].get("load", 0)
                    inf = st["ts"].get("export", 0) - st["ts"].get("infer", 0)
                    q = res.quality
                    qtxt = (f" · 质量 {q.verdict.value}({q.score})" if q else "")
                    status.text = (f"完成 / done · {len(res.pages)} 页 · 总 {res.elapsed_s}s "
                                   f"(加载 {ld:.1f}s / 推理 {inf:.1f}s) · device={res.device}"
                                   + qtxt)
                    log.push(f"完成 / done — 加载 {ld:.1f}s, 推理 {inf:.1f}s")
                    if q and q.issues:
                        log.push("质检 / quality: " + "; ".join(q.issues[:3]))
                    fb = res.meta.get("fallback_pages") or []
                    if fb:
                        log.push(f"VLM 回退页 / fallback pages: {fb}")
                    for k, v in (res.meta.get("files") or {}).items():
                        log.push(f"{k}: {v}")
                    md_view.content = res.markdown or "*(无文本 / no text)*"
                    rois = [r for p in res.pages for r in p.rois if r.image_path]
                    if rois:
                        roi_title.text = f"ROI 截图 / crops ({len(rois)})"
                        for r in rois:
                            with roi_row:
                                with ui.card().tight():
                                    ui.image(r.image_path).classes("w-32 h-32 object-contain")
                                    ui.label(r.type.value).classes("text-xs text-center")

            timer = ui.timer(0.2, tick)

        ui.upload(on_upload=handle_upload, auto_upload=True, multiple=True,
                  label="上传图片/PDF（可多选 = 批量）/ upload (multi-select = batch)") \
            .classes("w-full").props("accept='image/*,.pdf' multiple")

    return ui


def run_gui(config: Config | str | None = None, *, host: str = "127.0.0.1",
            port: int = 8080, show: bool = True) -> None:
    """启动 GUI（阻塞）。Launch the GUI (blocking)."""
    ui = create_gui(config)
    ui.run(host=host, port=port, show=show, title="Agentic OCR Module", reload=False)
