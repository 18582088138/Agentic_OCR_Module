# Agentic OCR Module

轻量、可插拔、可**本地部署**的 OCR 功能模块 —— 输入 图片/PDF，输出 **Markdown + JSON**
（数据类型 / OCR 文本 / layout / 表格·公式·图表·插图的 ROI 截图）。
既可作为 Python 库调用，也可起 HTTP 服务（request 响应）或轻量 GUI；
可独立使用，也可作为积木集成进 Agent。主打 Intel 硬件（XPU/GPU/NPU 可选），Windows / Linux。

> A lightweight, pluggable, locally-deployable OCR module. Image/PDF → Markdown + JSON
> (+ cropped ROIs). Usable as a library, an HTTP service, or a GUI.

## 设计要点 / design

- **运行时只加载一个 OCR 后端**（由 `configs/config.yaml` 的 `backend` 选定）。切换模型 = 改一行。
- **多后端按 pyproject extras 隔离安装** → 回避 transformers 版本互斥；同一环境只装一个后端的依赖。
- 统一数据契约 `OCRResult`；后端只负责"单页图 → PageResult"，分页/ROI 截图/导出由 engine 统一处理。

## 后端矩阵 / backends

| backend | 模型 | 安装 extra | 环境要点 |
|---|---|---|---|
| `mineru` (默认) | MinerU2.5 | 见下「MinerU 安装」 | tf4.x；vlm-engine 最快 |
| `paddleocr_vl` | PaddleOCR-VL | `[paddleocr-vl]` | tf4.55–4.57，可与 mineru 共存 |
| `glmocr` | GLM-OCR | `[glmocr]` | **tf≥5**，与上面两者互斥 |
| `api` | OCR/Omni/VLM API | `[api]` | OpenAI-compatible，无需本地权重 |
| `dummy` | — | 无 | 零依赖，离线自测流水线 |

> torch(+XPU) 与 MinerU 的 Intel 加速轮子需按平台单独装；不提供一次装满的 `[all]`（版本互斥）。

### MinerU 安装（Intel XPU fork）

MinerU 默认后端用带 Intel XPU 加速的 fork，需 `--no-build-isolation`（代理环境无法在隔离构建里抓
setuptools），故**单独安装**而非走 extra：

```bash
# 前置：已装 torch(+xpu)、transformers 4.x 的环境（如 conda ov_env_py312）
pip install "git+https://github.com/18582088138/MinerU-intel-xpu.git" --no-build-isolation
```

运行 MinerU 后端务必设 `MINERU_DEVICE_MODE=xpu`（默认 cpu 会极慢）。

## 快速开始 / quick start

```python
from agentic_ocr import OCRModule, OCRRequest
mod = OCRModule()                       # 读 configs/config.yaml 选后端
res = mod.process("paper.pdf")          # 或 OCRRequest(path=..., pages=[1,2], data_type=...)
print(res.markdown)                     # 产物路径见 res.meta["files"]
```

命令行 / CLI · 服务 / server · 界面 / GUI：

```bash
agentic-ocr input.pdf --backend dummy --out ./outputs   # 单次识别（需求 12 cmd 启动）
agentic-ocr --list-backends
python -m agentic_ocr.server --backend mineru --port 8000  # HTTP 服务：POST /ocr, /ocr/upload
python -m agentic_ocr.gui    --backend mineru              # NiceGUI 轻量界面（需求 11）
```

下载权重 / download（需求 10，默认 HF，可切 ModelScope）：

```bash
python scripts/download_models.py mineru            # -> ./models/mineru25
python scripts/download_models.py glmocr --source modelscope
```

E2E benchmark（需求 9，每个 model = 一次 --backend）：

```bash
MINERU_DEVICE_MODE=xpu python benchmarks/bench.py --backend mineru --pages 1,16
python benchmarks/bench.py --backend paddleocr_vl --pages 1,16   # ov_env_py312
python benchmarks/bench.py --backend glmocr --pages 1,16         # conda test_py312
```

## 状态 / status（M0–M4 完成并在真实扫描页验证）

| 后端 | 验证 | 每页耗时(page_001, XPU) | 产出 |
|---|---|---|---|
| mineru（默认） | ✅ 真实页 | ~194s (vlm-engine) | blocks(全类型)+ROI(表格/公式/图/插图)+原生 md |
| paddleocr_vl | ✅ 真实页 | ~121s (2 次生成) | Spotting 行框 blocks + md（rois 空） |
| glmocr | ✅ 真实页(test_py312) | ~85s | md（无坐标） |
| api | ✅ mock | 取决于服务 | md（无几何） |
| dummy | ✅ 离线 | <0.1s | 流水线自测 |

- 库调用 / CLI / FastAPI 服务 / NiceGUI 四条路径均跑通；离线套件 **17 passed / 3 skipped**（重 E2E 守卫，opt-in）。
- 后续 M5：手写/印刷区分 · OpenVINO-NPU · MCP 封装 · 部署打包（Docker / exe / wheel）。

## 测试 / test

```bash
# 离线套件（零网络/模型）/ offline suite
C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/ -q
# opt-in 重 E2E / heavy E2E
RUN_MINERU_E2E=1 MINERU_DEVICE_MODE=xpu <py> -m pytest tests/test_mineru_backend.py -q -s
RUN_PADDLE_E2E=1 <py> -m pytest tests/test_m3_backends.py::test_paddleocr_vl_e2e -q -s
```
