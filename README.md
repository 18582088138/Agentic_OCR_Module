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

> 一键装：`pip install -e ".[all]" --no-build-isolation`（含除 glmocr 外的全部）；`glmocr` 因 tf 版本互斥单独装。torch(+XPU) 按平台单独装（见「安装环境」）。

### MinerU 安装（Intel XPU fork）

MinerU 默认后端用带 Intel XPU 加速的 fork，需 `--no-build-isolation`（代理环境无法在隔离构建里抓
setuptools），故**单独安装**而非走 extra：

```bash
# 前置：已装 torch(+xpu)、transformers 4.x 的环境（如 conda ov_env_py312）
pip install "git+https://github.com/18582088138/MinerU-intel-xpu.git" --no-build-isolation
```

运行 MinerU 后端务必设 `MINERU_DEVICE_MODE=xpu`（默认 cpu 会极慢）。

## 安装环境 / installation

前置：Python **3.10+**（建议独立 conda 环境）。Windows 与 Linux 步骤一致，仅解释器/激活方式不同。

> ⚠️ **顺序很重要：必须先装 torch，再装 extras。** pip 依赖元数据无法携带 index-url，若先装
> extras，`accelerate`/`torchvision` 会从 PyPI 默认源把 torch 拉成 **CUDA 版**（Linux 上默认），
> 在 Intel 机器上就会变成"检测不到 XPU、静默跑 CPU"（`+cu130` 那个坑）。故 torch 用带 index 的
> `requirements-{xpu,cuda,cpu}.txt` **先装**。

**① 建环境 + 装 torch（按硬件选一个 requirements 文件；本地后端都依赖）**
```bash
conda create -n agentic_ocr python=3.12 -y
conda activate agentic_ocr
pip install -r requirements-xpu.txt     # Intel XPU（验证于 torch 2.13.0+xpu / torchvision 0.28.0+xpu）
# 或 NVIDIA： pip install -r requirements-cuda.txt
# 或 纯 CPU： pip install -r requirements-cpu.txt
```
装完自查（用同一个 python）：`python -c "import torch;print(torch.__version__, torch.xpu.is_available())"` → 期望 `...+xpu True`。

**② 再装本模块 + 全部依赖（除 glmocr）**
```bash
# torch 已装好，pip 不会再替换它；[all] 含 mineru git fork → 加 --no-build-isolation
pip install -e ".[all]" --no-build-isolation
```

**③ 需要 GLM-OCR 时再单独装（tf≥5，与上面互斥 → 建议独立 conda 环境）**
```bash
pip install -e ".[glmocr]"
```
> ⚠️ **transformers 版本互斥**：`[all]` 里的 mineru/paddleocr_vl 用 tf4.x（可同环境）；`glmocr` 用 tf≥5，故**不**并入 `[all]`，需单独环境安装。

<details><summary>按后端精简安装（可选，不想装全部时）</summary>

```bash
pip install -e ".[serve,gui,api,download]"                # 仅服务/界面/API/下载
pip install "git+https://github.com/18582088138/MinerU-intel-xpu.git" --no-build-isolation  # MinerU
pip install -e ".[paddleocr-vl]"                          # PaddleOCR-VL
```
</details>

**④ 下载权重**
```bash
python scripts/download_models.py mineru            # 默认 HuggingFace
python scripts/download_models.py glmocr --source modelscope
```

**Windows / Linux 差异**
- 激活环境：两者都 `conda activate agentic_ocr`（Windows 用 cmd/Anaconda Prompt）。
- 代理：模型**下载**需代理 ON；**本地服务**需代理 OFF（`serve.py`/下载脚本已自动处理）。
- 防火墙（仅跨节点）：Windows `netsh advfirewall`；Linux `firewall-cmd`/`ufw` 放行端口。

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

## HTTP 服务 · 最小实现跨节点测试 / minimal HTTP test

两个独立脚本：`scripts/serve.py`（服务端，默认 bind `0.0.0.0` 跨节点可达）+ `scripts/client.py`
（客户端，**纯 Python 标准库**，拷到任意有 Python 的节点即可用，**无需安装本模块**）。

**① 服务端（任一节点）** — 启动后打印 local / remote 地址，跨节点用 remote 那行：

```bash
# Linux (bash)
MINERU_DEVICE_MODE=xpu python scripts/serve.py --backend mineru --port 8000
python scripts/serve.py --backend dummy --port 8000        # 秒级验证通路
```
```bat
:: Windows (cmd)
set MINERU_DEVICE_MODE=xpu
python scripts\serve.py --backend mineru --port 8000
```

**② 客户端（本机或其他节点）** — 本机用 `127.0.0.1`，跨节点用服务端的 IP：

```bash
# Linux (bash)
python scripts/client.py --url http://127.0.0.1:8000    --file /path/page.png
python scripts/client.py --url http://10.239.1.23:8000  --file /path/doc.pdf --out result.json
```
```bat
:: Windows (cmd)
python scripts\client.py --url http://127.0.0.1:8000   --file C:/path/page.png
python scripts\client.py --url http://10.239.1.23:8000 --file C:/path/doc.pdf --out result.json
```

**③ curl / 浏览器直测（Windows 10+ 与 Linux 都自带 curl）**

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/ocr/upload -F "file=@/path/page.png"   # Windows 路径用 C:/...
```
浏览器交互式：打开 `http://<服务端IP>:8000/docs`（Swagger，选文件 → Execute）。

**跨节点要点**
- 服务端必须 bind `0.0.0.0`（`serve.py` 默认）；`127.0.0.1` 只能本机连。
- 防火墙放行端口：Windows `netsh advfirewall firewall add rule name="aocr8000" dir=in action=allow protocol=TCP localport=8000`；Linux `sudo firewall-cmd --add-port=8000/tcp` 或 `sudo ufw allow 8000`。
- 代理：`client.py` 已强制不走代理；若用 `curl` 手测内网 IP，加 `--noproxy '*'` 或设 `NO_PROXY`。
- 超时：mineru **首个**请求要加载模型（几分钟），`client.py` 默认 `--timeout 1800`。

## 状态 / status（M0–M4 完成并在真实扫描页验证）

| 后端 | 验证 | 每页耗时(page_001, XPU) | 产出 |
|---|---|---|---|
| mineru（默认） | ✅ 真实页 | ~194s (vlm-engine) | blocks(全类型)+ROI(表格/公式/图/插图)+原生 md |
| paddleocr_vl | ✅ 真实页 | ~121s (2 次生成) | Spotting 行框 blocks + md（rois 空） |
| glmocr | ✅ 真实页(test_py312) | ~85s | md（无坐标） |
| api | ✅ mock | 取决于服务 | md（无几何） |
| dummy | ✅ 离线 | <0.1s | 流水线自测 |

- 库调用 / CLI / FastAPI 服务 / NiceGUI 四条路径均跑通；离线套件 **19 passed / 3 skipped**（重 E2E 守卫，opt-in）。
- 后续 M5：手写/印刷区分 · OpenVINO-NPU · MCP 封装 · 部署打包（Docker / exe / wheel）。

## 测试 / test

```bash
# 离线套件（零网络/模型）/ offline suite
C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/ -q
# opt-in 重 E2E / heavy E2E
RUN_MINERU_E2E=1 MINERU_DEVICE_MODE=xpu <py> -m pytest tests/test_mineru_backend.py -q -s
RUN_PADDLE_E2E=1 <py> -m pytest tests/test_m3_backends.py::test_paddleocr_vl_e2e -q -s
```
