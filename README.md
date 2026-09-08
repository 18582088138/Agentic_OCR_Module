# Agentic OCR Module

轻量、可插拔、可**本地部署**的 OCR 功能模块 —— 输入 图片/PDF，输出 **Markdown + JSON**
（数据类型 / OCR 文本 / layout / 表格·公式·图表·插图的 ROI 截图）。
既可作为 Python 库调用，也可起 HTTP 服务（request 响应）或轻量 GUI；
可独立使用，也可作为积木集成进 Agent。主打 Intel 硬件（XPU/GPU/NPU 可选），Windows / Linux。

> A lightweight, pluggable, locally-deployable OCR module. Image/PDF → Markdown + JSON
> (+ cropped ROIs). Usable as a library, an HTTP service, or a GUI.

## 设计要点 / design

- **用户只管上传、拿结果**：文件处理、分页、预处理、推理、质检、回退、导出 —— 全在服务端完成。
- **质量级联**：轻量 CV 类 OCR（PP-OCRv6）打底，**只对质量不足的那一页**回退备用后端（MinerU，慢但带版面）。
- **质检不接 LLM**：纯规则、零模型、毫秒级 —— 判官若要 ~4B 才有判别力，就抵消了走轻量 CV 路线的意义。
- **两级并行**：单节点 `workers`(文件级) + `batch_size`(页级真批)；多节点 coordinator 分派数据并行。
- **一个 config 定所有**：模型选型 / 质检 / 回退 / 并行度 / 节点拓扑 / 产物格式，全在 `configs/config.yaml`。
- 统一数据契约 `OCRResult`；后端只负责"单页图 → PageResult"，分页/质检/ROI 截图/导出由上层统一处理。
- 产物：**Markdown + HTML + JSON**（+ ROI 截图），批量另出 `summary.json` + `index.html` 汇总页。

```
上传(单文件/文件夹)
   └─ BatchRunner  ── 车道调度 ─┬─ 本地 ×workers ─┐
                               └─ 远端节点 ×N ───┤
                                                 ▼
         CascadeRunner: 主后端 ppocr(批) → 逐页规则质检 → poor 的页 → 备用后端 mineru → 取优
                                                 ▼
                          exporter: result.{md,html,json} + roi/ + 批量 index.html
```

## 后端矩阵 / backends

| backend | 类型 | 模型 | 安装 extra | 环境要点 |
|---|---|---|---|---|
| **`ppocr`（默认主后端，最快）** | **CV** | PP-OCRv6 (det+rec ONNX) | `[ppocr]` | **OpenVINO 直跑 ONNX，不装 paddlepaddle** → 无 torch 依赖冲突；Intel iGPU/NPU 可用；实测 **~1.5s/页** |
| `mineru`（默认备用后端） | **CV**(pipeline) / VLM(vlm-engine) | MinerU2.5 | 见下「MinerU 安装」 | tf4.x；`pipeline` = CV 路线（~29s/页），但**有表格结构与 ROI 截图** |
| `paddleocr_vl`（可选备用） | VLM | PaddleOCR-VL | `[paddleocr-vl]` | tf4.55–4.57，可与 mineru 共存 |
| `glmocr` | VLM | GLM-OCR | `[glmocr]` | **tf≥5**，与上面两者互斥 |
| `api` | VLM(远端) | OCR/Omni/VLM API | `[api]` | OpenAI-compatible，无需本地权重 |
| `dummy` | — | — | 无 | 零依赖，离线自测流水线 |

> **为什么这样搭**：`ppocr` 快 ~19×，但它是纯文本检测+识别，不做视觉区域分类 —— `rois` 为空、
> 表格被拆成一行行文字。`mineru` 慢但有**表格 HTML 结构 + 表格/公式/插图的 ROI 截图**，正好补上
> 这块，所以做备用后端。若你的场景**每页都要**逐题截图/表格结构（如 K12），直接把 `backend`
> 设成 `mineru` 即可。

### PP-OCRv6 安装（OpenVINO 路线）

官方把 PP-OCRv6 的 **ONNX 权重单独发在 HF**，而 OpenVINO 能直接 `read_model()` 读 ONNX ——
所以这条路**完全不需要 paddlepaddle**，也就没有它和 torch 的依赖冲突；顺带能用 Intel iGPU/NPU。

```bash
pip install -e ".[ppocr]"                                   # openvino + opencv + pyclipper + shapely
python scripts/download_models.py ppocr --tier medium        # det+rec 两个 ONNX（需代理 ON）
# tier: medium(准) | small | tiny(最快最小)
```
权重默认落 `models/ppocrv6/`（即 `download_models.py` 的 `--dir` 默认值），可用 config `ppocr.model_dir` 覆盖。
预处理/后处理常量（DB 阈值、归一化、CTC 字典）全部从权重自带的 `inference.yml` 读，与官方实现对齐。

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
python scripts/download_models.py ppocr --tier medium   # 默认主后端权重
python scripts/download_models.py mineru                # 默认备用后端，默认 HuggingFace
python scripts/download_models.py glmocr --source modelscope
```

**Windows / Linux 差异**
- 激活环境：两者都 `conda activate agentic_ocr`（Windows 用 cmd/Anaconda Prompt）。
- 代理：模型**下载**需代理 ON；**本地服务**需代理 OFF（`serve.py`/下载脚本已自动处理）。
- 防火墙（仅跨节点）：Windows `netsh advfirewall`；Linux `firewall-cmd`/`ufw` 放行端口。

## 快速开始 / quick start

```python
from agentic_ocr import OCRModule, OCRRequest, BatchRequest
mod = OCRModule()                       # 读 configs/config.yaml 选后端

res = mod.process("paper.pdf")          # 单文件：产物路径见 res.meta["files"]
print(res.markdown, res.quality)        # quality = 该文档最差一页的质检结论

bat = mod.process_batch(BatchRequest(dir="./papers"))   # 文件夹批量（并行 + 汇总页）
print(bat.done, bat.failed, bat.files["index"])
```

命令行 / CLI · 服务 / server · 界面 / GUI：

```bash
agentic-ocr input.pdf --out ./outputs                    # 单文件
agentic-ocr --dir ./papers --workers 4 --batch-size 4     # 文件夹批量（并行）
agentic-ocr --dir ./papers --no-quality --no-fallback     # 关掉质检与回退（只跑主后端，最快）
agentic-ocr --list-backends
python -m agentic_ocr.server --backend ppocr --port 8000   # HTTP 服务
python -m agentic_ocr.gui    --backend ppocr               # NiceGUI（上传可多选=批量）
```

## 批量与并行 / batch & parallelism

**两级并行**，按瓶颈选：

| 旋钮 | 作用 | 什么时候有用 |
|---|---|---|
| `parallel.workers` | 文件级车道数 | PDF 栅格化 / 质检 / ROI 裁剪 / 导出 / **跨节点转发** |
| `parallel.batch_size` | 页级批（后端一次吃多页） | **单卡真正的吞吐**来源；MinerU 的 `do_parse` 原生吃 list |
| `cluster.nodes` | 多节点数据并行 | 单机跑不完时横向扩 |

> ⚠️ **别指望 `workers>1` 让单卡推理变快**：同一后端实例在 GPU 上是加锁串行的（模型不是线程安全的）。
> 单卡提吞吐靠 `batch_size`，跨机提吞吐靠 `cluster`。这里不做过度承诺。

HTTP 批量接口（大文件夹必须异步，否则必撞超时）：

```bash
POST   /ocr/batch                  # multipart 多文件 或 form 字段 dir=<服务端目录> -> {job_id}
POST   /ocr/batch?wait=true        # 小批量：同步跑完再返回
GET    /ocr/jobs/{id}              # 进度 + 结果
GET    /ocr/jobs/{id}/download     # 全部产物打包 zip
DELETE /ocr/jobs/{id}              # 取消 + 清理
GET    /cluster/health             # 各 worker 节点存活情况
```

## 质量级联 / quality cascade

主后端打底 → **逐页**规则质检 → 只有判 `poor` 的页交给备用后端重跑 → 与主后端结果**比分取优**。

```yaml
backend: ppocr                                            # 主：PP-OCRv6，~1.5s/页
quality:  { enabled: true, threshold: 70 }                # 纯规则，无模型
fallback: { enabled: true, backend: mineru, max_pages_ratio: 0.5 }   # 备用：~29s/页，带版面
```

- **质检是纯规则、零模型**：毫秒级零显存，覆盖空白 / 相对页面面积过稀疏 / 真乱码 /
  **Unicode 部首块字符**（切分错误铁证）/ **数字被认成形近字母**(`l8`,`=O`) /
  **中文行里的拉丁串乱入** / 退化重复 / 后端置信度。判之前先剥掉 LaTeX、HTML 表格、图片链接、URL，
  所以 `\frac`、`<td rowspan=1>`、`![](images/…jpg)` 不会被误伤；化学式（`CuSO4`/`H2O`）也有豁免。
- **不接 LLM 判官**。⚠️ 实测（Intel GPU，2026-08）：**Qwen3-0.6B-int4 与 Qwen2.5-1.5B 对乱码
  没有判别力**（一律给 90–95 分）；要到 **Qwen3-4B-int8** 才真正可用（干净 100/95、乱码 65/80/20）。
  但 4B 的体量与耗时抵消了走轻量 CV 路线的意义 —— 质量真不够时本来就有备用后端兜底，
  故质检层刻意保持无模型。
- 备用后端**懒加载**（首次触发才载权重，避免与主后端抢显存）；`max_pages_ratio` 防止
  "整份都很差"时把慢路径跑满；要更高精度可把 `fallback.backend` 改成 `paddleocr_vl`（更慢）。

## 多节点部署 / multi-node

worker 就是**没改过的本模块 server**；扩容 = 多起一个进程/机器，把地址填进协调者的 `cluster.nodes`。

```yaml
# 协调者节点 / coordinator
cluster:
  role: coordinator
  nodes: ["http://10.239.153.101:8000", "http://10.239.153.102:8000"]
  include_self: true        # 协调者自己也干活
```

```bash
# worker（每台）：就是普通 server
python scripts/serve.py --port 8000
# 用户：只跟协调者一个地址打交道，产物也在协调者本地统一导出
python scripts/client.py --url http://<coordinator>:8000 --dir ./papers
python scripts/client.py --url http://<coordinator>:8000 --cluster    # 看各节点存活
```

- 探活失败的节点**自动剔除**并 log；单文件在某节点失败会**改投其它存活节点**重试一次。
- `nodes` 为空或全部不可达 → 自动退化为纯本地处理，**不报错**。
- 内网 IP 强制绕代理（`NodeClient` 与 `client.py` 都用空 ProxyHandler）——这是本项目踩过最贵的坑。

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
# 单文件（同步）
python scripts/client.py --url http://127.0.0.1:8000    --file /path/page.png
python scripts/client.py --url http://10.239.1.23:8000  --file /path/doc.pdf --out result.json

# 文件夹批量：把本地目录里的文件全部上传，异步 job + 轮询进度 + 下载产物 zip
python scripts/client.py --url http://127.0.0.1:8000 --dir ./samples/img --download out.zip

# 文件夹在**服务端**本机（不上传，服务端自己读；大批量推荐）
python scripts/client.py --url http://127.0.0.1:8000 --server-dir /data/papers

# 集群各节点存活情况
python scripts/client.py --url http://127.0.0.1:8000 --cluster
```
```bat
:: Windows (cmd)
python scripts\client.py --url http://127.0.0.1:8000   --file C:/path/page.png
python scripts\client.py --url http://10.239.1.23:8000 --dir C:/path/imgs --download out.zip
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

## 状态 / status（M0–M5 完成并在真实扫描页验证）

**后端实测（真实扫描页，Intel XPU）**

| 后端 | 验证 | 每页耗时 | 产出 |
|---|---|---|---|
| **`ppocr` PP-OCRv6 + OpenVINO(GPU)**（默认主后端） | ✅ 真实页 | **~1.5s/页**（首页 ~9.8s 含形状预热；加载 1.8s） | 行级 text blocks(bbox+置信度) + md，**无表格结构/无 ROI** |
| `mineru` **pipeline**（默认备用后端） | ✅ 真实页 | **~29s/页**（6 页批量 176.6s，含模型加载） | blocks(全类型)+ROI(表格/公式/图/插图)+原生 md |
| `mineru` vlm-engine | ✅ 真实页 | ~194s | 同上，更准更慢 |
| `paddleocr_vl`（可选备用，VLM） | ✅ 真实页 | ~121s | Spotting 行框 blocks + md（rois 空） |
| `glmocr` | ✅ 真实页(test_py312) | ~85s | md（无坐标） |
| `api` | ✅ mock | 取决于服务 | md（无几何） |
| `dummy` | ✅ 离线 | <0.1s | 流水线自测 |

**质量级联实测**（`samples/scan_document_01` 前 6 页，MinerU pipeline 产物 + 规则质检）

| 页 | 分数 | 说明 |
|---|---|---|
| 001/002/004/005 | good(100) | 正常抽取，1400–1900 字中文 |
| 003 | good(100) | 含 LaTeX 公式与 HTML 表格（曾被误判 78，已修：判前剥标记） |
| **006** | **poor(46)** | **真阳性** —— 该页是扫描背面的透印鬼影，人眼都读不出；MinerU 只抽到 `##`。备用后端跑了但同样读不出，级联正确保留主后端结果并标记该页需人工核对 |

- 库调用 / CLI / FastAPI 服务 / NiceGUI 四条路径均跑通；离线套件 **102 passed / 7 skipped**（重 E2E 守卫，opt-in）。
- 后续：手写/印刷区分 · OpenVINO-NPU 实测 · MCP 封装 · 部署打包（Docker / exe / wheel）。

## 测试 / test

```bash
# 离线套件（零网络/零模型，~5s）/ offline suite
C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/ -q

# 真实数据 E2E（需模型；数据取自 ../K-12-edu-multiagent-app/samples）
RUN_BATCH_E2E=1  <py> -m pytest tests/test_e2e_real.py -m live -v -s          # 主链路 ppocr
RUN_PPOCR_E2E=1  <py> -m pytest tests/test_e2e_real.py -m live -k ppocr -s
MINERU_DEVICE_MODE=xpu RUN_CASCADE_E2E=1 <py> -m pytest tests/test_e2e_real.py -m live -k cascade -s

# 单后端重 E2E / per-backend heavy E2E
RUN_MINERU_E2E=1 MINERU_DEVICE_MODE=xpu <py> -m pytest tests/test_mineru_backend.py -q -s
RUN_PADDLE_E2E=1 <py> -m pytest tests/test_m3_backends.py::test_paddleocr_vl_e2e -q -s
```

测试文件与职责：

| 文件 | 覆盖 |
|---|---|
| `test_core.py` / `test_server.py` | 契约、dummy 流水线、单文件端点 |
| `test_quality.py` | 规则打分各信号 + 误伤防护（LaTeX/HTML/化学式/英语卷）+ 门面降级 |
| `test_cascade.py` | 主后端→质检→备用后端回退的编排语义（接管/上限/出错不中断/取优） |
| `test_batch.py` | 输入展开、并行批量、坏文件隔离、**PDF 并发崩溃回归**、多节点分派/剔除/重投/退化 |
| `test_jobs_api.py` | `/ocr/batch` 同步与异步、job 轮询、zip 下载、删除、集群健康 |
| `test_export_html.py` | md/html/json 三件产物 + 批量汇总页 |
| `test_compat_k12.py` | **下游契约护栏**：`/ocr/upload` 响应形状不许变（K12 依赖） |
| `test_e2e_real.py` | 真实/合成数据端到端（默认 skip） |
