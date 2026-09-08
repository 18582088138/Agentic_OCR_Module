# 08 · Git 提交指令 / git command summary

约定：**指令由本文件给出，提交由人工执行**。每条 commit 都是一个可独立回滚的改动。
提交前门禁：`C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/ -q` 全绿。

---

## 批次 A · 2026-09-07 联调前基线清理

三模块系统联调（K12 + Agentic_OCR + Agentic_RAG）开工前，把工作区里积累的 19 个已改文件 +
2 个未跟踪文件整理成 8 个独立提交。**远端节点将以这批提交后的干净基线部署**，
避免部署一份说不清来源的代码。

前置：`git status` 应显示 19 modified + 2 untracked
（`agentic_ocr/backends/_hf_vlm.py`、`tests/test_hf_vlm_base.py`）。

```bash
cd Multi-agent-app/Agentic_OCR_Module
PY=/c/Users/test/miniforge3/envs/ov_env_py312/python.exe
$PY -m pytest tests/ -q          # 门禁：全绿即可
```

> 计数说明：批次 A 梳理时套件是 **115 passed / 7 skipped**；批次 B 又加了 30 条
> 部署脚本单测，所以现在跑出来是 **145 passed / 7 skipped**。两个批次的改动互不依赖，
> A 先提交只是为了让远端部署有个干净基线。

### A1 · 修正两处失效的权重路径默认值（真 bug）

`download_models.py ppocr` 的 `--dir` 默认落 `<repo>/models/`，但 `ppocr_backend` 只认
`../ocr_verify/models/ppocrv6` —— 照 README 装完权重，后端却报"找不到"。改成按候选顺序查找
（仓库内优先、旧位置兼容）。同时 `paddleocr_vl.model_path` 仍指向已被删除的 `ocr_verify/models/`，
改为 `null` 走 HF 缓存。

```bash
git add agentic_ocr/backends/ppocr_backend.py configs/config.yaml README.md
git commit -m "fix(backends): 修正 ppocr/paddleocr_vl 失效的权重路径默认值

ppocr 权重根目录改为按候选顺序查找：先 <repo>/models/ppocrv6（download_models.py
的默认落点），再兼容旧位置 ../ocr_verify/models/ppocrv6；此前只认后者，
按 README 下载完权重反而加载失败。
paddleocr_vl.model_path 指向已删除的 ocr_verify/models/ -> 改 null 走 HF 缓存。"
```

### A2 · 新增 AGENTIC_OCR_FALLBACK 开关

只跑主后端的能力：评测主后端本身，或备用后端在该机器上装不起来时（缺 torchvision 的 MinerU，
以及本次联调的 Node1——**只部署 PP-OCRv6，不装 MinerU**）避免每个 poor 页都白试一次。

```bash
git add agentic_ocr/core/config.py tests/test_core.py
git commit -m "feat(config): 新增 AGENTIC_OCR_FALLBACK 环境变量，可只跑主后端

AGENTIC_OCR_FALLBACK=0 关掉备用后端回退。用于只评测主后端，或备用后端
在目标机器上装不起来（缺 torchvision 的 MinerU）时不做无谓尝试。
附单测 test_env_disables_fallback 钉住 0/1 两个方向。"
```

### A3 · 抽出 HF VLM 后端共同骨架

`glmocr` 与 `paddleocr_vl` 的加载与生成路径原先逐行同构（各约 35 行）：
`pick_device -> 解析权重目录 -> 选 dtype -> AutoProcessor+AutoModel -> apply_chat_template
-> 剔除 token_type_ids -> no_grad generate -> 按输入长度切 -> decode`。

```bash
git add agentic_ocr/backends/_hf_vlm.py agentic_ocr/backends/glmocr_backend.py  agentic_ocr/backends/paddleocr_vl_backend.py tests/test_hf_vlm_base.py
git commit -m "refactor(backends): 抽出 HFVlmBackend 共同骨架，两个 VLM 后端只留差异

glmocr 与 paddleocr_vl 的加载/生成路径原先逐行同构（各约 35 行），收敛到
backends/_hf_vlm.py；子类只声明 Auto 类与默认权重，模型特有补丁走
_pre_load/_post_load 钩子。净减 82 行。附骨架单测。"
```

### A4 · 删掉无人消费的 supports_batch 标志

```bash
git add agentic_ocr/backends/base.py agentic_ocr/backends/mineru_backend.py
git commit -m "refactor(backends): 删掉无人消费的 supports_batch 标志

infer_batch 的默认实现就是逐页循环，对不支持真批的后端零行为差异，
上层可以无条件调用；覆写与否由后端自己决定，不需要额外标志位声明。
全仓库无任何读取点。"
```

### A5 · 批量摘要收敛到 FileResult.summary()

同一套 `result.quality` / `meta["fallback_pages"]` / `len(pages)` 的取值原先散落在
summary.json、index.html 表格、终端表、GUI 表四处，改一处就得记得改另外三处。

```bash
git add agentic_ocr/core/types.py agentic_ocr/io/exporter.py agentic_ocr/cli.py agentic_ocr/gui/app.py
git commit -m "refactor(types): 批量条目摘要收敛到 FileResult.summary()

summary.json / index.html 表格 / 终端表 / GUI 表原先各写一份同样的字段提取。
统一到 FileResult.summary()，键名与类型保持 summary.json 的既有契约不变
（scripts/client.py 因需保持单文件可移植不共用代码，但共用键名）。
_quality_badge 同时接受 QualityReport 与其 dump 出的 dict。"
```

### A6 · 服务端未预期异常收敛

```bash
git add agentic_ocr/server/app.py
git commit -m "refactor(server): 未预期异常统一收敛为 _as_http_500 上下文管理器

三个端点各自重复 try/traceback.print_exc/raise HTTPException(500)。收成一处后
新增端点不会漏掉打堆栈这步——远端 500 光看客户端那行消息定不了位（见 0e1ca6c）。
HTTPException 原样放行，端点主动抛的 4xx 不再被吞成 500；/ocr 的
FileNotFoundError -> 404 语义保留。"
```

### A7 · JobStore 取消语义合并进 delete

```bash
git add agentic_ocr/pipeline/jobs.py
git commit -m "refactor(jobs): 删掉未使用的 JobStore.cancel，delete 时置取消位

cancel() 无任何调用点（没有对应 HTTP 端点）。delete 原先只删记录与产物目录，
在跑的车道仍会继续写已被删的目录；改为删除时一并 set 取消位。"
```

### A8 · 杂项清理

```bash
git add agentic_ocr/utils/hardware.py agentic_ocr/pipeline/cluster.py scripts/client.py .gitignore
git commit -m "chore: 清理未用的 torch 设备工具，标注刻意重复，忽略 result.json

- utils/hardware.py: 删掉无调用点的 torch_dtype_for/empty_cache，并写明
  OpenVINO 设备名不走这里（ppocr 后端自己映射，两套设备名不通用）。
- cluster.py / scripts/client.py: 二者的 multipart 拼装与空 ProxyHandler 是
  **刻意重复**——client.py 要保持拷一个文件就能在未装 agentic_ocr 的节点上跑。
  两处互相标注，防止后来者合并掉。
- .gitignore: 忽略根目录 result.json。"
```

### 收尾校验

```bash
git status                       # 应干净
git log --oneline -8
$PY -m pytest tests/ -q          # 全绿（含批次 B 的用例则为 145 passed / 7 skipped）
```

---

## 批次 B · 远端节点部署工具（2026-09-07 三模块联调）

把本模块装到远端 Linux 节点的一键脚本 + 离线单测 + docs/。
**依赖批次 A 已提交**（远端部署的就是那个干净基线）。
门禁：`$PY -m pytest tests/ -q` 全绿（145 passed / 7 skipped，含新增 30 条）。

### B1 · 远端部署脚本 + 参数样例

```bash
git add scripts/deploy_remote.py deploy/remote.env.example .gitignore
git commit -m "feat(deploy): 新增远端 Linux 节点一键部署脚本

scripts/deploy_remote.py: check/code/deps/weights/launch/verify 六步，
走标准 ssh/scp（需先配免密），--dry-run 打印将执行的每条命令。
零硬编码：主机/端口/远端目录/extras 来自 deploy/remote.env（git-ignored，
附 .example），权重源目录从 configs/config.yaml 的 ppocr.model_dir 推导。
权重按「文件数+总字节」指纹幂等，一致则跳过传输。
生成 run_service.sh（nohup+pidfile+日志，start/stop/status），
远端配置一律用 AGENTIC_OCR_* 环境变量注入，仓库 config 不动。
远端只装 .[serve,ppocr,dev]（零 torch）并强制 AGENTIC_OCR_FALLBACK=0 —— 
不装 MinerU，回退开着只会让每个 poor 页白试一次加载。"
```

### B2 · 离线单测

```bash
git add tests/test_deploy_remote.py
git commit -m "test(deploy): 部署脚本离线单测（30 条，不连网）

只测命令构造与纯函数（--dry-run 下 Runner 只记录不执行）。四条回归护栏：
① local_dir_stat 与 make_archive 必须同口径 —— 两套排除规则时本地数 22 个
   文件、远端解包后 10 个，指纹永远不等，每次部署白传 100MB 权重；
② scp 必须用 cwd + 纯文件名 —— 绝对路径的盘符冒号会被 scp 当成 host: 分隔符
   （报 could not resolve hostname c，与真因毫无关系）；
③ 生成脚本里的 ~ 必须已展开成 \$HOME（双引号内 ~ 不展开）；
④ dry-run 在本地权重不存在时也要能跑 —— 否则这条测试只是在依赖
   开发机上恰好有 models/ppocrv6。"
```

### B3 · 部署文档 + docs 索引

```bash
git add docs/05_deployment.md docs/README.md
git commit -m "docs: 新增 05_deployment（本仓库此前无 docs/ 目录）

后端选型表（远端只装 ppocr，零 torch）→ 一键部署与步骤拆解 → SSH 免密 →
手工步骤 → 环境变量注入 → 代理与防火墙 → 验收清单 → 端口约定。
附 2026-09-07 部署到 Node1 的实测记录与过程中修掉的三个真问题
（Windows 原生 tar 不认 MSYS 路径 / scp 盘符冒号 / 幂等指纹口径不一致）。"
```

### 收尾

```bash
git status && git log --oneline -12
$PY -m pytest tests/ -q
```
