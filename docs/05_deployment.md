# 05 · 部署 / Deployment

本模块可以三种方式跑：库调用、本机 HTTP 服务、**远端节点 HTTP 服务**。
本文重点是第三种 —— 把模块装到一台干净的 Linux 节点上并起服务，供 K12 之类的调用方使用。

---

## 0. 先决定：装哪个后端

**只装你要用的那一个。** 各后端的 transformers 版本互斥（MinerU/PaddleOCR-VL 用 tf4.x，
GLM-OCR 用 tf5.x），一个环境装两套必炸。

| 后端 | extras | 额外依赖 | 何时选 |
|---|---|---|---|
| **ppocr**（默认主后端）| `ppocr` | openvino / opencv / pyclipper / shapely，**零 torch** | 绝大多数场景。~1.5s/页，Intel GPU/NPU 都能跑 |
| mineru（默认备用）| `mineru` | torch + torchvision + MinerU fork | 需要版面分析/表格结构/ROI 截图 |
| paddleocr_vl | `paddleocr-vl` | torch + transformers 4.55–4.57 | 需要原生行框几何 |
| glmocr | `glmocr` | torch + transformers ≥5（与上面两个互斥）| 纯文本高精度 |

**远端节点推荐只装 `ppocr`**：不拉 torch，安装体积从数 GB 降到几十 MB，权重只有 133M。
此时必须 `AGENTIC_OCR_FALLBACK=0` 关掉回退 —— 否则质检判 poor 的页会去加载不存在的
MinerU，每页白试一次。

---

## 1. 一键远端部署（推荐）

```bash
cp deploy/remote.env.example deploy/remote.env    # 改成你的节点
$EDITOR deploy/remote.env
python scripts/deploy_remote.py --dry-run         # 先看要执行哪些命令
python scripts/deploy_remote.py                   # 代码 + 依赖 + 权重 + 起服务 + /health 验收
```

`deploy/remote.env`（git-ignored）里的每一项都可以用同名 CLI 参数或进程环境变量覆盖，
优先级 **CLI > 环境变量 > 文件 > 默认值**。脚本里**没有任何硬编码路径**：
权重源目录默认从 `configs/config.yaml` 的 `ppocr.model_dir` 推导。

### 步骤拆解

`--steps` 可只跑其中几步（逗号分隔）：

| step | 做什么 |
|---|---|
| `check` | ssh 可达性 + 远端解释器 + openvino 版本 |
| `code` | 本地打包源码（排除 `.git/ models/ outputs/ data/ __pycache__/ deploy/remote.env`）→ scp → 远端解包 |
| `deps` | `pip install -e ".[serve,ppocr,dev]"`（走节点自带代理）|
| `weights` | 传 `models/ppocrv6`（133M）。**按「文件数+总字节」比对，一致就跳过** |
| `launch` | 生成 `run_service.sh`（nohup + pidfile + 日志）并启动 |
| `verify` | 远端 `curl /health`，不 ok 则给出看日志的命令 |

### 服务启停

部署会在远端仓库根生成 `run_service.sh`：

```bash
ssh xkd@<node> 'bash ~/Agentic_OCR_Module/run_service.sh start|stop|status'
ssh xkd@<node> 'tail -50 ~/Agentic_OCR_Module/service.log'
python scripts/deploy_remote.py --stop            # 等价于远端 run_service.sh stop
```

---

## 2. SSH 免密（一次性）

部署脚本走标准 `ssh`/`scp`，需要先配好免密。

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""      # 已有则跳过
ssh-copy-id xkd@<node>                                 # 会问一次密码
ssh -o BatchMode=yes xkd@<node> 'hostname'             # 验证：应直接打出主机名
```

Windows 的 Git Bash 没有 `ssh-copy-id` 时，用一次性 Python bootstrap（只用这一次密码）：

```bash
python - <<'EOF'
import paramiko, pathlib
pub = pathlib.Path.home().joinpath(".ssh/id_ed25519.pub").read_text().strip()
c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("<node>", username="xkd", password="<pwd>", timeout=15)
c.exec_command(f"mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
               f"grep -qxF '{pub}' ~/.ssh/authorized_keys 2>/dev/null || echo '{pub}' >> ~/.ssh/authorized_keys && "
               f"chmod 600 ~/.ssh/authorized_keys")[1].read()
EOF
```

---

## 3. 手工部署（不用脚本时）

```bash
# 本地
tar -czf /tmp/ocr.tgz --exclude=.git --exclude=models --exclude=outputs \
    --exclude=__pycache__ --exclude='*.egg-info' -C <repo> .
scp /tmp/ocr.tgz xkd@<node>:/tmp/
scp -r <repo>/models/ppocrv6 xkd@<node>:~/Agentic_OCR_Module/models/

# 远端
mkdir -p ~/Agentic_OCR_Module && tar -xzf /tmp/ocr.tgz -C ~/Agentic_OCR_Module
cd ~/Agentic_OCR_Module
~/miniforge3/envs/ov_env_py312/bin/python -m pip install -e ".[serve,ppocr,dev]"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY="localhost,127.0.0.1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/12"
AGENTIC_OCR_FALLBACK=0 AGENTIC_OCR_BACKEND=ppocr \
  nohup ~/miniforge3/envs/ov_env_py312/bin/python scripts/serve.py --port 8000 --preload \
  >> service.log 2>&1 &
curl -s --noproxy '*' http://127.0.0.1:8000/health
```

---

## 4. 配置注入：远端不改 config

远端一律用**环境变量**覆盖，仓库里的 `configs/config.yaml` 一个字都不用动 ——
否则每台机器都要维护一份自己的 config，必然漂移。

| 环境变量 | 覆盖什么 |
|---|---|
| `AGENTIC_OCR_BACKEND` | 主后端（`ppocr`/`mineru`/…）|
| `AGENTIC_OCR_DEVICE` | 推理设备（`GPU`/`CPU`/`NPU`/`auto`）|
| `AGENTIC_OCR_FALLBACK` | `0` = 关掉备用后端回退 |
| `AGENTIC_OCR_OUTPUT_DIR` | 产物目录 |
| `AGENTIC_OCR_ROLE` / `AGENTIC_OCR_NODES` | 多节点协调者 |

ppocr 权重路径**不需要**环境变量：`ppocr.model_dir: null` 时后端按候选顺序找
`<repo>/models/ppocrv6`，而部署脚本正好把权重放在那儿。

---

## 5. 代理与防火墙（踩过最贵的坑）

- **内网服务绝不走代理**。`scripts/serve.py` 启动时会自己清 `*_PROXY` 并设 `NO_PROXY`；
  生成的 `run_service.sh` 在更外层再清一遍，防止子进程继承。
- **但 `pip install` 需要代理** —— 节点自带的 `http_proxy` 环境变量正好满足，部署脚本不去动它。
- 调用方（如 K12）也必须绕代理：K12 的 OCR 客户端用**空 ProxyHandler**，
  `curl` 用 `--noproxy '*'`。公司代理不认 `NO_PROXY` 里的 CIDR（`10.0.0.0/8`），
  只认显式主机名 —— 这是历史上最贵的一个坑。
- 端口放行：`sudo ufw allow 8000/tcp`（Ubuntu）。默认 bind `0.0.0.0`，跨节点可达。

---

## 6. 验收清单

```bash
curl -s --noproxy '*' http://<node>:8000/health
```

逐项核对：

| 字段 | 期望 | 不对时 |
|---|---|---|
| `status` | `ok` | 看 `service.log` |
| `backend` | `ppocr` | `AGENTIC_OCR_BACKEND` 没生效 |
| `resolved_device` | `GPU` | 节点没有 Intel OpenCL 平台 → 退了 CPU，慢一个量级 |
| `loaded` | `true` | 用了 `--preload` 才为 true；否则首次请求时才载 |
| `fallback.enabled` | `false`（只装 ppocr 时）| 忘了 `AGENTIC_OCR_FALLBACK=0` |

再打一张真实图确认端到端：

```bash
python scripts/client.py --url http://<node>:8000 --file <某张图>
```

远端也可以直接跑离线套件自检（应与开发机结果一致）：

```bash
ssh xkd@<node> 'cd ~/Agentic_OCR_Module && ~/miniforge3/envs/ov_env_py312/bin/python -m pytest tests/ -q'
```

---

## 7. 实战记录：2026-09-07 部署到 Node1

三模块联调（K12 + Agentic_OCR + Agentic_RAG）时的真实部署。

**目标节点** `10.239.137.77`（Ubuntu 6.17，8 核，Intel Core Ultra 5 325，
OpenVINO 可见 `['CPU','GPU','NPU']`，`~/miniforge3/envs/ov_env_py312` 已存在且含 openvino 2026.3）。

**做了什么**
1. 节点上原有一份旧 checkout（`709915e`，工作区脏）→ 整体改名为
   `~/Agentic_OCR_Module.old_709915e` 留存，再干净部署（tar 解包**不会**删除远端已有的
   陈旧文件，直接覆盖会留下已被删除的模块）。
2. `deploy_remote.py` 全流程：69 个源码文件（0.1MB 压缩后）+ `pip install -e ".[serve,ppocr,dev]"`
   （只补装了 pyclipper/shapely）+ 权重 10 个文件 139.3MB（压缩后 100.1MB）。
3. `/health` = `backend=ppocr, resolved_device=GPU, loaded=true, fallback.enabled=false`。
4. 远端离线套件 **115 passed / 7 skipped**，与开发机逐条一致。
5. 从开发机 `curl http://10.239.137.77:8000/health` 直通，无需改防火墙。

**部署过程中修掉的三个真问题**（都已写进代码注释与单测）
1. Windows 上 Python 直接 spawn `tar` 拿到的是 `System32\tar.exe`，不认 MSYS 的
   `/c/Users/...` 路径 → 改用 Python `tarfile` 在进程内打包。
2. `scp C:/tmp/x.tgz host:...` 会被 scp 把 `C` 当主机名解析（报
   "could not resolve hostname c"）→ 改成 `cwd=/tmp` + 纯文件名。
3. 幂等性失效：`local_dir_stat` 与 `make_archive` 用了两套排除规则（前者只排顶层 `.cache`，
   后者连嵌套一起排），本地数 22 个文件、远端 10 个，指纹永远不等 →
   **每次部署都白传 100MB**。改为共用同一个 `is_excluded`，
   回归护栏 `tests/test_deploy_remote.py::test_stat_and_archive_agree_on_file_count`。

---

## 8. 端口约定

| 端口 | 归属 |
|---|---|
| 8000 | **Agentic_OCR_Module 服务** |
| 8010 | Agentic_OCR_Module GUI |
| 8100 | Agentic_RAG_Module 服务（兄弟模块，同机可共存）|

⚠️ 部署前先 `ss -lntp | grep 8000` 确认没被占用 —— 联调时 Node2 的 8000 就已经被
OVMS 的 LLM 服务占着，OCR 只能放 Node1。
