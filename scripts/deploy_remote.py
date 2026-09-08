"""把本模块部署到一台远端 Linux 节点并起服务 / deploy this module to a remote Linux node.

设计取向 / design notes
-----------------------
- **零硬编码**：主机/用户/远端目录/端口/权重路径/pip extras 全部来自
  `deploy/remote.env`（git-ignored，见 `deploy/remote.env.example`），也可用同名 CLI 参数覆盖。
  权重源目录缺省时**从本模块自己的 config 推导**（`configs/config.yaml` 的 `ppocr.model_dir`，
  为空则 `<repo>/models/ppocrv6`）—— 不在脚本里另写一份路径常量。
- **走标准 ssh/scp**：要求先做好免密（`ssh-copy-id`，或见 docs/05_deployment.md 的一次性 bootstrap）。
  不用 paramiko —— 这样每一步都是你能原样粘贴复现的命令。
- **幂等**：代码每次覆盖（便宜）；权重按「文件数 + 总字节」比对，一致就跳过（133M 不必反复传）。
- `--dry-run` 打印将执行的每条命令且不动远端 —— 单测断言的就是这些命令串
  （`tests/test_deploy_remote.py`，全离线、不连网）。

用法 / usage
------------
    cp deploy/remote.env.example deploy/remote.env   # 改成你的节点
    python scripts/deploy_remote.py --dry-run        # 先看要干什么
    python scripts/deploy_remote.py                  # 全量部署 + 起服务 + 验收
    python scripts/deploy_remote.py --steps deps,launch,verify   # 只跑某几步
    python scripts/deploy_remote.py --stop           # 停远端服务
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

# 本地临时目录：写死 /tmp。Git Bash 会把它映射到 MSYS 的临时区，Linux 上就是真 /tmp。
# 不用 TMPDIR —— Windows 上它常指向带空格与反斜杠的 AppData 路径，塞进 shell 命令必炸。
_TMP = "/tmp"


def posix(p: Path | str) -> str:
    """本地路径 -> 能直接塞进 shell/tar/scp 的 POSIX 形式。

    Windows 的 `C:\\Users\\x` 有两处会炸：反斜杠在 bash 里是转义符（你复制粘贴这条命令时
    `\\t` 就没了），驱动器盘符 MSYS 工具也未必认。统一转成 `/c/Users/x`。
    非 Windows 路径原样返回，所以这个脚本在 Linux 上跑同样正确。
    / Normalize local paths so the printed commands are copy-paste-safe in bash.
    """
    s = str(p).replace("\\", "/")
    if len(s) > 1 and s[1] == ":":                      # C:/Users/... -> /c/Users/...
        s = "/" + s[0].lower() + s[2:]
    return s


def expand_home(p: str) -> str:
    """`~/x` -> `$HOME/x`。远端脚本里 `PY="~/..."` 的 `~` 在**双引号内不展开**，
    会得到一个名叫 `~` 的目录 —— 这类错误只在真跑起来才暴露。/ `~` does not expand in quotes.
    """
    return f'$HOME/{p[2:]}' if p.startswith("~/") else p

# 打包代码时排除的路径 —— 权重/产物/缓存单独处理或根本不该上传。
# Excluded when tarring the source tree; weights and artifacts are handled separately.
CODE_EXCLUDES = (
    ".git", "__pycache__", "*.pyc", ".pytest_cache", "*.egg-info",
    "models", "outputs", "data", "build", "dist", "deploy/remote.env",
    "benchmarks/results", ".venv",
)

STEPS = ("check", "code", "deps", "weights", "launch", "verify")


# --------------------------------------------------------------------------- 配置
@dataclass
class Settings:
    """一次部署的全部输入 / everything one deployment needs."""
    host: str = ""
    user: str = "xkd"
    remote_root: str = "~/Agentic_OCR_Module"
    port: int = 8000
    remote_py: str = "~/miniforge3/envs/ov_env_py312/bin/python"
    extras: str = "serve,ppocr,dev"
    weights_src: str = ""                 # 空 = 从本模块 config 推导
    service_env: dict[str, str] = field(default_factory=dict)
    ssh_key: str = ""
    ssh_opts: str = "-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"

    # ---- 派生 / derived ----
    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def weights_dst(self) -> str:
        """权重落在远端仓库内的 models/ 下 —— 与 `ppocr.model_dir: null` 的默认查找位置一致。

        这样远端不需要任何 config 改动就能找到权重。/ matches the backend's default lookup.
        """
        return f"{self.remote_root}/models/{Path(self.resolved_weights_src).name}"

    @property
    def resolved_weights_src(self) -> str:
        return self.weights_src or _weights_from_config()


def _weights_from_config() -> str:
    """权重源目录：优先 config 的 `ppocr.model_dir`，否则 `<repo>/models/ppocrv6`。

    从模块自己的 config 推导，而不是在部署脚本里再写一份常量 —— 两处不一致是必然的。
    / derive from the module's own config instead of duplicating the path here.
    """
    cfg = _REPO / "configs" / "config.yaml"
    if cfg.exists():
        try:
            import yaml

            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            d = ((data.get("ppocr") or {}).get("model_dir") or "").strip()
            if d:
                return str(Path(d))
        except Exception:  # noqa: BLE001 —— config 读不动就退默认，部署不该被它卡住
            pass
    return str(_REPO / "models" / "ppocrv6")


def _read_env_file(path: Path) -> dict[str, str]:
    """极简 KEY=VALUE 解析（`#` 起注释，支持引号）/ minimal KEY=VALUE parser."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_settings(argv: list[str] | None = None) -> tuple[Settings, argparse.Namespace]:
    """优先级：CLI > 进程环境 > deploy/remote.env > 默认值。

    Precedence: CLI flags > process env > deploy/remote.env > defaults.
    """
    ap = argparse.ArgumentParser(prog="deploy_remote.py")
    ap.add_argument("--env-file", default=str(_REPO / "deploy" / "remote.env"))
    ap.add_argument("--host")
    ap.add_argument("--user")
    ap.add_argument("--remote-root")
    ap.add_argument("--port", type=int)
    ap.add_argument("--remote-py")
    ap.add_argument("--extras")
    ap.add_argument("--weights-src")
    ap.add_argument("--ssh-key")
    ap.add_argument("--steps", default=",".join(STEPS),
                    help=f"逗号分隔，可选 {','.join(STEPS)}")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop", action="store_true", help="只停远端服务 / stop the remote service")
    args = ap.parse_args(argv)

    fileenv = _read_env_file(Path(args.env_file))

    def pick(key: str, cli, default):
        if cli not in (None, ""):
            return cli
        return os.environ.get(key) or fileenv.get(key) or default

    s = Settings()
    s.host = str(pick("OCR_HOST", args.host, s.host))
    s.user = str(pick("OCR_USER", args.user, s.user))
    s.remote_root = str(pick("OCR_REMOTE_ROOT", args.remote_root, s.remote_root))
    s.port = int(pick("OCR_PORT", args.port, s.port))
    s.remote_py = str(pick("OCR_REMOTE_PY", args.remote_py, s.remote_py))
    s.extras = str(pick("OCR_EXTRAS", args.extras, s.extras))
    s.weights_src = str(pick("OCR_WEIGHTS_SRC", args.weights_src, s.weights_src))
    s.ssh_key = str(pick("OCR_SSH_KEY", args.ssh_key, s.ssh_key))
    # 服务进程的环境变量：默认只跑主后端（远端不装 MinerU，开着回退等于每个 poor 页白试一次）。
    # Service env: primary backend only — the remote node has no MinerU installed.
    s.service_env = {"AGENTIC_OCR_FALLBACK": "0", "AGENTIC_OCR_BACKEND": "ppocr"}
    for k, v in {**fileenv, **os.environ}.items():
        if k.startswith("AGENTIC_OCR_"):
            s.service_env[k] = v
    return s, args


# --------------------------------------------------------------------------- 命令构造
def _ssh(s: Settings) -> list[str]:
    base = ["ssh", *shlex.split(s.ssh_opts)]
    if s.ssh_key:
        base += ["-i", s.ssh_key]
    return base + [s.target]


def _scp(s: Settings) -> list[str]:
    base = ["scp", *shlex.split(s.ssh_opts)]
    if s.ssh_key:
        base += ["-i", s.ssh_key]
    return base


def is_excluded(rel: str, excludes=CODE_EXCLUDES) -> bool:
    """归档时是否排除这个**相对路径**（POSIX 形式）。

    规则：`*.pyc` 这种按后缀匹配；其余按「整段路径相等或是其前缀目录」匹配 ——
    所以 `models` 会排掉 `models/ppocrv6/x.onnx`，但不会误伤 `my_models.py`。
    / suffix globs by extension; everything else matches a whole path segment prefix.
    """
    for e in excludes:
        if e.startswith("*."):
            if rel.endswith(e[1:]):
                return True
        elif rel == e or rel.startswith(e + "/") or f"/{e}/" in f"/{rel}/":
            return True
    return False


def make_archive(src: Path, out: Path, excludes=CODE_EXCLUDES) -> tuple[int, int]:
    """用 Python 的 tarfile 打包，返回 (文件数, 原始字节数)。

    为什么不调 `tar` 命令：本脚本在 Windows 上由原生 Python 直接 spawn 子进程，
    解析到的是 `C:\\Windows\\System32\\tar.exe`（bsdtar），它**不认** MSYS 的
    `/c/Users/...` 路径；而换成原生 `C:\\...` 路径又会让打印出来的命令在 bash 里
    因反斜杠转义而失效。tarfile 两边都不碰，且归档内一律是 POSIX 相对路径。
    / Pack in-process: the native tar.exe on Windows rejects MSYS paths.
    """
    import tarfile

    n = total = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        for f in sorted(src.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(src).as_posix()
            if is_excluded(rel, excludes):
                continue
            tf.add(f, arcname=rel)
            n += 1
            total += f.stat().st_size
    return n, total


def remote_dir_stat(path: str) -> str:
    """远端目录指纹：文件数 + 总字节。用于判断权重要不要重传。

    不用 md5：133M/435M 逐文件哈希在两端都要读一遍盘，而"文件数+总字节"
    足以区分"没传过 / 传了一半 / 已传完"这三种真实情况。
    / file count + total bytes is enough to distinguish the cases that actually occur.
    """
    return (f"if [ -d {path} ]; then find {path} -type f -printf '%s\\n' "
            f"| awk '{{n++; s+=$1}} END {{printf \"%d %d\", n, s}}'; else echo '0 0'; fi")


def local_dir_stat(path: Path, excludes: tuple[str, ...] = ()) -> tuple[int, int]:
    """本地目录指纹（与 remote_dir_stat 同口径）/ same fingerprint, local side.

    ⚠️ 必须与 `make_archive` 用**同一个** `is_excluded` —— 两套排除规则时，
    本地数出 22 个文件、远端解包后只有 10 个，指纹永远不等，于是每次部署都白传
    一遍 100MB 权重（幂等失效）。实测踩过。/ same predicate, or idempotence silently dies.
    """
    n = total = 0
    for f in path.rglob("*"):
        if not f.is_file():
            continue
        if is_excluded(f.relative_to(path).as_posix(), excludes):
            continue
        n += 1
        total += f.stat().st_size
    return n, total


def should_send_weights(local: tuple[int, int], remote: tuple[int, int]) -> bool:
    """指纹一致就跳过传输 / skip the transfer when fingerprints match."""
    return local != remote


def launch_script(s: Settings) -> str:
    """远端 run_service.sh 的内容：nohup + pidfile + 日志，可反复调用。

    为什么不用 systemd：节点上没有 root 常驻需求，一个脚本你能直接读、直接手工跑。
    / a plain script stays inspectable and runnable by hand.
    """
    envs = "\n".join(f'export {k}="{v}"' for k, v in sorted(s.service_env.items()))
    return f"""#!/usr/bin/env bash
# 由 scripts/deploy_remote.py 生成 / generated — 改这里会在下次部署被覆盖。
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="{expand_home(s.remote_py)}"
PORT={s.port}
LOG="$ROOT/service.log"
PIDF="$ROOT/service.pid"

# 本地/内网服务绝不走代理（serve.py 自己也会清一遍，这里提前清掉子进程继承的那份）。
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/12"
export no_proxy="$NO_PROXY"
{envs}

stop() {{
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    kill "$(cat "$PIDF")" && echo "stopped $(cat "$PIDF")"
  else
    pkill -f "scripts/serve.py --port $PORT" 2>/dev/null && echo "stopped (by pattern)" || echo "not running"
  fi
  rm -f "$PIDF"
}}

case "${{1:-start}}" in
  stop)   stop ;;
  status) if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
            echo "running pid=$(cat "$PIDF")"; else echo "not running"; fi ;;
  start)  stop >/dev/null 2>&1
          cd "$ROOT"
          nohup "$PY" scripts/serve.py --port "$PORT" --preload >> "$LOG" 2>&1 &
          echo $! > "$PIDF"
          echo "started pid=$(cat "$PIDF") log=$LOG" ;;
  *)      echo "usage: $0 {{start|stop|status}}"; exit 2 ;;
esac
"""


# --------------------------------------------------------------------------- 执行
class Runner:
    """执行或干跑一条命令 / execute or dry-run a command."""

    def __init__(self, dry: bool) -> None:
        self.dry = dry
        self.log: list[str] = []

    def run(self, cmd: list[str], *, check: bool = True, capture: bool = False,
            cwd: str | None = None) -> str:
        line = " ".join(shlex.quote(c) if " " in c else c for c in cmd)
        self.log.append(line)
        print(f"  $ {line}" + (f"   (cwd={cwd})" if cwd else ""))
        if self.dry:
            return ""
        r = subprocess.run(cmd, capture_output=capture or check, text=True, cwd=cwd)
        out = (r.stdout or "") if (capture or check) else ""
        if r.returncode != 0:
            sys.stderr.write((r.stderr or "")[-2000:] + "\n")
            if check:
                raise SystemExit(f"[fail] 退出码 {r.returncode}: {line}")
        return out.strip()


def _push_archive(run: "Runner", s: Settings, scp: list[str], ssh: list[str],
                  src: Path, name: str, excludes: tuple[str, ...],
                  remote_dst: str, dry: bool) -> None:
    """本地打包 -> scp -> 远端解包 / pack locally, ship, unpack remotely.

    ⚠️ `scp` 用 **cwd + 纯文件名**，不传绝对路径：Windows 绝对路径里的盘符冒号
    会让 scp 把 `C` 当成主机名（`C:/tmp/x.tgz` -> host=C）。这是 Windows 侧最容易
    踩且报错最莫名的一个坑。/ scp misreads the drive-letter colon as a host separator.
    """
    tmp = Path(_TMP)
    local = tmp / name
    if dry:
        print(f"  # 打包 {posix(src)} -> {posix(local)}（排除 {', '.join(excludes)}）")
    else:
        n, total = make_archive(src, local, excludes)
        print(f"  打包 {n} 个文件 / {total/1e6:.1f} MB 原始 -> {posix(local)} "
              f"({local.stat().st_size/1e6:.1f} MB 压缩后)")
    run.run(scp + [name, f"{s.target}:/tmp/{name}"], cwd=posix(tmp))
    run.run(ssh + [f"mkdir -p {remote_dst} && tar -xzf /tmp/{name} -C {remote_dst} "
                   f"&& rm -f /tmp/{name}"])


def deploy(s: Settings, args: argparse.Namespace) -> Runner:
    run = Runner(args.dry_run)
    ssh, scp = _ssh(s), _scp(s)
    steps = [x for x in (args.steps or "").split(",") if x]
    if not s.host:
        raise SystemExit("[error] 未指定主机 —— 填 deploy/remote.env 的 OCR_HOST 或传 --host")

    if args.stop:
        print("[stop] 停远端服务 / stopping")
        run.run(ssh + [f"bash {s.remote_root}/run_service.sh stop"], check=False)
        return run

    if "check" in steps:
        print(f"[check] {s.target} 可达性与远端解释器 / reachability + interpreter")
        run.run(ssh + [f"hostname; {s.remote_py} -V; "
                       f"{s.remote_py} -c 'import openvino;print(\"openvino\", openvino.__version__)'"],
                capture=True)

    if "code" in steps:
        print(f"[code] 打包源码 -> {s.remote_root}")
        _push_archive(run, s, scp, ssh, _REPO, "agentic_ocr_code.tgz",
                      CODE_EXCLUDES, s.remote_root, args.dry_run)

    if "deps" in steps:
        print(f"[deps] pip install -e .[{s.extras}]（走节点自带代理 / uses the node's own proxy）")
        run.run(ssh + [f"cd {s.remote_root} && {s.remote_py} -m pip install -q -e '.[{s.extras}]' "
                       f"&& {s.remote_py} -c \"import agentic_ocr,sys;print('agentic_ocr ok', sys.version.split()[0])\""],
                capture=True)

    if "weights" in steps:
        src = Path(s.resolved_weights_src)
        print(f"[weights] {posix(src)} -> {s.weights_dst}")
        # dry-run 只是预览，权重还没就位也该能看 —— 真跑才 fail-fast。
        # / dry-run must work before the weights exist; only a real run hard-fails.
        if not src.is_dir() and not args.dry_run:
            raise SystemExit(f"[error] 本地权重目录不存在 / weights not found: {posix(src)}\n"
                             f"        先跑 python scripts/download_models.py ppocr --tier medium（需代理 ON）")
        lstat = local_dir_stat(src, excludes=(".cache",)) if src.is_dir() else (0, 0)
        rstat_raw = run.run(ssh + [remote_dir_stat(s.weights_dst)], capture=True)
        rstat = tuple(int(x) for x in (rstat_raw or "0 0").split()[:2]) if not args.dry_run else (0, 0)
        print(f"  local={lstat}  remote={rstat}")
        if should_send_weights(lstat, rstat):
            _push_archive(run, s, scp, ssh, src, "agentic_ocr_weights.tgz",
                          (".cache",), s.weights_dst, args.dry_run)
        else:
            print("  指纹一致，跳过传输 / fingerprint matches, skipped")

    if "launch" in steps:
        print(f"[launch] 写 run_service.sh 并启动 :{s.port}")
        script = launch_script(s)
        run.run(ssh + [f"cat > {s.remote_root}/run_service.sh << 'EOF_RUN'\n{script}\nEOF_RUN\n"
                       f"chmod +x {s.remote_root}/run_service.sh"])
        run.run(ssh + [f"bash {s.remote_root}/run_service.sh start"], capture=True)

    if "verify" in steps:
        print(f"[verify] {s.url}/health")
        if not args.dry_run:
            import time

            time.sleep(6)          # 给 --preload 载权重的时间 / let --preload finish
        out = run.run(ssh + [f"curl -s --noproxy '*' -m 60 http://127.0.0.1:{s.port}/health"],
                      capture=True)
        print(f"  {out[:400]}")
        if not args.dry_run and '"status":"ok"' not in out.replace(" ", ""):
            raise SystemExit("[fail] /health 不 ok —— 看远端日志：\n"
                             f"        ssh {s.target} 'tail -50 {s.remote_root}/service.log'")
    return run


def main(argv: list[str] | None = None) -> int:
    s, args = load_settings(argv)
    print(f"[deploy] agentic-ocr -> {s.target}:{s.port}  root={s.remote_root}"
          f"{'  (dry-run)' if args.dry_run else ''}")
    deploy(s, args)
    print(f"[done] 服务地址 / service URL: {s.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
