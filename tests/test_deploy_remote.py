"""scripts/deploy_remote.py 的离线单测 / offline tests for the remote deployer.

复测 / re-run
------------
    PY=C:/Users/test/miniforge3/envs/ov_env_py312/python.exe
    $PY -m pytest tests/test_deploy_remote.py -q          # 全部，约 1s
    $PY -m pytest tests/test_deploy_remote.py -q -k excl  # 只跑排除规则

覆盖什么 / what this covers
---------------------------
本文件**只测命令构造与纯函数**，一条网络请求都不发、一个远端都不碰
（`deploy(..., --dry-run)` 下 `Runner` 只记录不执行）。覆盖：

1. `load_settings` 的优先级：CLI > 进程环境 > deploy/remote.env > 默认值。
2. `is_excluded` 的匹配语义：整段路径 / 嵌套目录 / `*.pyc` 后缀，且不误伤 `my_models.py`。
3. **`local_dir_stat` 与 `make_archive` 必须数出同样的文件数** —— 两者用不同排除规则时，
   本地/远端指纹永远不等，权重每次部署都白传一遍（幂等静默失效）。这条是回归护栏。
4. `should_send_weights` 的跳过判定。
5. `launch_script` 生成的 bash：`~` 已展开成 `$HOME`（双引号内 `~` 不展开，会得到
   一个名叫 `~` 的路径）、代理已清、端口正确、`AGENTIC_OCR_FALLBACK=0`（远端不装 MinerU）。
6. `scp` 用 **cwd + 纯文件名**：Windows 绝对路径的盘符冒号会被 scp 当成 `host:path` 分隔符。

不覆盖什么 / not covered
------------------------
真实 ssh/scp 连通性、远端 pip 安装结果、服务能否起来 —— 那些属于部署本身，
由 `python scripts/deploy_remote.py --steps verify` 打 `/health` 验收，见 docs/05_deployment.md。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    """按路径加载 scripts/deploy_remote.py（它不是包的一部分）。

    ⚠️ 必须**先注册进 `sys.modules` 再 exec** —— `@dataclass` 在处理注解时会去
    `sys.modules[cls.__module__]` 取命名空间，模块没注册就拿到 None 并抛
    `AttributeError: 'NoneType' object has no attribute '__dict__'`。
    / register before exec: @dataclass resolves annotations via sys.modules.
    """
    import sys

    spec = importlib.util.spec_from_file_location(
        "deploy_remote_ocr", _ROOT / "scripts" / "deploy_remote.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


dr = _load_module()


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    p = tmp_path / "remote.env"
    p.write_text(
        "# 注释行\n"
        "OCR_HOST=10.0.0.9\n"
        'OCR_USER="bob"\n'
        "OCR_PORT=9001\n"
        "AGENTIC_OCR_DEVICE=CPU\n",
        encoding="utf-8")
    return p


# --------------------------------------------------------------- 配置优先级
def test_settings_from_env_file(env_file, monkeypatch):
    monkeypatch.delenv("OCR_HOST", raising=False)
    s, _ = dr.load_settings(["--env-file", str(env_file)])
    assert (s.host, s.user, s.port) == ("10.0.0.9", "bob", 9001)
    assert s.target == "bob@10.0.0.9"
    assert s.url == "http://10.0.0.9:9001"


def test_cli_beats_env_and_file(env_file, monkeypatch):
    monkeypatch.setenv("OCR_HOST", "10.0.0.8")
    s, _ = dr.load_settings(["--env-file", str(env_file), "--host", "10.0.0.7"])
    assert s.host == "10.0.0.7"                     # CLI 最高
    s2, _ = dr.load_settings(["--env-file", str(env_file)])
    assert s2.host == "10.0.0.8"                    # 无 CLI 时进程环境高于文件


def test_defaults_when_nothing_set(tmp_path, monkeypatch):
    for k in ("OCR_HOST", "OCR_USER", "OCR_PORT"):
        monkeypatch.delenv(k, raising=False)
    s, _ = dr.load_settings(["--env-file", str(tmp_path / "missing.env")])
    assert s.port == 8000 and s.user == "xkd"
    assert s.remote_root == "~/Agentic_OCR_Module"


def test_agentic_env_vars_are_forwarded(env_file, monkeypatch):
    monkeypatch.delenv("AGENTIC_OCR_DEVICE", raising=False)
    s, _ = dr.load_settings(["--env-file", str(env_file)])
    assert s.service_env["AGENTIC_OCR_DEVICE"] == "CPU"      # 来自 env 文件
    assert s.service_env["AGENTIC_OCR_FALLBACK"] == "0"      # 默认：远端不装 MinerU


# --------------------------------------------------------------- 排除规则
@pytest.mark.parametrize("rel,expected", [
    ("agentic_ocr/cli.py", False),
    ("my_models.py", False),                 # 不能被 "models" 误伤
    ("models/ppocrv6/inference.onnx", True),
    ("a/__pycache__/x.pyc", True),
    ("agentic_ocr/x.pyc", True),             # *.pyc 后缀
    ("deploy/remote.env", True),             # 含账号，不上传
    ("deploy/remote.env.example", False),
    (".git/config", True),
    ("outputs/run1/a.md", True),
])
def test_is_excluded(rel, expected):
    assert dr.is_excluded(rel) is expected


def test_nested_exclude_dir_is_caught():
    """嵌套目录也要排掉 —— 权重目录里的 .cache 就是嵌在两层下面的。"""
    assert dr.is_excluded("PP-OCRv6_medium_det_onnx/.cache/x", (".cache",)) is True


# --------------------------------------------------------------- 幂等护栏
def test_stat_and_archive_agree_on_file_count(tmp_path):
    """`local_dir_stat` 与 `make_archive` 必须同口径 —— 否则幂等静默失效。

    实测踩过：stat 只排顶层 `.cache`、archive 连嵌套一起排，本地数 22 个、
    远端解包后 10 个，指纹永远不等 -> 每次部署重传 100MB 权重。
    """
    src = tmp_path / "w"
    (src / "sub" / ".cache").mkdir(parents=True)
    (src / "a.bin").write_bytes(b"x" * 10)
    (src / "sub" / "b.bin").write_bytes(b"y" * 20)
    (src / "sub" / ".cache" / "junk").write_bytes(b"z" * 5)

    n_stat, bytes_stat = dr.local_dir_stat(src, excludes=(".cache",))
    n_arc, bytes_arc = dr.make_archive(src, tmp_path / "out.tgz", excludes=(".cache",))
    assert (n_stat, bytes_stat) == (n_arc, bytes_arc) == (2, 30)


@pytest.mark.parametrize("local,remote,expected", [
    ((10, 139), (10, 139), False),      # 完全一致 -> 跳过
    ((10, 139), (0, 0), True),          # 没传过
    ((10, 139), (10, 100), True),       # 传了一半
    ((10, 139), (9, 139), True),        # 少一个文件
])
def test_should_send_weights(local, remote, expected):
    assert dr.should_send_weights(local, remote) is expected


# --------------------------------------------------------------- 路径归一
@pytest.mark.parametrize("raw,expected", [
    ("C:\\Users\\test\\x", "/c/Users/test/x"),
    ("C:/Users/test/x", "/c/Users/test/x"),
    ("/home/xkd/x", "/home/xkd/x"),          # Linux 原样
    ("relative/path", "relative/path"),
])
def test_posix(raw, expected):
    assert dr.posix(raw) == expected


def test_expand_home():
    assert dr.expand_home("~/a/b") == "$HOME/a/b"
    assert dr.expand_home("/abs/a") == "/abs/a"


# --------------------------------------------------------------- 生成的启动脚本
def test_launch_script_shape(env_file):
    s, _ = dr.load_settings(["--env-file", str(env_file)])
    sh = dr.launch_script(s)
    # `~` 在双引号内不展开 -> 必须已经是 $HOME
    assert 'PY="$HOME/miniforge3' in sh and '"~/' not in sh
    assert "PORT=9001" in sh
    assert 'export AGENTIC_OCR_FALLBACK="0"' in sh          # 远端不装 MinerU
    assert "unset http_proxy" in sh and "NO_PROXY=" in sh    # 内网服务不走代理
    for verb in ("start", "stop", "status"):
        assert verb in sh


# --------------------------------------------------------------- 命令构造（dry-run）
def _dry(env_file, steps):
    s, args = dr.load_settings(["--env-file", str(env_file), "--dry-run", "--steps", steps])
    return dr.deploy(s, args).log


def test_scp_uses_bare_filename_not_absolute_path(env_file):
    """scp 的源必须是纯文件名（配 cwd=/tmp）。

    绝对路径带盘符冒号时 scp 会把 `C:` 当 `host:` 解析 —— 报错信息是
    "ssh: Could not resolve hostname c"，与真正的原因毫无关系，极难定位。
    """
    lines = _dry(env_file, "code")
    scp_lines = [x for x in lines if x.startswith("scp ")]
    assert scp_lines, "code 步骤应有一条 scp"
    assert "agentic_ocr_code.tgz bob@10.0.0.9:/tmp/agentic_ocr_code.tgz" in scp_lines[0]
    assert ":" not in scp_lines[0].split()[-2]          # 源参数里没有冒号


def test_dry_run_covers_all_steps(env_file):
    lines = _dry(env_file, "check,code,deps,weights,launch,verify")
    joined = "\n".join(lines)
    assert "hostname;" in joined                                    # check
    assert "tar -xzf /tmp/agentic_ocr_code.tgz" in joined           # code
    # 注意：日志里的命令是 shlex 转义过的（内层单引号变成 '"'"'），所以分片断言
    assert "pip install -q -e" in joined and "serve,ppocr,dev" in joined   # deps
    assert "run_service.sh start" in joined                         # launch
    assert "http://127.0.0.1:9001/health" in joined                 # verify（端口来自 env 文件）


def test_stop_only_stops(env_file):
    s, args = dr.load_settings(["--env-file", str(env_file), "--dry-run", "--stop"])
    lines = dr.deploy(s, args).log
    assert len(lines) == 1 and "run_service.sh stop" in lines[0]


def test_missing_host_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.delenv("OCR_HOST", raising=False)
    s, args = dr.load_settings(["--env-file", str(tmp_path / "none.env"), "--dry-run"])
    with pytest.raises(SystemExit, match="OCR_HOST"):
        dr.deploy(s, args)


def test_dry_run_works_without_local_weights(tmp_path, env_file):
    """权重还没下载时也要能 `--dry-run` 预览部署。

    这条同时是「离线测试不依赖环境状态」的护栏：早先 dry-run 之所以能过，
    只是因为开发机上恰好存在 <repo>/models/ppocrv6；换台干净机器就会红。
    """
    s, args = dr.load_settings(["--env-file", str(env_file), "--dry-run",
                                "--steps", "weights",
                                "--weights-src", str(tmp_path / "not-there")])
    lines = dr.deploy(s, args).log                      # 不抛
    assert any("not-there" in x or "agentic_ocr_weights.tgz" in x for x in lines)
