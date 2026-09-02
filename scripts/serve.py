"""最小 HTTP 服务启动 / minimal server launcher —— 跨节点可达（默认 bind 0.0.0.0）。

用法 / usage:
    # 本地/跨节点均可（其他节点用打印出的 remote 地址访问）
    python scripts/serve.py --backend dummy --port 8000
    python scripts/serve.py --port 8000                        # 用 config 里的默认后端 ppocr
    MINERU_DEVICE_MODE=xpu python scripts/serve.py --backend mineru --port 8000

要点：本地服务不走代理（自动清 *_PROXY + 设 NO_PROXY）；跨节点时防火墙需放行该端口。
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

# 让脚本能 import 到 agentic_ocr（无论从哪个 cwd 运行）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _lan_ip() -> str:
    """取本机对外 LAN IP（供其他节点访问）。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="serve.py")
    ap.add_argument("--backend", default=None, help="覆盖后端 / override backend")
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default="0.0.0.0", help="默认 0.0.0.0（跨节点）；本机限定用 127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--preload", action="store_true",
                    help="启动时即加载模型（远端部署推荐：加载失败在 boot 阶段就报错，不用等客户端 500）")
    args = ap.parse_args(argv)

    # 本地服务不走代理 / bypass proxy for a local service
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        os.environ.pop(k, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

    import uvicorn

    from agentic_ocr.core.config import load_config
    from agentic_ocr.server.app import create_app

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend

    app = create_app(cfg)

    if args.preload:
        # 远端部署推荐：在 boot 阶段就把权重加载到设备，加载失败立刻抛（附完整堆栈），
        # 避免部署方误以为"服务已就绪"、直到客户端首个请求才收到 500。
        print(f"[serve] preloading backend '{cfg.backend}' … (首次可能较久 / may take a while)")
        try:
            app.state.module.backend.ensure_loaded()
            print(f"[serve] model loaded on device="
                  f"{getattr(app.state.module.backend, 'device', cfg.device)} ✓")
        except Exception:
            import traceback
            print("[serve] ✗ 模型加载失败 / model preload FAILED —— 见下方堆栈：")
            traceback.print_exc()
            print("[serve] 常见原因：远端缺权重 / model_path 指向开发机路径 / 首次下载被代理挡住 / "
                  "transformers·torch 版本不匹配。")
            return 1

    ip = _lan_ip()
    print(f"[serve] backend={cfg.backend}  device={cfg.device}  host={args.host}:{args.port}")
    print(f"[serve] local : http://127.0.0.1:{args.port}/docs")
    print(f"[serve] remote: http://{ip}:{args.port}/docs   ← 其他节点用此地址")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
