"""最小 HTTP 客户端 / minimal client —— 测试本地或远程节点的 OCR 服务。

**纯标准库**，客户端节点无需安装 agentic_ocr，拷这一个文件即可跨节点测。

用法 / usage:
    python scripts/client.py --url http://127.0.0.1:8000 --file page_001.png
    python scripts/client.py --url http://10.239.1.23:8000 --file doc.pdf --out result.json

要点：请求强制**不走代理**（Intel 内网关键），无论目标是 localhost 还是远程 IP。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid

# 强制不走代理（空 ProxyHandler）——目标是内网 IP 时最关键
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url: str, timeout: float = 10.0) -> str:
    with _OPENER.open(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")


def _post_upload(url: str, file_path: str, timeout: float) -> dict:
    """multipart/form-data 上传单个文件到 /ocr/upload。"""
    name = os.path.basename(file_path)
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    with open(file_path, "rb") as f:
        payload = f.read()
    boundary = "----aocr" + uuid.uuid4().hex
    head = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode()
    body = head + payload + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/ocr/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="client.py")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="服务地址 / server base URL")
    ap.add_argument("--file", required=True, help="图片或 PDF / image or PDF")
    ap.add_argument("--out", default=None, help="把完整 JSON 结果存到此文件")
    ap.add_argument("--timeout", type=float, default=1800.0, help="请求超时秒（模型首载可能久）")
    args = ap.parse_args(argv)

    base = args.url.rstrip("/")
    try:
        print("[health ]", _get(base + "/health"))
        print("[backends]", _get(base + "/backends"))
    except Exception as e:  # noqa: BLE001
        print(f"[error] 连不上服务 {base}: {type(e).__name__}: {e}")
        print("  检查：服务是否已起？端口/IP 对不对？跨节点防火墙放行？目标 IP 是否被代理拦截？")
        return 2

    print(f"[ocr] 上传 {args.file} → {base}/ocr/upload …")
    t0 = time.time()
    try:
        d = _post_upload(base, args.file, args.timeout)
    except urllib.error.HTTPError as e:
        # 服务端 500 的真实原因在响应体里 / real cause is in the response body
        body = ""
        try:
            body = e.read().decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            pass
        print(f"[error] HTTP {e.code} {e.reason} —— 服务端返回 / server said:")
        print("  " + (body[:1500] or "(空 / empty)"))
        print("  提示：完整堆栈见**服务端控制台**（serve.py 那个窗口）。")
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"[error] 请求失败: {type(e).__name__}: {e}")
        return 3
    dt = time.time() - t0

    print(f"[ok] {dt:.1f}s  backend={d.get('backend')}  device={d.get('device')}  "
          f"pages={len(d.get('pages', []))}  server_elapsed={d.get('elapsed_s')}s")
    for i, p in enumerate(d.get("pages", [])):
        print(f"  page{i}: blocks={len(p['blocks'])} rois={len(p['rois'])} "
              f"md={len(p['markdown'])}chars")
    print("---- markdown head ----")
    print((d.get("markdown") or "")[:500])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
