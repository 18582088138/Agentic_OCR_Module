"""最小 HTTP 客户端 / minimal client —— 测试本地或远程节点的 OCR 服务。

**纯标准库**，客户端节点无需安装 agentic_ocr，拷这一个文件即可跨节点测。

用法 / usage:
    # 单文件（同步）
    python scripts/client.py --url http://127.0.0.1:8000 --file page_001.png

    # 文件夹批量：把目录里的文件全部上传，异步 job + 轮询进度
    python scripts/client.py --url http://127.0.0.1:8000 --dir ./samples/img

    # 文件夹批量：目录在**服务端**本机（不上传，服务端自己读）
    python scripts/client.py --url http://127.0.0.1:8000 --server-dir /data/papers

    # 跑完后把产物 zip 下载到本地
    python scripts/client.py --url http://127.0.0.1:8000 --dir ./img --download out.zip

    # 看集群里各 worker 节点是否存活
    python scripts/client.py --url http://127.0.0.1:8000 --cluster

要点：请求强制**不走代理**（Intel 内网关键），无论目标是 localhost 还是远程 IP。

⚠️ 下面的 multipart 拼装与空 ProxyHandler 与 `agentic_ocr/pipeline/cluster.py`（NodeClient）
**刻意重复**，不要合并 —— 换来的是本文件可以单独拷到未安装 agentic_ocr 的机器上直接跑。
任一处改动请同步另一处。表格字段名与 `FileResult.summary()` 保持一致（那边是模型对象，
这边只有 HTTP 返回的 dict，故共用字段名而不共用代码）。
Deliberate duplication with pipeline/cluster.py — keeps this file copy-paste portable.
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

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}


def _get(url: str, timeout: float = 10.0) -> str:
    with _OPENER.open(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")


def _multipart(fields: dict[str, str], files: list[tuple[str, str]]) -> tuple[bytes, str]:
    """拼 multipart/form-data 请求体 / build a multipart body.

    fields: 普通表单字段；files: [(表单名, 本地路径), ...]
    """
    boundary = "----aocr" + uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for field, path in files:
        name = os.path.basename(path)
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            payload = f.read()
        parts.append((f"--{boundary}\r\n"
                      f'Content-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                      f"Content-Type: {ctype}\r\n\r\n").encode())
        parts.append(payload)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _post(url: str, body: bytes, ctype: str, timeout: float) -> dict:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _explain_http_error(e: urllib.error.HTTPError) -> None:
    body = ""
    try:
        body = e.read().decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        pass
    print(f"[error] HTTP {e.code} {e.reason} —— 服务端返回 / server said:")
    print("  " + (body[:1500] or "(空 / empty)"))
    print("  提示：完整堆栈见**服务端控制台**（serve.py 那个窗口）。")


def _collect(folder: str, recursive: bool) -> list[str]:
    out: list[str] = []
    if recursive:
        for root, _dirs, names in os.walk(folder):
            out += [os.path.join(root, n) for n in names
                    if os.path.splitext(n)[1].lower() in IMAGE_EXT]
    else:
        out = [os.path.join(folder, n) for n in os.listdir(folder)
               if os.path.splitext(n)[1].lower() in IMAGE_EXT
               and os.path.isfile(os.path.join(folder, n))]
    return sorted(out)


# ------------------------------------------------------------------ 单文件
def run_single(base: str, path: str, timeout: float, out: str | None) -> int:
    print(f"[ocr] 上传 {path} → {base}/ocr/upload …")
    t0 = time.time()
    body, ctype = _multipart({}, [("file", path)])
    try:
        d = _post(base + "/ocr/upload", body, ctype, timeout)
    except urllib.error.HTTPError as e:
        _explain_http_error(e)
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"[error] 请求失败: {type(e).__name__}: {e}")
        return 3
    dt = time.time() - t0

    q = d.get("quality") or {}
    print(f"[ok] {dt:.1f}s  backend={d.get('backend')}  device={d.get('device')}  "
          f"pages={len(d.get('pages', []))}  server_elapsed={d.get('elapsed_s')}s"
          + (f"  quality={q.get('verdict')}({q.get('score')})" if q else ""))
    fb = (d.get("meta") or {}).get("fallback_pages") or []
    if fb:
        print(f"  回退页 / fallback pages: {fb}")
    for i, p in enumerate(d.get("pages", [])):
        print(f"  page{i}: blocks={len(p['blocks'])} rois={len(p['rois'])} "
              f"md={len(p['markdown'])}chars backend={p.get('backend_used')}")
    print("---- markdown head ----")
    print((d.get("markdown") or "")[:500])

    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out}")
    return 0


# -------------------------------------------------------------------- 批量
def run_batch(base: str, args) -> int:
    fields = {"recursive": "true" if args.recursive else "false"}
    files: list[tuple[str, str]] = []
    if args.server_dir:
        fields["dir"] = args.server_dir
        print(f"[batch] 服务端目录 / server-side dir: {args.server_dir}")
    else:
        paths = _collect(args.dir, args.recursive)
        if not paths:
            print(f"[error] 目录里没有可处理的文件 / no inputs in {args.dir}")
            return 2
        files = [("files", p) for p in paths]
        print(f"[batch] 上传 {len(paths)} 个文件 → {base}/ocr/batch …")
    if args.workers:
        fields["workers"] = str(args.workers)
    if args.batch_size:
        fields["batch_size"] = str(args.batch_size)

    body, ctype = _multipart(fields, files)
    url = base + "/ocr/batch" + ("?wait=true" if args.wait else "")
    try:
        job = _post(url, body, ctype, args.timeout)
    except urllib.error.HTTPError as e:
        _explain_http_error(e)
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"[error] 请求失败: {type(e).__name__}: {e}")
        return 3

    job_id = job.get("job_id")
    print(f"[job] id={job_id} status={job.get('status')}")

    t0 = time.time()
    while job.get("status") in ("pending", "running"):
        time.sleep(args.poll_interval)
        try:
            job = json.loads(_get(f"{base}/ocr/jobs/{job_id}", timeout=30))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 轮询失败，重试 / poll failed: {type(e).__name__}: {e}")
            continue
        print(f"  [{job.get('done')}/{job.get('total')}] {job.get('last', '')}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    if job.get("status") == "failed":
        print(f"[error] 任务失败 / job failed: {job.get('error')}")
        return 3

    _print_batch_table(job)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False, indent=2)
        print(f"[saved] {args.out}")
    if args.download:
        try:
            with _OPENER.open(f"{base}/ocr/jobs/{job_id}/download",
                              timeout=args.timeout) as r:
                blob = r.read()
            with open(args.download, "wb") as f:
                f.write(blob)
            print(f"[saved] {args.download} ({len(blob)} bytes)")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 产物下载失败 / download failed: {type(e).__name__}: {e}")
    return 0


def _print_batch_table(job: dict) -> None:
    res = job.get("result") or {}
    rows = res.get("results") or []
    print(f"\n[done] {res.get('done')} ok / {res.get('failed')} failed / "
          f"{res.get('total')} total in {res.get('elapsed_s')}s")
    if res.get("meta", {}).get("lanes"):
        print(f"  车道 / lanes: {res['meta']['lanes']}")
    print(f"{'文件 / file':<34}{'状态':<8}{'质量':<12}{'回退':<6}{'页':<5}{'耗时':<9}节点")
    for r in rows:
        rr = r.get("result") or {}
        q = rr.get("quality") or {}
        qs = f"{q.get('verdict')}({q.get('score')})" if q else "-"
        fb = len((rr.get("meta") or {}).get("fallback_pages") or [])
        print(f"{str(r.get('source'))[:33]:<34}{str(r.get('status')):<8}{qs:<12}"
              f"{fb:<6}{len(rr.get('pages') or []):<5}"
              f"{float(r.get('elapsed_s') or 0):<9.1f}{r.get('node')}")
        if r.get("error"):
            print(f"    ! {r['error']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="client.py")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="服务地址 / server base URL")
    ap.add_argument("--file", help="单个图片或 PDF / one image or PDF")
    ap.add_argument("--dir", help="本地文件夹（把里面的文件都上传）/ local folder to upload")
    ap.add_argument("--server-dir", help="**服务端**可见的目录路径（不上传）/ server-side folder")
    ap.add_argument("--recursive", action="store_true", default=True, help="递归子目录（默认开）")
    ap.add_argument("--no-recursive", dest="recursive", action="store_false")
    ap.add_argument("--wait", action="store_true", help="同步等批量跑完再返回（小批量用）")
    ap.add_argument("--poll-interval", type=float, default=3.0, help="轮询间隔秒")
    ap.add_argument("--workers", type=int, default=None, help="覆盖服务端文件级并行数")
    ap.add_argument("--batch-size", type=int, default=None, help="覆盖服务端页级批大小")
    ap.add_argument("--cluster", action="store_true", help="只查集群各节点存活情况")
    ap.add_argument("--out", default=None, help="把完整 JSON 结果存到此文件")
    ap.add_argument("--download", default=None, help="把该任务产物 zip 下载到此路径")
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

    if args.cluster:
        print("[cluster]", _get(base + "/cluster/health", timeout=30))
        return 0
    if args.dir or args.server_dir:
        return run_batch(base, args)
    if args.file:
        return run_single(base, args.file, args.timeout, args.out)
    print("[error] 需要 --file / --dir / --server-dir / --cluster 之一")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
