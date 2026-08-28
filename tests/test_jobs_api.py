"""批量 HTTP 端点离线测试 / batch endpoints offline tests —— dummy 后端 + TestClient。

覆盖：同步/异步提交、进度轮询、产物 zip 下载、任务删除、集群健康、错误分支。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_jobs_api.py -q
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from agentic_ocr import Config  # noqa: E402
from agentic_ocr.server.app import create_app  # noqa: E402


def _cfg(tmp_path) -> Config:
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    cfg.quality.judge = "heuristic"          # 离线：不碰 LLM
    cfg.vlm_fallback.enabled = False
    return cfg


def _client(tmp_path) -> TestClient:
    return TestClient(create_app(_cfg(tmp_path)))


def _png_bytes(size=(220, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def _upload_files(n: int = 3):
    return [("files", (f"p{i}.png", io.BytesIO(_png_bytes()), "image/png"))
            for i in range(n)]


def _wait(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    """轮询到任务结束 / poll until the job settles."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/ocr/jobs/{job_id}").json()
        if job["status"] not in ("pending", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"任务超时未完成 / job did not finish: {job_id}")


# ------------------------------------------------------------------ health
def test_health_exposes_capabilities(tmp_path):
    h = _client(tmp_path).get("/health").json()
    assert h["status"] == "ok" and h["backend"] == "dummy"
    # 运维/客户端要能一眼看清这台节点怎么配的
    for key in ("quality", "vlm_fallback", "parallel", "cluster", "export"):
        assert key in h, key
    assert h["export"]["formats"] == ["md", "html", "json"]


def test_cluster_health_standalone(tmp_path):
    d = _client(tmp_path).get("/cluster/health").json()
    assert d["role"] == "standalone" and d["nodes"] == []


# ------------------------------------------------------------------ 批量提交
def test_batch_upload_sync(tmp_path):
    c = _client(tmp_path)
    r = c.post("/ocr/batch?wait=true", files=_upload_files(3))
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "done" and job["total"] == 3
    res = job["result"]
    assert res["done"] == 3 and res["failed"] == 0
    assert len(res["results"]) == 3
    assert all(x["status"] == "ok" for x in res["results"])
    assert Path(res["files"]["index"]).exists()


def test_batch_upload_async_then_poll(tmp_path):
    c = _client(tmp_path)
    job = c.post("/ocr/batch", files=_upload_files(4)).json()
    assert job["job_id"] and job["status"] in ("pending", "running", "done")

    done = _wait(c, job["job_id"])
    assert done["status"] == "done"
    assert done["done"] == 4 and done["total"] == 4
    assert done["result"]["done"] == 4


def test_batch_server_side_dir(tmp_path):
    """目录在服务端本机 —— 不上传，服务端自己读（大批量常用）。"""
    src = tmp_path / "papers"
    src.mkdir()
    for i in range(3):
        (src / f"s{i}.png").write_bytes(_png_bytes())

    c = _client(tmp_path)
    job = c.post("/ocr/batch?wait=true", data={"dir": str(src)}).json()
    assert job["result"]["done"] == 3


def test_batch_requires_input(tmp_path):
    r = _client(tmp_path).post("/ocr/batch")
    assert r.status_code == 400


def test_batch_bad_dir_marks_job_failed(tmp_path):
    c = _client(tmp_path)
    job = c.post("/ocr/batch?wait=true", data={"dir": str(tmp_path / "nope")}).json()
    assert job["status"] == "failed" and "FileNotFoundError" in (job["error"] or "")


# ------------------------------------------------------------------ 任务管理
def test_job_listing_and_unknown_id(tmp_path):
    c = _client(tmp_path)
    job = c.post("/ocr/batch?wait=true", files=_upload_files(1)).json()
    ids = [j["job_id"] for j in c.get("/ocr/jobs").json()["jobs"]]
    assert job["job_id"] in ids
    assert c.get("/ocr/jobs/nosuchjob").status_code == 404


def test_download_artifacts_zip(tmp_path):
    c = _client(tmp_path)
    job = c.post("/ocr/batch?wait=true", files=_upload_files(2)).json()
    r = c.get(f"/ocr/jobs/{job['job_id']}/download")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"

    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert "summary.json" in names and "index.html" in names
    assert any(n.endswith("result.md") for n in names)
    assert any(n.endswith("result.html") for n in names)


def test_download_unknown_job_is_404(tmp_path):
    assert _client(tmp_path).get("/ocr/jobs/zzz/download").status_code == 404


def test_delete_job_removes_artifacts(tmp_path):
    c = _client(tmp_path)
    job = c.post("/ocr/batch?wait=true", files=_upload_files(1)).json()
    out_dir = Path(job["out_dir"])
    assert out_dir.exists()

    assert c.delete(f"/ocr/jobs/{job['job_id']}").status_code == 200
    assert not out_dir.exists()
    assert c.get(f"/ocr/jobs/{job['job_id']}").status_code == 404
    assert c.delete(f"/ocr/jobs/{job['job_id']}").status_code == 404
