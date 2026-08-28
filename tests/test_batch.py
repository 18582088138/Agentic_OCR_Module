"""批量与多节点离线测试 / batch & cluster offline tests —— dummy 后端 + 假节点。

零模型零网络：远端节点用 monkeypatch 的 NodeClient 顶替，验证分派/剔除/重投/退化。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_batch.py -q
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PIL import Image

from agentic_ocr import Config, OCRModule
from agentic_ocr.core.types import BatchRequest, JobStatus
from agentic_ocr.io import loader
from agentic_ocr.pipeline.batch import BatchRunner
from agentic_ocr.pipeline.cluster import ClusterCoordinator


def _png(path: Path, size=(300, 400)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


def _tree(root: Path, n: int = 3, nested: int = 2) -> Path:
    """造一个含子目录与干扰文件的输入树 / an input tree with noise files."""
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        _png(root / f"page_{i:03d}.png")
    (root / "notes.txt").write_text("不是图片 / not an input", encoding="utf-8")
    if nested:
        for i in range(nested):
            _png(root / "sub" / f"deep_{i:03d}.png")
        (root / "sub" / "readme.md").write_text("ignore me", encoding="utf-8")
    return root


def _module(tmp_path: Path, **over) -> OCRModule:
    cfg = Config(backend="dummy", output_dir=str(tmp_path / "out"))
    cfg.quality.judge = "heuristic"          # 不碰 LLM / no LLM in offline tests
    cfg.vlm_fallback.enabled = False
    for k, v in over.items():
        setattr(cfg, k, v)
    return OCRModule(cfg)


# ------------------------------------------------------------------ 输入展开
def test_collect_inputs_filters_and_recurses(tmp_path):
    root = _tree(tmp_path / "in")
    files = loader.collect_inputs(root, recursive=True)
    names = [f.name for f in files]
    assert len(files) == 5
    assert "notes.txt" not in names and "readme.md" not in names
    assert files == sorted(files, key=lambda f: str(f).lower()), "顺序必须稳定 / stable order"


def test_collect_inputs_non_recursive(tmp_path):
    root = _tree(tmp_path / "in")
    assert len(loader.collect_inputs(root, recursive=False)) == 3


def test_collect_inputs_single_file(tmp_path):
    p = _png(tmp_path / "one.png")
    assert loader.collect_inputs(p) == [p]


def test_collect_inputs_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.collect_inputs(tmp_path / "nope")


def test_resolve_inputs_dedupes(tmp_path):
    root = _tree(tmp_path / "in", n=2, nested=0)
    mod = _module(tmp_path)
    runner = mod.batch_runner()
    req = BatchRequest(dir=str(root), paths=[str(root / "page_000.png")])
    assert len(runner.resolve_inputs(req)) == 2, "同一文件不该被跑两次 / dedupe"


# ------------------------------------------------------------------ 本地批量
def test_batch_runs_all_files_and_exports_summary(tmp_path):
    root = _tree(tmp_path / "in")
    mod = _module(tmp_path)
    out = tmp_path / "batch"
    res = mod.batch_runner().run(BatchRequest(dir=str(root)), out, job_id="t1")

    assert res.status == JobStatus.done
    assert res.total == 5 and res.done == 5 and res.failed == 0
    assert all(r.status == "ok" and r.node == "local" for r in res.results)
    # 汇总产物 / batch-level artifacts
    assert Path(res.files["summary"]).exists()
    assert Path(res.files["index"]).exists()
    summary = json.loads(Path(res.files["summary"]).read_text(encoding="utf-8"))
    assert summary["total"] == 5 and len(summary["results"]) == 5
    # 每个文件自己的产物 / per-file artifacts
    for r in res.results:
        assert Path(r.files["md"]).exists()
        assert Path(r.files["html"]).exists()
        assert Path(r.files["json"]).exists()


def test_batch_output_layout_is_flat(tmp_path):
    """产物应是 <batch>/<文件名>/result.*，不能多套一层同名目录。"""
    root = _tree(tmp_path / "in", n=1, nested=0)
    mod = _module(tmp_path)
    out = tmp_path / "batch"
    res = mod.batch_runner().run(BatchRequest(dir=str(root)), out)

    md = Path(res.results[0].files["md"])
    assert md == out / "page_000" / "result.md", md
    assert not (out / "page_000" / "page_000").exists()


def test_same_named_files_get_separate_output_dirs(tmp_path):
    """不同子目录下的同名文件（扫描件常态）不能互相覆盖产物。"""
    root = tmp_path / "in"
    _png(root / "a" / "page_001.png")
    _png(root / "b" / "page_001.png")

    mod = _module(tmp_path)
    res = mod.batch_runner().run(BatchRequest(dir=str(root)), tmp_path / "batch")

    assert res.done == 2
    dirs = {str(Path(r.files["md"]).parent) for r in res.results}
    assert len(dirs) == 2, f"两个同名文件产物撞车了 / outputs collided: {dirs}"


def test_batch_one_bad_file_does_not_stop_the_rest(tmp_path):
    root = tmp_path / "in"
    _png(root / "ok_1.png")
    _png(root / "ok_2.png")
    (root / "broken.png").write_bytes(b"this is not a png")      # 坏文件

    mod = _module(tmp_path)
    res = mod.batch_runner().run(BatchRequest(dir=str(root)), tmp_path / "b", job_id="t2")

    assert res.total == 3 and res.done == 2 and res.failed == 1
    bad = [r for r in res.results if r.status == "error"]
    assert len(bad) == 1 and bad[0].source == "broken.png" and bad[0].error


def test_batch_empty_folder_is_not_an_error(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    mod = _module(tmp_path)
    res = mod.batch_runner().run(BatchRequest(dir=str(empty)), tmp_path / "b")
    assert res.status == JobStatus.done and res.total == 0
    assert Path(res.files["summary"]).exists()


def test_batch_progress_is_monotonic(tmp_path):
    root = _tree(tmp_path / "in", n=4, nested=0)
    mod = _module(tmp_path)
    seen: list[int] = []
    lock = threading.Lock()

    def on_progress(done, total, last):
        with lock:
            seen.append(done)
        assert total == 4

    mod.batch_runner().run(BatchRequest(dir=str(root)), tmp_path / "b",
                           on_progress=on_progress)
    assert sorted(seen) == [1, 2, 3, 4]


def test_batch_cancel_stops_early(tmp_path):
    root = _tree(tmp_path / "in", n=6, nested=0)
    mod = _module(tmp_path)
    cancel = threading.Event()
    cancel.set()                                   # 一开始就取消
    res = mod.batch_runner().run(BatchRequest(dir=str(root)), tmp_path / "b",
                                 cancel=cancel)
    assert res.status == JobStatus.cancelled
    assert res.done + res.failed < 6


def test_parallel_pdf_batch_does_not_crash(tmp_path):
    """PDF + workers>1 的并发回归 / thread-safety regression for PDFium.

    PDFium 不是线程安全的：没加锁时多线程同时渲 PDF 会让**整个进程**崩在 C++ 层
    (`bad_variant_access was thrown in -fno-exceptions mode`)，Python 侧 try/except 抓不到。
    这个用例是那道护栏 —— 一旦锁被去掉，它会直接把 pytest 进程带走（而不是安静地失败）。
    """
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    for i in range(6):
        pages = [Image.new("RGB", (240, 320), "white") for _ in range(3)]
        pages[0].save(pdf_dir / f"doc_{i}.pdf", save_all=True, append_images=pages[1:])

    mod = _module(tmp_path)
    res = mod.batch_runner().run(BatchRequest(dir=str(pdf_dir), workers=4),
                                 tmp_path / "b", job_id="pdf")
    assert res.done == 6 and res.failed == 0, [r.error for r in res.results]
    assert all(len(r.result.pages) == 3 for r in res.results), "多页 PDF 应全部渲染"


def test_workers_override_creates_more_lanes(tmp_path):
    root = _tree(tmp_path / "in", n=4, nested=0)
    mod = _module(tmp_path)
    res = mod.batch_runner().run(BatchRequest(dir=str(root), workers=3), tmp_path / "b")
    assert res.meta["lanes"] == ["local"] * 3


# ------------------------------------------------------------------ 多节点
class FakeNode:
    """假 worker 节点：alive 可控，upload 返回一个合法的 OCRResult JSON。"""

    def __init__(self, url: str, alive: bool = True, fail: bool = False):
        self.base_url = url
        self.alive = alive
        self.fail = fail
        self.uploaded: list[str] = []

    def health(self):
        return {"status": "ok"} if self.alive else None

    def upload(self, path):
        if self.fail:
            raise RuntimeError(f"{self.base_url} exploded")
        self.uploaded.append(Path(path).name)
        return {
            "source": Path(path).name, "backend": "remote-dummy", "device": "cpu",
            "markdown": f"# remote {Path(path).name}",
            "pages": [{"index": 0, "width": 300, "height": 400,
                       "markdown": f"# remote {Path(path).name}",
                       "blocks": [], "rois": []}],
            "elapsed_s": 0.1, "meta": {},
        }


def _coordinator(nodes: list[FakeNode], include_self: bool = False) -> ClusterCoordinator:
    """用假节点顶替真实探活 / a coordinator whose probing resolves to FakeNodes."""
    from agentic_ocr.core.config import ClusterConfig
    cfg = ClusterConfig(role="coordinator", include_self=include_self,
                        nodes=[n.base_url for n in nodes])
    coord = ClusterCoordinator(cfg)
    # BatchRunner 每次批量前会 refresh 探活，所以这里要覆写方法而不是塞 _live 缓存。
    coord.live_nodes = lambda refresh=False: [n for n in nodes if n.alive]  # type: ignore
    return coord


def test_coordinator_distributes_across_nodes(tmp_path):
    root = _tree(tmp_path / "in", n=6, nested=0)
    a, b = FakeNode("http://node-a:8000"), FakeNode("http://node-b:8000")
    mod = _module(tmp_path)
    runner = BatchRunner(mod, mod.config, coordinator=_coordinator([a, b]))
    res = runner.run(BatchRequest(dir=str(root)), tmp_path / "b", job_id="c1")

    assert res.done == 6 and res.failed == 0
    assert len(a.uploaded) + len(b.uploaded) == 6
    assert a.uploaded and b.uploaded, "两个节点都该分到活 / both nodes should get work"
    assert {r.node for r in res.results} == {a.base_url, b.base_url}
    # 远端跑、本地导出 —— 用户只跟协调者一处取产物
    for r in res.results:
        assert Path(r.files["md"]).exists() and Path(r.files["html"]).exists()


def test_dead_node_is_excluded(tmp_path):
    root = _tree(tmp_path / "in", n=4, nested=0)
    alive, dead = FakeNode("http://alive:8000"), FakeNode("http://dead:8000", alive=False)
    mod = _module(tmp_path)
    runner = BatchRunner(mod, mod.config, coordinator=_coordinator([alive, dead]))
    res = runner.run(BatchRequest(dir=str(root)), tmp_path / "b")

    assert res.done == 4
    assert len(alive.uploaded) == 4 and dead.uploaded == []


def test_failed_node_retries_on_another(tmp_path):
    root = _tree(tmp_path / "in", n=2, nested=0)
    bad, good = FakeNode("http://bad:8000", fail=True), FakeNode("http://good:8000")
    mod = _module(tmp_path)
    runner = BatchRunner(mod, mod.config, coordinator=_coordinator([bad, good]))
    res = runner.run(BatchRequest(dir=str(root)), tmp_path / "b")

    assert res.failed == 0, [r.error for r in res.results]
    assert len(good.uploaded) == 2
    assert all(r.node == "http://good:8000" for r in res.results)


def test_sole_node_dying_falls_back_to_local(tmp_path):
    """唯一的 worker 中途挂掉：这些文件必须改在本地跑完，而不是判 error。

    真实复现：杀掉 worker 后重跑批量，曾有文件带着 URLError 判失败。
    Regression: a worker dying mid-batch must not fail its files.
    """
    root = _tree(tmp_path / "in", n=3, nested=0)
    dying = FakeNode("http://dying:8000", fail=True)     # 探活说活着，upload 就炸
    mod = _module(tmp_path)
    runner = BatchRunner(mod, mod.config, coordinator=_coordinator([dying]))
    res = runner.run(BatchRequest(dir=str(root)), tmp_path / "b")

    assert res.failed == 0, [r.error for r in res.results]
    assert all(r.node == "local(fallback)" for r in res.results), \
        [r.node for r in res.results]
    assert all(Path(r.files["md"]).exists() for r in res.results)


def test_liveness_is_reprobed_each_batch(tmp_path):
    """存活列表不能只在进程启动时探一次 —— 每批开始前必须重探。"""
    root = _tree(tmp_path / "in", n=2, nested=0)
    node = FakeNode("http://flaky:8000")
    mod = _module(tmp_path)
    coord = _coordinator([node])
    calls: list[bool] = []
    inner = coord.live_nodes
    coord.live_nodes = lambda refresh=False: (calls.append(refresh) or inner(refresh))

    BatchRunner(mod, mod.config, coordinator=coord).run(
        BatchRequest(dir=str(root)), tmp_path / "b")
    assert True in calls, "批量开始前应带 refresh=True 重新探活 / expect a refresh probe"


def test_no_live_nodes_falls_back_to_local(tmp_path):
    root = _tree(tmp_path / "in", n=3, nested=0)
    dead = FakeNode("http://dead:8000", alive=False)
    mod = _module(tmp_path)
    runner = BatchRunner(mod, mod.config, coordinator=_coordinator([dead]))
    res = runner.run(BatchRequest(dir=str(root)), tmp_path / "b")

    assert res.done == 3
    assert all(r.node == "local" for r in res.results), "全宕应退化为纯本地 / degrade to local"


def test_include_self_adds_local_lanes(tmp_path):
    root = _tree(tmp_path / "in", n=4, nested=0)
    a = FakeNode("http://node-a:8000")
    mod = _module(tmp_path)
    coord = _coordinator([a], include_self=True)
    runner = BatchRunner(mod, mod.config, coordinator=coord)
    res = runner.run(BatchRequest(dir=str(root), workers=2), tmp_path / "b")

    assert res.done == 4
    assert res.meta["lanes"] == ["http://node-a:8000", "local", "local"]


def test_standalone_role_ignores_nodes(tmp_path):
    """role=standalone 时即便配了 nodes 也不该往外发 / standalone never dispatches."""
    from agentic_ocr.core.config import ClusterConfig
    root = _tree(tmp_path / "in", n=2, nested=0)
    a = FakeNode("http://node-a:8000")
    mod = _module(tmp_path)
    coord = ClusterCoordinator(ClusterConfig(role="standalone", nodes=[a.base_url]))
    res = BatchRunner(mod, mod.config, coordinator=coord).run(
        BatchRequest(dir=str(root)), tmp_path / "b")

    assert a.uploaded == []
    assert all(r.node == "local" for r in res.results)
