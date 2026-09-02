"""级联离线测试 / cascade offline tests —— 主后端 -> 规则质检 -> 备用后端回退。

全部用假后端/假判官，零模型零网络。验证的是**编排语义**：谁跑了、谁接管了、上限是否生效、
出错时是否还能继续。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_cascade.py -q
"""
from __future__ import annotations

from PIL import Image

from agentic_ocr.core.config import Config
from agentic_ocr.core.types import PageResult, QualityReport, Verdict
from agentic_ocr.pipeline.cascade import CascadeRunner


class FakeBackend:
    """可控的假后端：记录被调用的页、可指定每页产出的文本。"""

    def __init__(self, name: str, text: str = "text", explode: bool = False):
        self.name = name
        self.text = text
        self.explode = explode
        self.seen: list[int] = []
        self.batches: list[int] = []          # 每次 infer_batch 的页数 / batch sizes

    def ensure_loaded(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def infer_image(self, image, page_index: int = 0) -> PageResult:
        if self.explode:
            raise RuntimeError(f"{self.name} boom")
        self.seen.append(page_index)
        w, h = image.size
        return PageResult(index=page_index, width=w, height=h,
                          markdown=f"{self.text} p{page_index}")

    def infer_batch(self, pages) -> list[PageResult]:
        self.batches.append(len(pages))
        return [self.infer_image(img, idx) for idx, img in pages]


class FixedJudge:
    """按页序给定结论的假判官 / scripted judge."""

    def __init__(self, verdicts: dict[int, str], default: str = "good"):
        self.verdicts = verdicts
        self.default = default
        self.calls: list[str] = []

    def judge(self, page) -> QualityReport:
        self.calls.append(page.markdown)
        # 回退后端产出的页一律判好（分更高），便于验证"取优"
        if page.markdown.startswith("backup"):
            return QualityReport(score=95, verdict=Verdict.good, judge="fake")
        v = self.verdicts.get(page.index, self.default)
        score = 95 if v == "good" else 20
        verdict = Verdict.good if v == "good" else Verdict.poor
        return QualityReport(score=score, verdict=verdict, judge="fake")


def _pages(n: int):
    return [(i, Image.new("RGB", (200, 300), "white")) for i in range(n)]


def _cfg(**kw) -> Config:
    cfg = Config(backend="dummy")
    cfg.fallback.enabled = kw.get("fallback", True)
    cfg.fallback.max_pages_ratio = kw.get("ratio", 0.5)
    cfg.fallback.unload_after = kw.get("unload_after", False)
    return cfg


# ------------------------------------------------------------------ 基本语义
def test_all_good_never_loads_backup():
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({}), fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(4))

    assert [r.backend_used for r in results] == ["cv"] * 4
    assert meta["fallback_pages"] == []
    assert backup.seen == [], "全部合格时不该加载/调用备用后端 / backup must stay untouched"


def test_poor_page_taken_over_by_backup():
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({1: "poor"}),
                           fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(4))

    assert meta["fallback_pages"] == [1]
    assert backup.seen == [1], "只该重跑质量不足的那一页 / only the poor page is re-run"
    assert results[1].backend_used == "backup"
    assert results[1].markdown.startswith("backup")
    assert [results[i].backend_used for i in (0, 2, 3)] == ["cv"] * 3


def test_fallback_disabled_keeps_cv_result():
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    runner = CascadeRunner(cv, _cfg(fallback=False), judge=FixedJudge({0: "poor"}),
                           fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(2))
    assert meta["fallback_pages"] == [] and backup.seen == []
    assert results[0].backend_used == "cv"


def test_max_pages_ratio_caps_fallback():
    """整份都很差时，只回退最差的一小部分，不把慢路径跑满。"""
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    judge = FixedJudge({i: "poor" for i in range(8)})
    runner = CascadeRunner(cv, _cfg(ratio=0.25), judge=judge, fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(8))

    assert len(backup.seen) == 2, backup.seen           # 8 * 0.25 = 2
    assert meta["fallback_capped"] == {"poor": 8, "cap": 2}
    assert len(meta["fallback_pages"]) == 2


def test_fallback_unavailable_degrades_gracefully():
    """回退后端加载不出来时，保留 CV 结果并记录原因，不能抛。"""
    cv = FakeBackend("cv")

    def _boom():
        raise ImportError("no paddle here")

    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({0: "poor"}), fallback_factory=_boom)
    results, meta = runner.run(_pages(2))
    assert meta["fallback_pages"] == []
    assert "fallback_skipped" in meta
    assert results[0].backend_used == "cv"


def test_fallback_inference_error_keeps_primary_page():
    """回退推理当场炸掉：保留该页 CV 结果，其余页照跑。"""
    cv = FakeBackend("cv")
    backup = FakeBackend("backup", text="backup", explode=True)
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({0: "poor", 2: "poor"}),
                           fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(4))
    assert meta["fallback_pages"] == []
    assert [r.backend_used for r in results] == ["cv"] * 4


def test_worse_fallback_result_is_rejected():
    """回退结果反而更差时保留 CV 的（比分取优）。"""
    cv = FakeBackend("cv")
    backup = FakeBackend("backup", text="worse")        # 不以 'backup' 开头 -> 判官按页序给分

    class _Judge(FixedJudge):
        def judge(self, page):
            self.calls.append(page.markdown)
            if page.markdown.startswith("worse"):
                return QualityReport(score=5, verdict=Verdict.poor, judge="fake")
            return QualityReport(score=20, verdict=Verdict.poor, judge="fake")

    # ratio=1.0：本例要验证"取优"，不要被回退页数上限干扰 / don't let the cap interfere
    runner = CascadeRunner(cv, _cfg(ratio=1.0), judge=_Judge({}), fallback_factory=lambda: backup)
    results, meta = runner.run(_pages(2))
    assert meta["fallback_pages"] == []
    assert meta["fallback_rejected"] == [0, 1]
    assert all(r.backend_used == "cv" for r in results)


# ------------------------------------------------------------------ 批与进度
def test_batch_size_groups_pages():
    cv = FakeBackend("cv")
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({}))
    runner.run(_pages(7), batch_size=3)
    assert cv.batches == [3, 3, 1], cv.batches


def test_progress_reports_pages_and_fallback():
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    events: list[tuple[str, int, int]] = []
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({1: "poor"}),
                           fallback_factory=lambda: backup)
    runner.run(_pages(3), on_progress=lambda s, d, t: events.append((s, d, t)))

    assert ("page", 3, 3) in events
    assert any(e[0] == "fallback" for e in events)


def test_progress_callback_errors_are_swallowed():
    cv = FakeBackend("cv")
    runner = CascadeRunner(cv, _cfg(), judge=FixedJudge({}))

    def _bad(stage, done, total):
        raise RuntimeError("UI exploded")

    results, _ = runner.run(_pages(2), on_progress=_bad)   # 不该抛
    assert len(results) == 2


def test_unload_after_releases_backup():
    cv, backup = FakeBackend("cv"), FakeBackend("backup", text="backup")
    runner = CascadeRunner(cv, _cfg(unload_after=True), judge=FixedJudge({0: "poor"}),
                           fallback_factory=lambda: backup)
    runner.run(_pages(2))
    assert runner._fallback is None, "unload_after=True 时应释放回退后端 / backup must be released"


def test_summarize_reports_worst_page():
    cv = FakeBackend("cv")
    runner = CascadeRunner(cv, _cfg(fallback=False), judge=FixedJudge({1: "poor"}))
    results, _ = runner.run(_pages(3))
    summary = runner.summarize(results)
    assert summary is not None and summary.verdict == Verdict.poor
