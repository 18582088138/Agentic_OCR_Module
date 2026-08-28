"""质检离线测试 / quality-gate offline tests —— 规则打分 + LLM 输出解析 + 降级路径。

零模型、零网络（LLM 用假 pipeline 注入）。真实 Qwen3-0.6B 的用例见文件末尾，
默认 skip，用 `RUN_JUDGE_LIVE=1 pytest tests/test_quality.py -m live` 打开。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_quality.py -q
"""
from __future__ import annotations

import os

import pytest

from agentic_ocr.core.config import QualityConfig
from agentic_ocr.core.types import PageResult, Verdict
from agentic_ocr.quality import QualityJudge
from agentic_ocr.quality import heuristic
from agentic_ocr.quality.llm_judge import parse_verdict

def _good_text(n: int = 20) -> str:
    """造一份「看起来正常」的中文试卷文本 / a healthy-looking OCR text.

    刻意让每行都不同 —— 直接把同一段复制 N 遍会命中「行内容高度重复」规则（那正是规则
    该做的事），用它当"好文本"基准会误判成规则有 bug。
    """
    head = "一、选择题（每题3分，共30分）\n"
    body = "".join(
        f"{i}. 计算 ({i} + {i * 2}) × {i % 7 + 2} 的结果是（  ）\n"
        f"A. {i * 3}   B. {i * 5 + 1}   C. {i * 2 - 3}   D. 以上都不对\n"
        for i in range(1, n + 1))
    tail = "".join(
        f"{n + i}. 若 x + {i} = {i * 3}，则 x = ____，此时 x² 的值为 ____。\n"
        for i in range(1, 6))
    return head + body + "二、填空题（每题4分，共20分）\n" + tail


GOOD = _good_text()


def _page(md: str, w: int = 1654, h: int = 2339) -> PageResult:
    return PageResult(index=0, width=w, height=h, markdown=md)


# ------------------------------------------------------------------ 规则打分
def test_heuristic_good_text_scores_high():
    score, issues = heuristic.score_page(_page(GOOD))
    assert score >= 85, (score, issues)


def test_heuristic_empty_is_zero():
    score, issues = heuristic.score_page(_page("   \n  "))
    assert score == 0 and issues


def test_heuristic_sparse_text_penalised():
    """整页 A4 只抽到十几个字 -> 判稀疏（大概率漏识别）。"""
    score, issues = heuristic.score_page(_page("第1题 答案"))
    assert score < 60
    assert any("稀疏" in i or "sparse" in i for i in issues)


def test_heuristic_garbage_penalised():
    dirty = GOOD[:400] + "\ufffd" * 60 + "□□□□□□□□□□"
    score, issues = heuristic.score_text(dirty, width=800, height=600)
    assert any("乱码" in i or "garbage" in i for i in issues)
    assert score < 100


def test_heuristic_repetition_penalised():
    score, issues = heuristic.score_text("题" * 200, width=800, height=600)
    assert score < 80
    assert any("重复" in i or "repeat" in i for i in issues)


def test_heuristic_duplicated_lines_penalised():
    text = "\n".join(["同一行内容"] * 20)
    score, issues = heuristic.score_text(text, width=800, height=600)
    assert any("重复" in i for i in issues)
    assert score < 90


def test_heuristic_never_raises_on_weird_input():
    # 控制字符 + 代理对残留 + 超长单词，不能炸
    score, _ = heuristic.score_text("\x01\x02abc" + "x" * 5000, width=100, height=100)
    assert 0 <= score <= 100


# ------------------------------------------------- OCR 专用信号（规则是默认判官）
def test_radical_block_chars_are_strong_signal():
    """部首/笔画块字符在正常文本里绝不出现 -> 切分错误的铁证。"""
    score, issues = heuristic.score_text(
        "姓名：张三  班⺖及：初二(3)⼄王  分⺊数：", width=800, height=600)
    assert any("部首" in i or "radical" in i for i in issues), issues
    assert score < 85


def test_digit_letter_confusion_detected():
    """l8 / =O / x=-l —— 数字被认成形近字母。"""
    score, issues = heuristic.score_text(
        "1. 计算 (3 + 6) x 2 的结果是（  ）\nA. l8  B. l6  C. l2  D. x=-l",
        width=800, height=600)
    assert any("形近字母" in i or "confusion" in i for i in issues), issues
    assert score < 90


def test_pinyin_intrusion_in_chinese_line():
    score, issues = heuristic.score_text(
        "一元二次方 hcheng x的解是多少呢请作答", width=800, height=600)
    assert any("拉丁串" in i or "Latin" in i for i in issues), issues


def test_latex_and_html_in_cjk_lines_are_not_intrusion():
    """真实回归：MinerU 产物里的 LaTeX 公式与 HTML 表格曾被误判成"拼音乱入"。

    实测样本 page_003.png 因为 `\\frac` / `\\mathrm` 被扣到 78 分 —— 这些是**合法**的
    公式命令。同理 MinerU 的表格是 HTML、插图是 markdown 图片链接（文件名是长 hex 串）。
    Regression: LaTeX/HTML/image-link tokens are legitimate, not garbled OCR.
    """
    text = (
        "溶解度随温度变化如下：\n"
        "<table><tr><td rowspan=1 colspan=1>温度/℃</td><td>0</td><td>20</td></tr></table>\n"
        "由图可知，该物质的溶解度为 $\\frac{m}{100\\mathrm{g}}$ 克，请写出计算过程。\n"
        "![](images/809a9b3fc4ab4b55854288220464dfe2b3e58784975b65d63c7ab6d8aa1b552c.jpg)\n"
        "上图所示装置中，气体的体积可用 \\mathrm{V} 表示，请回答下列问题并说明理由。\n"
        "详细资料参见 https://example.edu.cn/chemistry/solubility 页面上的说明文字。\n")
    score, issues = heuristic.score_text(text, width=1224, height=1584)
    assert not any("拉丁串" in i or "Latin" in i for i in issues), issues
    assert score >= 90, (score, issues)


def test_letter_digit_labels_are_not_confusion():
    """B12、S1、Z2 这类合法标号不该被当成"数字认成字母"（曾因字母集太宽误伤）。"""
    text = ("请回答：维生素 B12 的作用是什么？实验编号 S1 与 Z2 的对照组结果如下，"
            "参照 B1 组的数据完成表格并写出结论。")
    _, issues = heuristic.score_text(text, width=800, height=600)
    assert not any("形近字母" in i or "confusion" in i for i in issues), issues


def test_chemical_formulas_are_exempt():
    """真实回归：化学卷里 O 紧邻数字是**合法记法**，不是 0 被认成 O。

    实测 PP-OCRv6 在真实化学卷上被误判到 70 分，全因 CuSO4 / H2O / 2N2O4 这类正常内容。
    Chemical formulas legitimately place O next to digits; must not be flagged.
    """
    clean = ("写出反应的化学方程式：CuSO4 + 2NaOH = Cu(OH)2↓ + Na2SO4，并说明现象。"
             "已知 H2O 与 2N2O4 的关系，计算 4H2O 中 CaCO3 的质量分数并写出过程。")
    score, issues = heuristic.score_text(clean, width=800, height=600)
    assert not any("形近字母" in i for i in issues), issues
    assert score >= 90, (score, issues)


def test_garbled_chemistry_still_flagged():
    """但真乱码的化学式必须照抓：Na2lO3 / CalO1 不符合化学式形态（混了孤立小写字母）。"""
    garbled = ("写出发热包加水后有碳酸钠参与反应的化学方程式"
               "Na2lO3+(alon)2=CalO1↓2NaoH，请把过程写清楚")
    score, issues = heuristic.score_text(garbled, width=800, height=600)
    assert any("形近字母" in i for i in issues), issues
    assert score < 90


def test_english_paper_is_not_flagged_as_intrusion():
    """英语试卷整行拉丁 —— 绝不能被当成"拼音乱入"误伤。"""
    english = "I. Choose the best answer for each question below.\n" + "".join(
        f"{i}. Student number {i} usually goes to school by bicycle "
        f"and arrives before {i + 6} o'clock every weekday morning.\n"
        for i in range(1, 13))
    score, issues = heuristic.score_text(english, width=1654, height=2339)
    assert not any("拉丁串" in i or "Latin" in i for i in issues), issues
    assert score >= 85, (score, issues)


def test_box_runs_detected():
    score, issues = heuristic.score_text(
        "第一题答案是 口口口口口口 请核对内容", width=800, height=600)
    assert any("方框" in i or "box" in i for i in issues), issues


def test_normal_chinese_with_few_boxes_not_flagged():
    """中文填空偶尔真用 □ —— 少量不该判问题。"""
    _, issues = heuristic.score_text(
        "在括号内填入 □ 或 △ 表示对错，然后完成后面的计算题目并写出过程。",
        width=800, height=600)
    assert not any("方框" in i for i in issues), issues


# -------------------------------------------------------- LLM 输出解析（关键）
@pytest.mark.parametrize("raw, score", [
    ('{"score": 88, "issues": []}', 88),
    ('```json\n{"score": 42, "issues": ["缺行"]}\n```', 42),
    ('<think>\n琢磨一下…\n</think>\n\n{"score": 70, "issues": ["错别字"]}', 70),
    ('<think>\n\n</think>\n\n```json\n{"score": 95, "issues": []}\n```', 95),
    ('好的，结果是：{"score": 55, "issues": ["截断"]} 希望有帮助', 55),
    ('{"score": "77", "issues": "单条问题"}', 77),          # 字符串分数 + 单条 issue
])
def test_parse_verdict_variants(raw, score):
    got, issues = parse_verdict(raw)
    assert got == score
    assert isinstance(issues, list)


def test_parse_verdict_clamps_out_of_range():
    assert parse_verdict('{"score": 250}')[0] == 100
    assert parse_verdict('{"score": -13}')[0] == 0


@pytest.mark.parametrize("raw", ["", "完全不是 JSON", "{'score': 不是数字}", "{}"])
def test_parse_verdict_rejects_garbage(raw):
    with pytest.raises(ValueError):
        parse_verdict(raw)


# ------------------------------------------------------------------ 门面行为
def test_judge_none_is_always_good():
    j = QualityJudge(QualityConfig(judge="none"))
    rep = j.judge(_page(""))
    assert rep.verdict == Verdict.good and rep.judge == "none"


def test_judge_disabled_is_always_good():
    j = QualityJudge(QualityConfig(enabled=False, judge="llm"))
    assert j.judge(_page("")).verdict == Verdict.good


def test_judge_heuristic_marks_poor():
    j = QualityJudge(QualityConfig(judge="heuristic", threshold=70))
    rep = j.judge(_page("只有几个字"))
    assert rep.verdict == Verdict.poor and rep.judge == "heuristic"


def test_judge_prefilter_skips_llm_on_obvious_cases(monkeypatch):
    """明显好 / 明显烂的页不该花 LLM 的钱 / clear-cut pages must not call the LLM."""
    calls = []

    class _Boom:
        def score(self, text):        # 被调到就说明预筛没生效
            calls.append(text)
            raise AssertionError("LLM 不该被调用 / LLM must not be called")

    j = QualityJudge(QualityConfig(judge="llm", prefilter_high=90, prefilter_low=35))
    monkeypatch.setattr(j, "_get_llm", lambda: _Boom())

    assert j.judge(_page(GOOD)).judge == "heuristic"      # 明显好
    assert j.judge(_page("")).judge == "heuristic"        # 明显烂
    assert calls == []


def test_judge_uses_llm_in_uncertain_band(monkeypatch):
    class _Fake:
        def score(self, text):
            return 41, ["模型说：有错字"]

    j = QualityJudge(QualityConfig(judge="llm", threshold=70,
                                   prefilter_high=101, prefilter_low=-1))
    monkeypatch.setattr(j, "_get_llm", lambda: _Fake())
    rep = j.judge(_page(GOOD[:600]))
    assert rep.judge == "llm" and rep.score == 41
    assert rep.verdict == Verdict.poor and "模型说：有错字" in rep.issues


def test_llm_can_only_lower_the_score(monkeypatch):
    """过于乐观的 LLM 不能盖住规则已经发现的问题（实测小模型就是这么乐观）。"""
    class _Optimist:
        def score(self, text):
            return 95, []                       # 睁眼说瞎话

    dirty = "姓名：张三  班⺖及：初二(3)⼄王  分⺊数：" * 3
    j = QualityJudge(QualityConfig(judge="llm", threshold=70,
                                   prefilter_high=101, prefilter_low=-1))
    monkeypatch.setattr(j, "_get_llm", lambda: _Optimist())

    rule_score, _ = heuristic.score_text(dirty, width=800, height=600)
    rep = j.judge(_page(dirty, w=800, h=600))
    assert rep.score == rule_score, "LLM 不该把规则分抬高 / LLM must not raise the score"
    assert rep.judge == "heuristic+llm"


def test_judge_degrades_when_llm_explodes(monkeypatch):
    """LLM 炸了必须降级到规则分，绝不能把异常抛给 OCR 主流程。"""
    class _Boom:
        def score(self, text):
            raise RuntimeError("device busy")

    j = QualityJudge(QualityConfig(judge="llm", prefilter_high=101, prefilter_low=-1))
    monkeypatch.setattr(j, "_get_llm", lambda: _Boom())
    rep = j.judge(_page(GOOD[:600]))
    assert rep.judge == "heuristic"
    assert any("LLM" in i for i in rep.issues)


def test_judge_without_model_path_falls_back():
    """没配 model_path 时不该崩，直接用规则分。"""
    j = QualityJudge(QualityConfig(judge="llm", prefilter_high=101, prefilter_low=-1))
    rep = j.judge(_page(GOOD[:600]))
    assert rep.judge == "heuristic"


def test_summarize_takes_worst_page():
    j = QualityJudge(QualityConfig(judge="heuristic", threshold=70))
    reps = [j.judge(_page(GOOD)), j.judge(_page("字")), j.judge(_page(GOOD))]
    s = QualityJudge.summarize(reps)
    assert s is not None and s.verdict == Verdict.poor
    assert any("页质量不足" in i or "poor pages" in i for i in s.issues)


def test_summarize_empty_is_none():
    assert QualityJudge.summarize([]) is None


# ------------------------------------------------------------------ live 用例
@pytest.mark.live
@pytest.mark.skipif(os.environ.get("RUN_JUDGE_LIVE") != "1",
                    reason="需要真实 OpenVINO LLM 权重；设 RUN_JUDGE_LIVE=1 打开")
def test_live_openvino_judge():
    """真机判官能力校验（可选路径 `judge: llm`）。模型路径取自 configs/config.yaml。

    ⚠️ 实测结论（2026-08-25，本机 Intel GPU）：
        Qwen3-0.6B-int4  ：GOOD 90 / BAD 95   -> **无判别力**
        Qwen2.5-1.5B-fp16：全部 95            -> **无判别力**
        Qwen3-4B-int8    ：GOOD 100/95, BAD 65/80/20，并能指出具体错处 -> 可用
    所以默认判官是规则（heuristic），本用例只在你把 model_path 换成 ~4B 时才有意义。
    """
    from agentic_ocr.core.config import load_config
    from agentic_ocr.quality.llm_judge import OpenVinoJudge

    cfg = load_config().quality
    judge = OpenVinoJudge(model_path=cfg.llm.model_path, device=cfg.llm.device,
                          max_new_tokens=cfg.llm.max_new_tokens, max_chars=cfg.max_chars)
    good_score, _ = judge.score(GOOD[:800])
    bad_score, bad_issues = judge.score(
        "女生名：张三  班纟及：初二(3)王圧  分娄攵：  一元二次方 hcheng x2+2x+l=O")
    print(f"\n[live] model={cfg.llm.model_path}\n"
          f"[live] good={good_score} bad={bad_score} issues={bad_issues}")
    assert good_score >= 60, "干净文本不该被判差 / clean text must not be flagged"
    assert bad_score < good_score, (
        f"该判官分不出乱码（good={good_score} bad={bad_score}）—— 说明模型太小，"
        f"换 ~4B 或改用默认的 judge: heuristic")
