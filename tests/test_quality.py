"""质检离线测试 / quality-gate offline tests —— 规则打分 + 误伤防护 + 门面行为。

零模型、零网络、零 GPU：判官是纯规则，本文件跑完毫秒级。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_quality.py -q
"""
from __future__ import annotations

from agentic_ocr.core.config import QualityConfig
from agentic_ocr.core.types import PageResult, Verdict
from agentic_ocr.quality import QualityJudge
from agentic_ocr.quality import heuristic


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


# ------------------------------------------------------------------ 门面行为
def test_judge_disabled_is_always_good():
    """关掉质检 = 关掉级联：任何输入都判 good，绝不触发回退。"""
    j = QualityJudge(QualityConfig(enabled=False))
    rep = j.judge(_page(""))
    assert rep.verdict == Verdict.good and rep.judge == "none"


def test_judge_marks_poor_below_threshold():
    j = QualityJudge(QualityConfig(threshold=70))
    rep = j.judge(_page("只有几个字"))
    assert rep.verdict == Verdict.poor and rep.judge == "heuristic"


def test_judge_marks_good_above_threshold():
    j = QualityJudge(QualityConfig(threshold=70))
    rep = j.judge(_page(GOOD))
    assert rep.verdict == Verdict.good and rep.score >= 70


def test_judge_never_raises_when_rules_explode(monkeypatch):
    """规则层炸了也不能把异常抛给 OCR 主流程 —— 降级判 good 并记 issue。"""
    def _boom(_page):
        raise RuntimeError("rule bug")

    monkeypatch.setattr(heuristic, "score_page", _boom)
    rep = QualityJudge(QualityConfig()).judge(_page(GOOD))
    assert rep.verdict == Verdict.good and rep.judge == "none"
    assert any("质检异常" in i or "gate error" in i for i in rep.issues)


def test_summarize_takes_worst_page():
    j = QualityJudge(QualityConfig(threshold=70))
    reps = [j.judge(_page(GOOD)), j.judge(_page("字")), j.judge(_page(GOOD))]
    s = QualityJudge.summarize(reps)
    assert s is not None and s.verdict == Verdict.poor
    assert any("页质量不足" in i or "poor pages" in i for i in s.issues)


def test_summarize_empty_is_none():
    assert QualityJudge.summarize([]) is None
