"""启发式质检 / heuristic quality scoring —— 纯规则、零依赖、毫秒级，**唯一判官**。

为什么不用 LLM 判官：实测轻量 LLM（Qwen3-0.6B / Qwen2.5-1.5B）对「乱码、形近字」**没有判别力**
（一律给 90–95 分），要到 ~4B 才可用；而 4B 的体量与耗时抵消了走轻量 CV 路线的意义 ——
质量真不够时本来就有备用后端兜底。
Measured: sub-2B judges cannot discriminate OCR garbage; rules + a backup backend is the better trade.

规则覆盖（**只报能确定的**，宁可漏报不误报）:
  ① 空白 / 内容相对页面面积过稀疏（漏识别）
  ② 替换符·私用区·未分配码位（真乱码）
  ③ **Unicode 部首/笔画块字符**——正常文本里绝不出现，是切分错误的铁证
  ④ **易混拉丁字母紧邻数字**（l8 / =O / x=-l）——数字被认成字母的典型
  ⑤ **以中文为主的行里混入小写拉丁串**（"一元二次方 hcheng"）——拼音乱入
  ⑥ 控制字符 / 退化重复 / 整行复读
  ⑦ 后端置信度（有才用）

抓不到的（诚实声明）：汉字被拆成偏旁但拆出来的仍是常用字（「的」→「白勺」、「结」→「纟吉」）——
这类需要语言模型或词频表才能判，规则层不做，交给备用后端与人工核对。
Not detected by rules: radical-split into valid common chars; that needs an LM.
"""
from __future__ import annotations

import re
import unicodedata

# OCR 失败的典型残留：替换符、空白方框、私用区、以及非换行/制表的控制字符。
_GARBAGE_CHARS = set("�￼")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# 连续重复：模型退化时常见（同一字符或同一行刷屏）/ degeneration signature
_REPEAT_CHAR_RE = re.compile(r"(.)\1{29,}")

# Unicode 部首补充 / 康熙部首 / CJK 笔画：正常中文文本里不会出现，出现即切分错误。
# CJK Radicals Supplement, Kangxi Radicals, CJK Strokes — never in normal prose.
_RADICAL_RE = re.compile(r"[⺀-⻿⼀-⿟㇀-㇯]")

# 易混字母紧邻数字：l8 / 6l / =O —— 只保留 1↔l、0↔O 这两组**最经典**的误认。
# 刻意不含 I/S/Z/B：B12、S1、Z2 这类合法标号会被误伤，宁可漏报。
# Only the classic 1<->l and 0<->O confusions; broader sets false-positive on labels.
_CONFUSABLE_DIGIT_RE = re.compile(r"(?:[lO]\d|\d[lO])")
# 命中所在的"词"：用来判断它是不是化学式 / the alphanumeric token containing a hit
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
# 化学式形态：可选配平系数 + 连续的「大写[+可选小写][+可选数字]」单元。
# 如 CuSO4 / H2O / N2O4 / CaCO3 / 2N2O4 / 4H2O（方程式里带系数很常见）。
# 化学卷里 O 紧邻数字是**合法记法**，不能当成 0 被认成 O（实测在真实化学卷上大面积误伤）。
# Chemical formulas (with optional balancing coefficient) legitimately put O next to digits.
_CHEM_RE = re.compile(r"^\d*(?:[A-Z][a-z]?\d*)+$")
# 连续方框类字符（4 个以上才算，中文填空题偶尔真的用 □）
_BOX_RUN_RE = re.compile(r"[口囗〼▢□■]{4,}")

_CJK_RE = re.compile(r"[一-鿿]")
_LOWER_RUN_RE = re.compile(r"(?<![A-Za-z\\])[a-z]{4,}(?![A-Za-z])")

# 判"拉丁乱入"之前要先剥掉的**合法**非中文片段 —— 否则 LaTeX 公式(\frac,\mathrm)、
# HTML 表格(<td rowspan=1>)、图片链接(![](images/809a9b3f…jpg)) 会被大面积误判。
# 这些片段在真实 OCR 产物里非常常见（MinerU 输出的表格就是 HTML、公式就是 LaTeX）。
# Strip legitimate non-CJK constructs before the Latin-intrusion check.
_MARKUP_RES = (
    re.compile(r"!?\[[^\]]*\]\([^)]*\)"),      # markdown 图片/链接
    re.compile(r"<[^>]{1,200}>"),               # HTML 标签（表格等）
    re.compile(r"\$\$?.*?\$\$?", re.S),         # $...$ / $$...$$ 行内与行间公式
    re.compile(r"\\[A-Za-z]+"),                 # LaTeX 命令 \frac \mathrm \begin
    re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+"),   # URL
    re.compile(r"[\w.-]+@[\w.-]+"),             # email
    re.compile(r"`[^`]*`"),                     # 行内代码
)


def _strip_markup(text: str) -> str:
    """剥掉 markdown/HTML/LaTeX/URL 片段，只留"本该是自然语言"的部分。"""
    for rx in _MARKUP_RES:
        text = rx.sub(" ", text)
    return text

# 每百万像素的期望字符数下限。200dpi A4 ≈ 3.9MP，正常试卷 250–500 字/MP。
_MIN_CHARS_PER_MP = 40.0


def _is_garbage(ch: str) -> bool:
    if ch in _GARBAGE_CHARS:
        return True
    cat = unicodedata.category(ch)
    # Co=私用区, Cn=未分配, Cs=代理对 —— 正常文本里不该出现
    return cat in {"Co", "Cn", "Cs"}


# 中文文本里正常会出现的拉丁词，别当乱入 / legit Latin tokens inside Chinese text
_COMMON_LATIN = {
    "http", "https", "www", "com", "cn", "org", "net", "pdf", "html",
    "abcd", "true", "false", "null", "none", "sin", "cos", "tan", "log",
    "text", "left", "right", "times", "quad", "circ", "cdot",   # 常见 LaTeX 残留
}


def _confusable_hits(text: str) -> list[str]:
    """找「易混字母紧邻数字」，但**跳过化学式**（CuSO4 / H2O / N2O4 里的 O 是合法的）。

    判据：命中所在的字母数字 token 若整体符合化学式形态就豁免。真乱码如 `Na2lO3`、`CalO1`
    不符合该形态（中间混了孤立小写字母），仍会被抓到 —— 实测在真实化学卷上区分正确。
    Skips hits inside chemical-formula-shaped tokens; genuinely garbled tokens still hit.
    """
    hits: list[str] = []
    for tok in _TOKEN_RE.finditer(text):
        word = tok.group(0)
        found = _CONFUSABLE_DIGIT_RE.findall(word)
        if not found or _CHEM_RE.match(word):
            continue
        hits.extend(found)
    return hits


def _pinyin_intrusion(text: str) -> list[str]:
    """在**以中文为主的行**里找小写拉丁串 —— 拼音/误识别乱入。

    两道防误伤：
    ① 先 :func:`_strip_markup` 剥掉 LaTeX/HTML/图片链接/URL（真实 OCR 产物里这些到处都是）；
    ② 只在中文占比 >= 50% 的行上判，所以英语试卷（整行拉丁）不会被误伤。
    Latin runs are only flagged inside predominantly-CJK lines, after markup is stripped.
    """
    hits: list[str] = []
    for line in _strip_markup(text).splitlines():
        line = line.strip()
        if len(line) < 8:
            continue
        cjk = len(_CJK_RE.findall(line))
        if cjk / len(line) < 0.5:            # 不是中文行 -> 跳过（英语卷/公式行）
            continue
        for m in _LOWER_RUN_RE.finditer(line):
            word = m.group(0)
            if word in _COMMON_LATIN:
                continue
            hits.append(word)
    return hits


def score_text(text: str, *, width: int = 0, height: int = 0,
               confidence: float | None = None) -> tuple[int, list[str]]:
    """给一段 OCR 文本打分 / score one OCR text. 返回 (0-100, 问题列表)。永不抛异常。"""
    issues: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return 0, ["无任何文本输出 / no text extracted"]

    score = 100.0
    n = len(stripped)

    # ① 内容稀疏：相对页面面积字数过少 -> 大概率漏识别 / sparse output vs page area
    if width > 0 and height > 0:
        mp = (width * height) / 1_000_000.0
        if mp > 0.05:                                  # 太小的图不做密度判断
            density = n / mp
            if density < _MIN_CHARS_PER_MP:
                ratio = density / _MIN_CHARS_PER_MP
                score -= 55.0 * (1.0 - ratio)
                issues.append(
                    f"文本过于稀疏 / very sparse text: {density:.0f} chars/MP "
                    f"(期望 / expected >= {_MIN_CHARS_PER_MP:.0f})")

    # ② 乱码率 / garbage ratio
    garbage = sum(1 for ch in stripped if _is_garbage(ch))
    g_ratio = garbage / n
    if g_ratio > 0.005:
        score -= min(50.0, g_ratio * 600.0)
        issues.append(f"疑似乱码字符占比 / garbage chars: {g_ratio:.1%} ({garbage})")

    # ③ 部首/笔画块字符 —— 铁证级信号，重扣 / radical-block chars: near-certain OCR damage
    radicals = _RADICAL_RE.findall(stripped)
    if radicals:
        score -= min(45.0, 12.0 + len(radicals) * 4.0)
        issues.append(f"出现部首/笔画字符（切分错误）/ radical-block chars: "
                      f"{''.join(dict.fromkeys(radicals))[:10]} ({len(radicals)})")

    # ④ 易混字母紧邻数字：l8 / =O / 6l（化学式 CuSO4/H2O 已豁免）
    confusables = _confusable_hits(stripped)
    if confusables:
        score -= min(30.0, 8.0 + len(confusables) * 5.0)
        issues.append(f"数字疑被误认为形近字母 / digit-letter confusion: "
                      f"{sorted(set(confusables))[:6]} ({len(confusables)})")

    # ⑤ 中文行里的拉丁串乱入（拼音/误识别）
    pinyin = _pinyin_intrusion(stripped)
    if pinyin:
        score -= min(30.0, 10.0 + len(pinyin) * 6.0)
        issues.append(f"中文行中混入拉丁串 / Latin intrusion in CJK lines: "
                      f"{sorted(set(pinyin))[:5]}")

    # ⑥ 连续方框 / box runs
    boxes = _BOX_RUN_RE.findall(stripped)
    if boxes:
        score -= min(20.0, len(boxes) * 8.0)
        issues.append(f"连续方框字符 / box-char runs: {len(boxes)}")

    # ⑦ 控制字符 / stray control chars
    ctrl = len(_CONTROL_RE.findall(stripped))
    if ctrl:
        score -= min(15.0, ctrl * 1.5)
        issues.append(f"含控制字符 / control chars: {ctrl}")

    # ⑧ 退化重复 / degenerate repetition
    m = _REPEAT_CHAR_RE.search(stripped)
    if m:
        score -= 30.0
        issues.append(f"字符异常重复 / repeated char run: {m.group(1)!r}")
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 6:
        uniq = len(set(lines))
        if uniq / len(lines) < 0.35:
            score -= 25.0
            issues.append(f"行内容高度重复 / duplicated lines: {uniq}/{len(lines)} unique")

    # ⑨ 后端置信度（有才用）/ backend confidence when available
    if confidence is not None and confidence < 0.6:
        score -= (0.6 - confidence) * 100.0
        issues.append(f"后端置信度偏低 / low confidence: {confidence:.2f}")

    return int(max(0.0, min(100.0, round(score)))), issues


def score_page(page) -> tuple[int, list[str]]:
    """给一页 PageResult 打分 / score a PageResult（鸭子类型，便于测试注入）。"""
    confs = [b.confidence for b in getattr(page, "blocks", []) or []
             if getattr(b, "confidence", None) is not None]
    conf = sum(confs) / len(confs) if confs else None
    return score_text(
        getattr(page, "markdown", "") or "",
        width=getattr(page, "width", 0) or 0,
        height=getattr(page, "height", 0) or 0,
        confidence=conf,
    )
