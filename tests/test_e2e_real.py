"""真实数据 E2E / real-data end-to-end —— 默认跳过，需显式开启（会加载真模型、很慢）。

数据源（K12 项目的样本，**不在本仓库**，缺失时自动 skip）：
  dummy data : ../K-12-edu-multiagent-app/samples/papers            （合成试卷 PDF，含文本层）
  real  data : ../K-12-edu-multiagent-app/samples/scan_document_01  （真实扫描件 png/pdf）

运行 / run:
    # 主链路（PP-OCRv6 + OpenVINO）批量跑真实扫描件
    RUN_BATCH_E2E=1 \
      C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_e2e_real.py -m live -v -s

    # 额外验证级联真的会切到备用后端 MinerU（更慢：MinerU pipeline 约 29s/页）
    MINERU_DEVICE_MODE=xpu RUN_CASCADE_E2E=1 ... -k cascade
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from agentic_ocr import Config, OCRModule
from agentic_ocr.core.types import BatchRequest

_K12 = Path(__file__).resolve().parents[2] / "K-12-edu-multiagent-app" / "samples"
DUMMY_DIR = _K12 / "papers"
REAL_DIR = _K12 / "scan_document_01" / "img"

pytestmark = pytest.mark.live


def _cfg(tmp_path, **over) -> Config:
    """默认组合：主 ppocr（快）+ 备用 mineru（慢但带版面/表格）；回退默认关，按用例打开。"""
    cfg = Config(backend="ppocr", output_dir=str(tmp_path / "out"))
    cfg.mineru = {"mineru_backend": "pipeline", "lang": "ch"}
    cfg.fallback.backend = "mineru"
    cfg.fallback.enabled = False
    cfg.parallel.workers = 1        # 单卡：并发推理没有收益，反而抢显存
    cfg.parallel.batch_size = 3
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _pick(folder: Path, n: int) -> list[str]:
    files = sorted(folder.glob("*.png")) or sorted(folder.glob("*.pdf"))
    return [str(f) for f in files[:n]]


@pytest.mark.skipif(os.environ.get("RUN_BATCH_E2E") != "1",
                    reason="需真实模型；设 RUN_BATCH_E2E=1 打开")
@pytest.mark.skipif(not REAL_DIR.exists(), reason=f"缺真实扫描件样本 / missing {REAL_DIR}")
def test_real_scan_batch(tmp_path):
    """真实扫描件批量：全部产出 md/html/json，且抽到真实中文内容。"""
    paths = _pick(REAL_DIR, 3)
    assert paths, f"{REAL_DIR} 里没有图片"

    mod = OCRModule(_cfg(tmp_path))
    res = mod.batch_runner().run(BatchRequest(paths=paths), tmp_path / "batch",
                                 job_id="e2e")

    print(f"\n[e2e] {res.done} ok / {res.failed} failed in {res.elapsed_s}s")
    for r in res.results:
        q = r.result.quality if r.result else None
        print(f"  {r.source:20} {r.status:6} "
              f"quality={q.verdict.value if q else '-'}({q.score if q else '-'}) "
              f"{r.elapsed_s:.1f}s  issues={q.issues[:2] if q else []}")

    assert res.failed == 0, [r.error for r in res.results]
    for r in res.results:
        assert Path(r.files["md"]).exists()
        assert Path(r.files["html"]).exists()
        assert Path(r.files["json"]).exists()
        # 真实试卷应抽到可观的中文内容，而不是空白
        text = r.result.markdown
        assert len(text) > 200, f"{r.source} 抽到的文本太少 / too little text: {len(text)}"
        assert any("\u4e00" <= ch <= "\u9fff" for ch in text), "应含中文 / expect CJK"
        assert r.result.pages[0].backend_used == "ppocr"
    assert Path(res.files["index"]).exists()


@pytest.mark.skipif(os.environ.get("RUN_BATCH_E2E") != "1",
                    reason="需真实模型；设 RUN_BATCH_E2E=1 打开")
@pytest.mark.skipif(not DUMMY_DIR.exists(), reason=f"缺合成样本 / missing {DUMMY_DIR}")
def test_dummy_dataset_batch(tmp_path):
    """合成试卷 PDF（含文本层）批量 —— 验证多页 PDF 的分页/并发/导出链路。"""
    paths = _pick(DUMMY_DIR, 2)
    mod = OCRModule(_cfg(tmp_path))
    res = mod.batch_runner().run(BatchRequest(paths=paths, workers=2),
                                 tmp_path / "batch")
    assert res.failed == 0, [r.error for r in res.results]
    assert all(len(r.result.pages) >= 1 for r in res.results)


@pytest.mark.skipif(os.environ.get("RUN_PPOCR_E2E") != "1",
                    reason="需 PP-OCRv6 ONNX 权重；设 RUN_PPOCR_E2E=1 打开")
@pytest.mark.skipif(not REAL_DIR.exists(), reason=f"缺真实扫描件样本 / missing {REAL_DIR}")
def test_ppocr_openvino_real_page(tmp_path):
    """PP-OCRv6 + OpenVINO：真实中文页应抽到可观文本，且跑在 GPU（失败会回退 CPU）。"""
    mod = OCRModule(_cfg(tmp_path))     # ppocr 已是默认主后端 / ppocr is the default
    paths = _pick(REAL_DIR, 2)

    t0 = time.perf_counter()
    first = mod.process(paths[0], out_dir=str(tmp_path / "p1"))
    warm0 = time.perf_counter()
    second = mod.process(paths[1], out_dir=str(tmp_path / "p2"))
    print(f"\n[ppocr] device={mod.backend.device} "
          f"first={warm0 - t0:.1f}s warm={time.perf_counter() - warm0:.1f}s "
          f"blocks={len(first.pages[0].blocks)} chars={len(first.markdown)} "
          f"quality={first.quality.verdict.value}({first.quality.score})")

    for res in (first, second):
        assert len(res.markdown) > 200, f"文本太少 / too little text: {len(res.markdown)}"
        assert any("一" <= ch <= "鿿" for ch in res.markdown), "应含中文 / expect CJK"
        assert res.pages[0].blocks and res.pages[0].blocks[0].bbox is not None
        # 行级置信度必须回填 —— 质检规则会用它
        assert res.pages[0].blocks[0].confidence is not None


@pytest.mark.skipif(os.environ.get("RUN_CASCADE_E2E") != "1",
                    reason="需 ppocr+mineru 两套权重；设 RUN_CASCADE_E2E=1 打开（很慢）")
@pytest.mark.skipif(not REAL_DIR.exists(), reason=f"缺真实扫描件样本 / missing {REAL_DIR}")
def test_real_cascade_switches_backend(tmp_path):
    """把质检阈值拉到最高，强制每页都判 poor -> 必须看到备用后端真的接管了页。

    这是"级联真的会切后端"的证据，不是靠 mock。阈值 101 = 无论多好都判不合格。
    """
    cfg = _cfg(tmp_path)
    cfg.quality.threshold = 101              # 强制 poor
    cfg.fallback.enabled = True
    cfg.fallback.max_pages_ratio = 1.0
    cfg.parallel.batch_size = 1

    mod = OCRModule(cfg)
    res = mod.process(_pick(REAL_DIR, 1)[0], out_dir=str(tmp_path / "one"))

    print(f"\n[cascade] elapsed={res.elapsed_s}s "
          f"fallback_pages={res.meta.get('fallback_pages')} "
          f"backend_used={[p.backend_used for p in res.pages]}")
    assert res.meta.get("fallback_pages"), "应至少有一页被备用后端接管 / expect a takeover"
    assert res.pages[0].backend_used == cfg.fallback.backend
