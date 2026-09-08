"""HF-VLM 共用骨架的离线测试 / offline tests for the shared HF VLM skeleton.

`glmocr` 与 `paddleocr_vl` 的加载/生成路径抽到 `backends/_hf_vlm.py` 之前**一行测试都没有**
（真机 E2E 在 RUN_PADDLE_E2E 后面，glmocr 更是需要 tf>=5、与本环境版本互斥）。
这里用假 transformers 模块 + 假 processor/model 把那串逻辑跑通，零模型零网络。

运行 / run:
    C:/Users/test/miniforge3/envs/ov_env_py312/python.exe -m pytest tests/test_hf_vlm_base.py -q
"""
from __future__ import annotations

import sys
import types

import pytest
from PIL import Image

from agentic_ocr.core.config import Config
from agentic_ocr.core.types import PageResult


# --------------------------------------------------------------------- 假件
class _FakeTensorDict(dict):
    """模仿 processor 返回的 BatchEncoding：有 .to() 且能 pop 键。"""

    def to(self, _device):
        return self


class _FakeProcessor:
    def __init__(self, model_dir: str, **kw):
        self.model_dir = model_dir
        self.kwargs = kw
        self.calls: list[dict] = []
        self.image_processor = types.SimpleNamespace(min_pixels=256)

    def apply_chat_template(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        # input_ids 长度 3 -> generate 返回长度 5 -> trimmed 应只剩最后 2 个
        return _FakeTensorDict(input_ids=[[1, 2, 3]], token_type_ids=[[0, 0, 0]])

    def batch_decode(self, trimmed, **kw):
        self.decode_kwargs = kw
        self.decoded_input = trimmed
        return ["|".join(str(t) for t in trimmed[0])]


class _FakeModel:
    def __init__(self, model_dir: str, dtype=None, **kw):
        self.model_dir = model_dir
        self.dtype = dtype
        self.kwargs = kw
        self.device = "cpu"
        self.config = types.SimpleNamespace(use_cache=False)
        self.generation_config = types.SimpleNamespace(use_cache=False)
        self.gen_kwargs: dict = {}
        self.moved_to = None
        self.eval_called = False

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kw):
        self.gen_kwargs = kw
        assert "token_type_ids" not in kw, "token_type_ids 必须在 generate 前被剔除"
        return [[1, 2, 3, 41, 42]]          # prompt(3) + completion(2)


class _NoGrad:
    def __enter__(self): return None
    def __exit__(self, *a): return False


@pytest.fixture
def fake_hf(monkeypatch):
    """注入假 transformers / 假 torch，返回持有最后一次实例的记录器。"""
    seen: dict = {}

    def _mk_proc(model_dir, **kw):
        seen["proc"] = _FakeProcessor(model_dir, **kw)
        return seen["proc"]

    def _mk_model(model_dir, dtype=None, **kw):
        seen["model"] = _FakeModel(model_dir, dtype=dtype, **kw)
        return seen["model"]

    tf = types.ModuleType("transformers")
    tf.AutoProcessor = types.SimpleNamespace(from_pretrained=_mk_proc)
    tf.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=_mk_model)
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=_mk_model)
    # paddleocr_vl 的 shim 要 patch 这个子模块
    mu = types.ModuleType("transformers.masking_utils")
    mu.create_causal_mask = lambda *a, **k: None
    tf.masking_utils = mu

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    torch.no_grad = _NoGrad
    torch.xpu = types.SimpleNamespace(is_available=lambda: False)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", mu)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return seen


def _img():
    return Image.new("RGB", (120, 80), "white")


# ------------------------------------------------------------- 权重目录解析
def _glm(**opts):
    from agentic_ocr.backends.glmocr_backend import GlmOcrBackend
    return GlmOcrBackend(Config(backend="glmocr", device="cpu", glmocr=opts))


def test_model_path_wins_over_model_id(fake_hf):
    b = _glm(model_path="/weights/local", model_id="org/remote")
    b.load()
    assert fake_hf["model"].model_dir == "/weights/local"


def test_model_id_used_when_no_path(fake_hf):
    b = _glm(model_id="org/remote")
    b.load()
    assert fake_hf["model"].model_dir == "org/remote"


def test_falls_back_to_default_model_id(fake_hf):
    b = _glm()
    b.load()
    assert fake_hf["model"].model_dir == "zai-org/GLM-OCR"


def test_missing_weights_raises_clearly(fake_hf, monkeypatch):
    from agentic_ocr.backends.glmocr_backend import GlmOcrBackend
    monkeypatch.setattr(GlmOcrBackend, "default_model_id", "")
    with pytest.raises(RuntimeError, match="model_path"):
        GlmOcrBackend(Config(backend="glmocr", device="cpu")).load()


# --------------------------------------------------------------- dtype / 设备
def test_cpu_uses_fp32(fake_hf):
    b = _glm()
    b.load()
    assert fake_hf["model"].dtype == "fp32"
    assert fake_hf["model"].moved_to == "cpu" and fake_hf["model"].eval_called


def test_xpu_uses_bf16_not_fp16(fake_hf):
    """两个模型都按 bf16 验证过 —— 曾有个返回 fp16 的死函数在误导。"""
    b = _glm()
    b.config.device = "xpu"
    b.load()
    assert fake_hf["model"].dtype == "bf16"


# ------------------------------------------------------------------- generate
def test_generate_strips_prompt_tokens_and_drops_token_type_ids(fake_hf):
    b = _glm()
    b.load()
    out = b.generate(_img(), "Text Recognition:")
    # input_ids 长 3、generate 出长 5 -> 只应保留后 2 个
    assert out == "41|42", out
    assert fake_hf["model"].gen_kwargs["do_sample"] is False
    assert fake_hf["proc"].decode_kwargs["skip_special_tokens"] is True


def test_keep_special_tokens_flag(fake_hf):
    b = _glm()
    b.load()
    b.generate(_img(), "Spotting:", keep_special=True)
    assert fake_hf["proc"].decode_kwargs["skip_special_tokens"] is False


def test_images_kwargs_only_passed_when_given(fake_hf):
    b = _glm()
    b.load()
    b.generate(_img(), "p")
    assert "images_kwargs" not in fake_hf["proc"].calls[-1]
    b.generate(_img(), "p", images_kwargs={"size": {"longest_edge": 9}})
    assert fake_hf["proc"].calls[-1]["images_kwargs"]["size"]["longest_edge"] == 9


def test_glmocr_infer_image_returns_markdown_only(fake_hf):
    b = _glm()
    b.load()
    pr = b.infer_image(_img(), page_index=2)
    assert isinstance(pr, PageResult)
    assert pr.index == 2 and (pr.width, pr.height) == (120, 80)
    assert pr.markdown == "41|42"
    assert pr.blocks == [] and pr.rois == []      # GLM-OCR 无坐标


# ----------------------------------------------- 钩子（paddleocr_vl 的两个 shim）
def test_paddleocr_vl_hooks_run_in_order(fake_hf):
    """_pre_load 必须在 from_pretrained 之前、_post_load 之后强制 use_cache。"""
    from agentic_ocr.backends import paddleocr_vl_backend as mod

    order: list[str] = []
    orig_shim = mod._install_causal_mask_shim
    mod._install_causal_mask_shim = lambda: order.append("pre")
    try:
        b = mod.PaddleocrVlBackend(Config(backend="paddleocr_vl", device="cpu",
                                          paddleocr_vl={"model_path": "/w"}))
        b.load()
    finally:
        mod._install_causal_mask_shim = orig_shim

    assert order == ["pre"], "加载前钩子没被调用 / _pre_load must run"
    m = fake_hf["model"]
    assert m.config.use_cache is True, "shim 2 未生效：use_cache=False 会掉到 0.26 tok/s"
    assert m.generation_config.use_cache is True
    assert m.kwargs.get("trust_remote_code") is True
    assert b._min_pixels == 256 and b._spot_max_pixels > b._ocr_max_pixels


def test_paddleocr_vl_uses_causal_lm_auto_class(fake_hf):
    from agentic_ocr.backends.paddleocr_vl_backend import PaddleocrVlBackend
    assert PaddleocrVlBackend.auto_class == "AutoModelForCausalLM"
    b = PaddleocrVlBackend(Config(backend="paddleocr_vl", device="cpu",
                                  paddleocr_vl={"model_path": "/w", "tasks": ["md"]}))
    b.load()
    pr = b.infer_image(_img())
    assert pr.markdown == "41|42" and pr.blocks == []
    # 每次生成都必须带 use_cache=True
    assert fake_hf["model"].gen_kwargs["use_cache"] is True
