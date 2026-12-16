"""`train.fast_code_search`: the certified FP16 shortlist against the FP32 path (`nearest_codes`), on CPU.

On CPU the low-precision matmul is simulated (`FastSearch.native` False): inputs rounded to FP16 or BF16, the
products summed in FP32, the result rounded to the low type, which is what the tensor cores do. The codes
must equal the FP32 path's, except where the two codes' distances are a tie to FP32 rounding
(`fp32_path_error`); every such case is checked in float64.
"""

import json

import pytest
import torch

import ncm_train.lean_quant as lean_quant
from conftest import tokenizer_config
from ncm_train.lean_quant import (
    _SLACK,
    FastSearch,
    _low_precision_scores,
    fast_nearest_codes,
    fast_search_bounds,
    fast_search_in_range,
    fast_search_pass,
    fp32_path_error,
    lean_distances,
    nearest_codes,
)
from ncm_train.tokenizer_trainer import TokenizerTrainer

LOW_TYPES = [pytest.param(torch.float16, id="fp16"), pytest.param(torch.bfloat16, id="bf16")]


def assert_same_or_tie(flat, codebook, fast, exact):
    """Every code equals the FP32 path's, or the two are a tie to FP32 rounding. Returns the number of ties."""
    differ = torch.nonzero(fast != exact).squeeze(1)
    if differ.numel() == 0:
        return 0
    x = flat[differ].double()
    gap = ((x - codebook[fast[differ]].double()).square().sum(1)
           - (x - codebook[exact[differ]].double()).square().sum(1)).abs()
    squared_rows, squared_codes = torch.sum(flat[differ] ** 2, dim=1), torch.sum(codebook**2, dim=1)
    allowed = (fp32_path_error(squared_rows, squared_codes[fast[differ]], flat.shape[1], FastSearch())
               + fp32_path_error(squared_rows, squared_codes[exact[differ]], flat.shape[1], FastSearch()))
    assert bool((gap <= allowed.double()).all()), "a differing code that is not a rounding tie"
    return int(differ.numel())


@pytest.mark.parametrize("dtype", LOW_TYPES)
@pytest.mark.parametrize("rows, codes, dim, scale", [(3000, 64, 32, 1.0), (2048, 1024, 128, 1.0),
                                                     (1000, 256, 64, 1e-3), (500, 256, 64, 40.0)])
def test_random_data_gives_the_fp32_codes(dtype, rows, codes, dim, scale):
    generator = torch.Generator().manual_seed(rows + codes)
    flat = torch.randn(rows, dim, generator=generator) * scale
    codebook = torch.randn(codes, dim, generator=generator) * scale
    options = FastSearch(dtype=dtype)
    fast = fast_nearest_codes(flat, codebook, options)
    assert torch.equal(fast, nearest_codes(flat, codebook))
    assert fast.dtype == torch.int64 and fast.shape == (rows,)


@pytest.mark.parametrize("dtype", LOW_TYPES)
def test_codebooks_with_spread_norms(dtype):
    """Codes of very different lengths (the bound is per code): still the FP32 codes."""
    generator = torch.Generator().manual_seed(4)
    codebook = torch.randn(512, 64, generator=generator) * torch.rand(512, 1, generator=generator).mul(8).add(0.1)
    flat = codebook[torch.randint(0, 512, (2000,), generator=generator)] + 0.3 * torch.randn(2000, 64,
                                                                                             generator=generator)
    assert torch.equal(fast_nearest_codes(flat, codebook, FastSearch(dtype=dtype)), nearest_codes(flat, codebook))


@pytest.mark.parametrize("dtype", LOW_TYPES)
def test_two_way_near_ties_are_ties_to_rounding_only(dtype):
    """Rows halfway between two codes (plus a little noise): both codes are candidates, their FP32 distances
    decide; a code that differs from the FP32 path's must be a rounding tie."""
    generator = torch.Generator().manual_seed(5)
    codebook = torch.randn(64, 32, generator=generator)
    first = torch.randint(0, 64, (3000,), generator=generator)
    second = torch.randint(0, 64, (3000,), generator=generator)
    flat = 0.5 * (codebook[first] + codebook[second]) + 1e-6 * torch.randn(3000, 32, generator=generator)
    fast, exact = fast_nearest_codes(flat, codebook, FastSearch(dtype=dtype)), nearest_codes(flat, codebook)
    assert_same_or_tie(flat, codebook, fast, exact)
    assert int((fast == exact).sum()) > 2500


@pytest.mark.parametrize("dtype", LOW_TYPES)
def test_many_way_near_ties_take_the_fp32_path(dtype):
    """Rows almost equally far from 12 codes (more than the 8 candidates): the bound cannot settle them, so
    they are uncertain and get the FP32 path's distances: the FP32 codes, bit for bit."""
    generator = torch.Generator().manual_seed(6)
    centres = torch.randn(40, 32, generator=generator)
    directions = torch.nn.functional.normalize(torch.randn(40, 12, 32, generator=generator), dim=2)
    codebook = torch.cat([(centres[:, None, :] + directions).reshape(-1, 32),
                          torch.randn(32, 32, generator=generator) * 5])
    flat = centres + 1e-7 * torch.randn(40, 32, generator=generator)
    options = FastSearch(dtype=dtype)
    _, uncertain, in_range = fast_search_pass(flat, codebook, options)
    assert bool(in_range) and bool(uncertain.all())
    assert torch.equal(fast_nearest_codes(flat, codebook, options), nearest_codes(flat, codebook))


def test_uncertain_rows_are_recomputed_and_certain_rows_kept(monkeypatch):
    """A mix: the uncertain rows (at most the spare share) get `nearest_codes` on those rows only, the others
    keep the shortlist's code; with more uncertain rows than the spare share the whole level takes the FP32 path."""
    generator = torch.Generator().manual_seed(7)
    centres = torch.randn(8, 32, generator=generator)
    directions = torch.nn.functional.normalize(torch.randn(8, 12, 32, generator=generator), dim=2)
    codebook = torch.cat([(centres[:, None, :] + directions).reshape(-1, 32),
                          torch.randn(64, 32, generator=generator) * 3])
    plain = codebook[96:] + 0.1 * torch.randn(64, 32, generator=generator)  # certain rows
    flat = torch.cat([plain[:30], centres[:4], plain[30:], centres[4:]])
    calls = []
    original = lean_quant.nearest_codes
    monkeypatch.setattr(lean_quant, "nearest_codes", lambda x, e: calls.append(x.shape[0]) or original(x, e))
    fast = fast_nearest_codes(flat, codebook, FastSearch())
    assert calls == [8] and torch.equal(fast, original(flat, codebook))
    calls.clear()
    monkeypatch.setattr(lean_quant, "FAST_SEARCH_MIN_SPARE", 4)  # 8 uncertain rows > 4 spare rows
    monkeypatch.setattr(lean_quant, "FAST_SEARCH_SPARE_SHARE", 1000)
    fast = fast_nearest_codes(flat, codebook, FastSearch())
    assert calls == [72] and torch.equal(fast, original(flat, codebook))


def test_values_beyond_the_fp16_range_take_the_fp32_path():
    generator = torch.Generator().manual_seed(8)
    flat = torch.randn(300, 32, generator=generator) * 1e5
    codebook = torch.randn(64, 32, generator=generator) * 1e5
    _, _, in_range = fast_search_pass(flat, codebook, FastSearch())
    assert not bool(in_range)
    assert torch.equal(fast_nearest_codes(flat, codebook, FastSearch()), nearest_codes(flat, codebook))
    flat[3, 5] = float("nan")
    _, _, in_range = fast_search_pass(flat / 1e5, codebook / 1e5, FastSearch())
    assert not bool(in_range)


def test_small_codebooks_use_the_fp32_path(monkeypatch):
    calls = []
    original = lean_quant.nearest_codes
    monkeypatch.setattr(lean_quant, "nearest_codes", lambda x, e: calls.append(1) or original(x, e))
    flat, codebook = torch.randn(10, 4), torch.randn(9, 4)  # 9 codes: no more than the candidates + 1
    assert torch.equal(fast_nearest_codes(flat, codebook, FastSearch()), original(flat, codebook)) and calls == [1]


@pytest.mark.parametrize("dtype", LOW_TYPES)
@pytest.mark.parametrize("x_scale, code_scale, spread", [(1, 1, 1), (1e-3, 1, 1), (5, 0.1, 1), (1e-4, 1e-4, 1),
                                                         (3e-6, 3e-6, 1), (1, 1, 3)])
def test_the_error_bound_holds(dtype, x_scale, code_scale, spread):
    """For every row and code, the FP32 path's distance D lies within F = alpha n + beta b + gamma of the value
    the low-precision score gives (`fast_search_bounds`), also for tiny values (FP16 subnormals) and codes of
    very different lengths."""
    generator = torch.Generator().manual_seed(9)
    flat = torch.randn(256, 384, generator=generator) * x_scale
    codebook = torch.randn(512, 384, generator=generator) * code_scale
    codebook = codebook * torch.rand(512, 1, generator=generator).mul(spread).add(1)
    options = FastSearch(dtype=dtype)
    squared_rows, squared_codes = torch.sum(flat**2, dim=1), torch.sum(codebook**2, dim=1)
    norms = torch.sqrt(squared_codes) * _SLACK
    bounds = fast_search_bounds(squared_rows, squared_codes.max(), 384, 392, options)
    assert bool(fast_search_in_range(squared_rows, squared_codes.max(), bounds, options))
    augmented = torch.cat([codebook, squared_codes[:, None], norms[:, None], codebook.new_zeros(512, 6)], dim=1)
    scores = _low_precision_scores(flat, bounds.norm_weight, augmented.to(dtype), bounds, options).double()
    distances = lean_distances(flat, codebook).double()
    centre = (squared_rows.double()[:, None] + squared_codes.double() * (1 + 2 * bounds.squared_weight)
              + 2 * bounds.norm_weight.double()[:, None] * norms.double() - 2 * scores)
    allowed = (bounds.alpha.double()[:, None] * norms.double() + bounds.beta * squared_codes.double()
               + bounds.gamma.double()[:, None])
    assert float(((distances - centre).abs() / allowed).max()) < 1


def test_inside_torch_compile_the_decision_is_a_cond(monkeypatch):
    """Compiled (inductor on CPU): the same codes as eager in all three cases (all rows certain, a few
    uncertain, the whole level on the FP32 path), without a graph break."""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    generator = torch.Generator().manual_seed(10)
    centres = torch.randn(4, 16, generator=generator)
    directions = torch.nn.functional.normalize(torch.randn(4, 12, 16, generator=generator), dim=2)
    codebook = torch.cat([(centres[:, None, :] + directions).reshape(-1, 16), torch.randn(32, 16, generator=generator)])
    # near the centres (noise far above FP32 rounding, far below the FP16 bound): uncertain, but no exact ties
    near = centres.repeat(15, 1) + 1e-4 * torch.randn(60, 16, generator=generator)
    plain = torch.randn(60, 16, generator=generator)
    cases = {"certain": plain, "some uncertain": torch.cat([plain[:58], near[:2]]), "all uncertain": near}
    dynamo.reset()
    counters.clear()
    compiled = torch.compile(lambda x, e: fast_nearest_codes(x, e, FastSearch()), dynamic=False)
    for name, flat in cases.items():
        assert torch.equal(compiled(flat, codebook), fast_nearest_codes(flat, codebook, FastSearch())), name
        assert torch.equal(compiled(flat, codebook), nearest_codes(flat, codebook)), name
    assert sum(counters["graph_break"].values()) == 0
    dynamo.reset()


def records(run_dir):
    return [r for r in map(json.loads, (run_dir / "metrics.jsonl").read_text().splitlines()) if r["event"] == "train"]


def test_training_with_fast_code_search(dataset, tmp_path):
    """8 updates of 2 micro-batches: the same codes are found, so the same losses and weights, bit for bit."""
    trainers = {}
    for fast in (False, True):
        config = tokenizer_config(dataset, tmp_path / str(fast), max_steps=8, global_batch_size=16, batch_size=8,
                                  lean_quantizer=True, fast_code_search=fast)
        trainer = TokenizerTrainer(config)
        assert (trainer.model.vq.__dict__["_lean_fast_search"] is not None) == fast
        trainer.fit()
        trainers[fast] = trainer
    timing = ("steps_per_s", "windows_per_s", "tokens_per_s", "elapsed_s")
    for a, b in zip(records(tmp_path / "False"), records(tmp_path / "True"), strict=True):
        assert {k: v for k, v in a.items() if k not in timing} == {k: v for k, v in b.items() if k not in timing}
    fast_state = trainers[True].model.state_dict()
    for name, value in trainers[False].model.state_dict().items():
        assert torch.equal(value, fast_state[name]), name


def test_the_option_is_checked(dataset, tmp_path):
    from conftest import generator_config

    assert tokenizer_config(dataset, tmp_path).train.fast_code_search is False
    with pytest.raises(ValueError, match="train.fast_code_search must be true or false, got 'yes'"):
        tokenizer_config(dataset, tmp_path, lean_quantizer=True, fast_code_search="yes")
    with pytest.raises(ValueError, match="train.fast_code_search needs train.lean_quantizer: true"):
        tokenizer_config(dataset, tmp_path, fast_code_search=True)
    with pytest.raises(ValueError, match="Unknown config keys for the generator stage: train.fast_code_search"):
        generator_config(dataset, tmp_path, tmp_path / "tokenizer.pt", fast_code_search=True)


def test_the_comparison_on_a_trained_tokenizer(trained_tokenizer, dataset):
    """`compare_code_search` (what scripts/check_fast_code_search.py runs on the GPU) on the tiny tokenizer."""
    import numpy as np

    from ncm_train.code_search_check import compare_code_search, format_comparison
    from ncm_train.data import open_windows
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    windows = open_windows(trained_tokenizer["config"].data, "valid", int(vqvae.context_length))
    batches = [torch.from_numpy(windows.get(np.arange(start, start + 16))) for start in (0, 16)]
    result = compare_code_search(vqvae, batches, FastSearch(), repeats=1)
    total = result["total"]
    assert total["rows"] == 2 * 16 * sum(int(n) for n in vqvae.vq.levels) and total["differ"] == total["ties"] == 0
    assert result["batches"] == 2 and total["fp32_ms"] > 0 and total["fast_ms"] > 0
    assert "OK: 0 of" in format_comparison(result)


def cublas_flags() -> tuple:
    """Every process-wide setting that could change a matmul's or a convolution's arithmetic."""
    matmul = torch.backends.cuda.matmul
    return (torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
            torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
            getattr(torch._C, "_get_cublas_allow_fp16_accumulation", lambda: None)(), matmul.allow_tf32,
            torch.get_float32_matmul_precision(),
            torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_the_shortlist_matmul_sums_in_fp32_and_changes_no_setting_outside_it(monkeypatch, compiled):
    """The native shortlist matmul (FP16 on the CPU here) runs with cuBLAS's reduced-precision reduction and FP16
    accumulation off, only for that call: before and after it, and for every other matmul, the settings are
    the process's. Compiled, the custom operator runs as it is on every call (inductor does not trace into it),
    so the same holds, without a graph break."""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    import ncm_train.lean_quant as module

    inside = []
    original = module._scores_matmul
    monkeypatch.setattr(module, "_scores_matmul", lambda a, b: inside.append(cublas_flags()) or original(a, b))
    generator = torch.Generator().manual_seed(11)
    rows, codes = torch.randn(64, 40, generator=generator).half(), torch.randn(96, 40, generator=generator).half()
    before = cublas_flags()
    assert before[0][0] is True and before[2] is False  # PyTorch's defaults: reduced-precision reduction allowed
    function = lambda a, b: module.shortlist_scores(a, b, True) * 1  # noqa: E731
    if compiled:
        dynamo.reset()
        counters.clear()
        function = torch.compile(function)
    for _ in range(3):
        result = function(rows, codes)
        assert cublas_flags() == before
    assert torch.equal(result, rows @ codes.t())
    assert len(inside) == 3, "the operator ran on every call"
    for flags in inside:
        assert flags[0] == (False, before[0][1]) and flags[2] is False and flags[1:2] == before[1:2]
        assert flags[3:] == before[3:]
    if compiled:
        assert sum(counters["graph_break"].values()) == 0
        dynamo.reset()


def test_building_and_training_with_the_option_changes_no_global_setting(dataset, tmp_path):
    before = cublas_flags()
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path, max_steps=2, lean_quantizer=True,
                                                fast_code_search=True))
    assert cublas_flags() == before
    trainer.fit()
    assert cublas_flags() == before


class FakeCublas:
    """Stand-ins for torch's private cuBLAS getters and setters, in the form of an older torch (a bool) or of a
    newer one ((allowed, split-K allowed)), with or without the FP16-accumulation setting."""

    def __init__(self, monkeypatch, form: str, accumulation: bool):
        import ncm_train.lean_quant as module

        self.state = {"fp16": (True, False) if form == "tuple" else True,
                      "bf16": (True, True) if form == "tuple" else True, "accumulation": True}
        self.calls = []
        for kind in ("fp16", "bf16"):
            monkeypatch.setattr(torch._C, f"_get_cublas_allow_{kind}_reduced_precision_reduction",
                                lambda kind=kind: self.state[kind])
            monkeypatch.setattr(torch._C, f"_set_cublas_allow_{kind}_reduced_precision_reduction",
                                lambda *value, kind=kind: self._set(kind, form, value))
        if accumulation:
            monkeypatch.setattr(torch._C, "_get_cublas_allow_fp16_accumulation", lambda: self.state["accumulation"])
            monkeypatch.setattr(torch._C, "_set_cublas_allow_fp16_accumulation",
                                lambda value: self.state.__setitem__("accumulation", value))
        else:
            monkeypatch.delattr(torch._C, "_get_cublas_allow_fp16_accumulation", raising=False)
            monkeypatch.delattr(torch._C, "_set_cublas_allow_fp16_accumulation", raising=False)
        self.module = module

    def _set(self, kind, form, value):
        # the setter of each form takes exactly its own signature
        if form == "tuple":
            assert len(value) == 2 and all(isinstance(v, bool) for v in value), value
            self.state[kind] = tuple(value)
        else:
            assert len(value) == 1 and isinstance(value[0], bool), value
            self.state[kind] = value[0]
        self.calls.append((kind, value))


@pytest.mark.parametrize("accumulation", [True, False], ids=["with fp16 accumulation", "without"])
@pytest.mark.parametrize("form", ["bool", "tuple"], ids=["older torch: bool", "newer torch: tuple"])
@pytest.mark.parametrize("dtype, kind", [(torch.float16, "fp16"), (torch.bfloat16, "bf16")])
def test_the_cublas_settings_are_switched_and_restored_in_either_form(monkeypatch, form, accumulation, dtype, kind):
    fake = FakeCublas(monkeypatch, form, accumulation)
    before = dict(fake.state)
    with fake.module._exact_sum_flags(dtype):
        inside = dict(fake.state)
    assert fake.state == before, "restored exactly"
    assert inside[kind] == ((False, before[kind][1]) if form == "tuple" else False)  # split-K setting kept
    other = "bf16" if kind == "fp16" else "fp16"
    assert inside[other] == before[other]
    assert inside["accumulation"] is (False if accumulation else True)
    with pytest.raises(RuntimeError, match="boom"), fake.module._exact_sum_flags(dtype):  # also on an error
        raise RuntimeError("boom")
    assert fake.state == before


@pytest.mark.parametrize("form", ["bool", "tuple"])
def test_the_shortlist_matmul_works_with_either_form(monkeypatch, form):
    fake = FakeCublas(monkeypatch, form, accumulation=False)
    before = dict(fake.state)
    rows, codes = torch.randn(8, 16).half(), torch.randn(12, 16).half()
    assert torch.equal(fake.module.shortlist_scores(rows, codes, True), rows @ codes.t())
    assert fake.state == before and len(fake.calls) == 2


def test_fast_code_search_is_refused_on_a_torch_without_what_it_needs(monkeypatch, tiny_quantizer):
    from ncm_train.lean_quant import use_lean_quantizer

    monkeypatch.delattr(torch, "cond")
    with pytest.raises(RuntimeError, match=r"train.fast_code_search needs torch.cond, which torch .* does not have"):
        use_lean_quantizer(tiny_quantizer, fast_code_search=True)
    use_lean_quantizer(tiny_quantizer)  # the lean quantizer alone does not need it


@pytest.fixture
def tiny_quantizer(dataset, tmp_path):
    from ncm_train.upstream import build_vqvae

    return build_vqvae(tokenizer_config(dataset, tmp_path).vqvae).vq


def test_the_low_type_must_be_one_whose_sums_are_kept_in_fp32():
    for dtype in (torch.float32, torch.float64, torch.int8):
        with pytest.raises(ValueError, match="FastSearch dtype must be one of float16, bfloat16"):
            FastSearch(dtype=dtype)
    with pytest.raises(ValueError, match="candidates must be at least 1"):
        FastSearch(candidates=0)


def test_the_decision_comes_with_the_codes_of_one_search(monkeypatch):
    """`fast_search_decision`: the codes of `fast_nearest_codes`, the uncertain rows and whether the whole level
    took the FP32 path, from one shortlist pass; a codebook too small to shortlist is a full level."""
    from ncm_train.lean_quant import fast_search_decision

    generator = torch.Generator().manual_seed(3)
    flat, codebook = torch.randn(500, 32, generator=generator), torch.randn(64, 32, generator=generator)
    passes = []
    original = lean_quant.fast_search_pass
    monkeypatch.setattr(lean_quant, "fast_search_pass", lambda *a: passes.append(1) or original(*a))
    codes, count, full = fast_search_decision(flat, codebook, FastSearch())
    assert passes == [1] and torch.equal(codes, nearest_codes(flat, codebook))
    _, uncertain, _ = original(flat, codebook, FastSearch())
    assert count == int(uncertain.sum()) and full is False
    passes.clear()
    small = torch.randn(9, 32, generator=generator)
    codes, count, full = fast_search_decision(flat, small, FastSearch())
    assert passes == [] and torch.equal(codes, nearest_codes(flat, small)) and (count, full) == (0, True)


def test_the_comparison_counts_a_codebook_too_small_to_shortlist_as_a_full_level(trained_tokenizer):
    import numpy as np

    from ncm_train.code_search_check import compare_code_search
    from ncm_train.data import open_windows
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    windows = open_windows(trained_tokenizer["config"].data, "valid", int(vqvae.context_length))
    batches = [torch.from_numpy(windows.get(np.arange(16)))]
    total = compare_code_search(vqvae, batches, FastSearch(candidates=40))["total"]  # 32 codes per codebook
    assert total["full_levels"] == total["searches"] == len(vqvae.vq.levels)
    assert total["uncertain"] == 0 and total["differ"] == 0


def test_a_tf32_setting_changed_after_set_up_stops_training(dataset, tmp_path, monkeypatch):
    """The FP32 path's error bound is set up for `allow_tf32` as it was when the trainer was built."""
    config = tokenizer_config(dataset, tmp_path, max_steps=2, lean_quantizer=True, fast_code_search=True)
    trainer = TokenizerTrainer(config)
    assert trainer.model.vq.__dict__["_lean_fast_search"].tf32_matmul is torch.backends.cuda.matmul.allow_tf32
    batch = trainer.train_batch(0, 0, 8)
    trainer.micro_batch_loss(batch, 0, 0)
    monkeypatch.setattr(lean_quant, "fp32_matmul_may_use_tf32", lambda: not torch.backends.cuda.matmul.allow_tf32)
    with pytest.raises(RuntimeError, match="allow_tf32 is .* now"):
        trainer.micro_batch_loss(batch, 0, 0)


def test_fast_code_search_without_compile_on_cuda_is_warned_about():
    from ncm_train.lean_quant import fast_code_search_note

    assert "blocking synchronisation per level" in fast_code_search_note(True, False, "cuda")
    for arguments in ((True, True, "cuda"), (False, False, "cuda"), (True, False, "cpu"), (True, False, "mps")):
        assert fast_code_search_note(*arguments) is None


def test_a_tf32_setting_changed_after_set_up_stops_the_evaluation_too(dataset, tmp_path, monkeypatch):
    """The final evaluation of a run (and `ncm-train evaluate`) runs the same quantizer forward: guarded the same."""
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path, max_steps=2, lean_quantizer=True,
                                                fast_code_search=True))
    trainer.evaluate()
    monkeypatch.setattr(lean_quant, "fp32_matmul_may_use_tf32", lambda: not torch.backends.cuda.matmul.allow_tf32)
    with pytest.raises(RuntimeError, match="allow_tf32 is .* now"):
        trainer.evaluate()
