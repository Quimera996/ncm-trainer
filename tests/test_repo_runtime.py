"""The ncm-repo generation runtime on the tiny compressor: its logits equal the teacher-forced logits of a training
sequence (every level, level 0 included), cached equals uncached, the slide, generation end to end, the export format,
and `continue` / `ruby-eval` on an ncm-repo export."""

from __future__ import annotations

import json

import pytest
import torch
from omegaconf import OmegaConf
from test_repo_model import TINY_VQVAE, make_model, tiny_model_block

from conftest import CODEBOOK, EOS, LEVELS, VOCAB, WINDOW
from ncm_train.repo_layout import build_layout
from ncm_train.repo_model import build_repo_model, code_inputs_from_codes
from ncm_train.repo_runtime import RepoGenerator, RepoRuntime, _OffsetRope, sample_codes
from ncm_train.upstream import build_vqvae

TOTAL = sum(LEVELS)

# Runtime logits against the teacher-forced logits of `NcmRepoModel.forward` (dense reference attention), on CPU. The
# two compute the same function with the same position bits (float32 raw indices, `level_positions`); they differ only
# in the shapes of their matmuls and softmaxes (a 49-row sequence vs a stream pass plus a short level pass), so the
# order of float sums differs. Measured on these tests: at most 2.4e-7 in FP32 and 6.7e-16 in FP64 (logits up to ~3).
FP32_ATOL = 1e-5
FP64_ATOL = 1e-12
# Cached against uncached runtime: the same, a cached pass vs the whole stream again (measured: 2.4e-7).
CACHED_FP32_ATOL = 1e-5


@pytest.fixture(scope="module")
def vqvae():
    torch.manual_seed(0)
    model = build_vqvae(TINY_VQVAE).eval()
    model.requires_grad_(False)
    return model


def window_logits(result) -> torch.Tensor:
    """A `WindowResult`'s logits as [batch, sum(levels), codebook] (every codebook here has CODEBOOK codes)."""
    return torch.cat(result.logits, dim=1)


def training_logits(model, vqvae, raw, codes, prompt_length, dtype):
    """Teacher-forced logits of a pair-style training sequence: one document at raw index 0 (`raw` [batch, S]), its
    windows j with ctx_end = prompt_length - 1 + j * WINDOW (the last prompt token, then each window's last token),
    `codes` [batch, W, TOTAL] their conditioning codes. Returns [batch, W, TOTAL, CODEBOOK]."""
    batch, raw_length = raw.shape
    windows = codes.shape[1]
    ends = prompt_length - 1 + WINDOW * torch.arange(windows)
    layout = build_layout(torch.zeros(batch, raw_length, dtype=torch.long), ends.expand(batch, -1), LEVELS, WINDOW,
                          model.positions)
    inputs = code_inputs_from_codes(vqvae, codes).to(dtype)
    with torch.no_grad():
        return model(raw, inputs, layout, attention="dense")


def random_sequence(seed: int, batch: int, prompt_length: int, windows: int):
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randint(2, VOCAB, (batch, prompt_length + windows * WINDOW), generator=generator)
    codes = torch.randint(0, CODEBOOK, (batch, windows, TOTAL), generator=generator)
    return raw, codes


# --- runtime == teacher-forced training ------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["baseline", "centres"])
@pytest.mark.parametrize("prompt_length", [1, 21])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, FP32_ATOL), (torch.float64, FP64_ATOL)])
def test_runtime_logits_equal_the_teacher_forced_logits_of_a_training_sequence(vqvae, variant, prompt_length, dtype,
                                                                               atol):
    """Window j given its prompt (the document's first prompt_length + j * WINDOW tokens) and its lower levels' codes:
    every level's logits, level 0 included, as the training forward computes them. The stream is built both ways: in
    one pass, and as the prompt plus each earlier window appended over the cache (how generation builds it)."""
    model = make_model(vqvae, dtype=dtype, positions=variant)
    windows = 3
    raw, codes = random_sequence(5, batch=2, prompt_length=prompt_length, windows=windows)
    teacher = training_logits(model, vqvae, raw, codes, prompt_length, dtype)
    generator = RepoGenerator(model, max_context=8 * WINDOW)
    appended = generator.prefill(raw[:, :prompt_length])
    for j in range(windows):
        end = prompt_length + j * WINDOW
        if j:
            appended = generator.append(appended, raw[:, end - WINDOW:end])
        for state in (generator.prefill(raw[:, :end]), appended):
            assert state.length == end and state.dropped == 0
            got = window_logits(generator.write_window(state, codes=codes[:, j]))
            assert got.shape == teacher[:, j].shape
            torch.testing.assert_close(got, teacher[:, j], atol=atol, rtol=0)


def test_level_logits_depend_on_the_lower_levels_codes_as_in_training(vqvae):
    """Teacher forcing reaches the level passes: other lower-level codes change the logits of the levels above them,
    and the runtime follows the training forward on both sets."""
    model = make_model(vqvae, dtype=torch.float64)
    raw, codes = random_sequence(6, batch=1, prompt_length=9, windows=1)
    other = codes.clone()
    other[..., 1:1 + LEVELS[1]] = (other[..., 1:1 + LEVELS[1]] + 1) % CODEBOOK   # level 1's codes
    generator = RepoGenerator(model, max_context=4 * WINDOW)
    state = generator.prefill(raw[:, :9])
    first = window_logits(generator.write_window(state, codes=codes[:, 0]))
    second = window_logits(generator.write_window(state, codes=other[:, 0]))
    assert torch.equal(first[:, :1 + LEVELS[1]], second[:, :1 + LEVELS[1]])   # levels 0 and 1 do not see level 1
    assert not torch.allclose(first[:, 1 + LEVELS[1]:], second[:, 1 + LEVELS[1]:])
    for given in (codes, other):
        teacher = training_logits(model, vqvae, raw, given, 9, torch.float64)[:, 0]
        got = window_logits(generator.write_window(state, codes=given[:, 0]))
        torch.testing.assert_close(got, teacher, atol=FP64_ATOL, rtol=0)


# --- cached == uncached ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["baseline", "centres"])
def test_cached_equals_uncached(vqvae, variant):
    """The KV-cached runtime and the one that recomputes the whole stream in every pass: the same logits of every level
    of every window, and the same sampled windows from the same seed (FP32)."""
    model = make_model(vqvae, dtype=torch.float32, positions=variant)
    raw, codes = random_sequence(7, batch=2, prompt_length=13, windows=3)
    cached = RepoGenerator(model, max_context=6 * WINDOW)
    uncached = RepoGenerator(model, max_context=6 * WINDOW, use_kv_cache=False)
    states = [generator.prefill(raw[:, :13]) for generator in (cached, uncached)]
    assert states[0].cache is not None and states[1].cache is None
    for j in range(3):
        if j:
            chunk = raw[:, 13 + (j - 1) * WINDOW: 13 + j * WINDOW]
            states = [generator.append(state, chunk) for generator, state in zip((cached, uncached), states,
                                                                               strict=True)]
        logits = [window_logits(generator.write_window(state, codes=codes[:, j]))
                  for generator, state in zip((cached, uncached), states, strict=True)]
        torch.testing.assert_close(logits[0], logits[1], atol=CACHED_FP32_ATOL, rtol=0)
    sampling = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
    written = [generator.generate(raw[:, :13], 3, sampling, eos=-1) for generator in (cached, uncached)]
    assert written[0] == written[1]


def test_an_append_equals_running_the_longer_stream_at_once(vqvae):
    model = make_model(vqvae, dtype=torch.float64)
    raw, _ = random_sequence(8, batch=2, prompt_length=30, windows=0)
    generator = RepoGenerator(model, max_context=4 * WINDOW)
    whole = generator.prefill(raw)
    pieces = generator.append(generator.append(generator.prefill(raw[:, :11]), raw[:, 11:12]), raw[:, 12:])
    torch.testing.assert_close(pieces.last_hidden, whole.last_hidden, atol=1e-12, rtol=0)
    for (k, v), (k2, v2) in zip(pieces.cache, whole.cache, strict=True):
        torch.testing.assert_close(k, k2, atol=1e-12, rtol=0)
        torch.testing.assert_close(v, v2, atol=1e-12, rtol=0)


def test_identical_rows_run_once_and_rows_can_be_selected(vqvae):
    model = make_model(vqvae, dtype=torch.float64)
    raw, _ = random_sequence(9, batch=2, prompt_length=10, windows=0)
    generator = RepoGenerator(model, max_context=4 * WINDOW)
    rows = torch.stack([raw[1], raw[0], raw[1]])
    batched = generator.prefill(rows)
    alone = [generator.prefill(row[None]) for row in rows]
    for index, state in enumerate(alone):
        torch.testing.assert_close(batched.last_hidden[index], state.last_hidden[0], atol=1e-12, rtol=0)
        torch.testing.assert_close(batched.cache[0][0][index], state.cache[0][0][0], atol=1e-12, rtol=0)
    picked = batched.select([2])
    assert picked.batch == 1 and torch.equal(picked.tokens[0], raw[1])


# --- the slide -------------------------------------------------------------------------------------------------------


def test_the_slide_drops_the_oldest_window_and_restarts_positions_at_0(vqvae):
    """max_context 3 windows: a window is written from at most 2 windows of stream. A stream of 30 tokens plus a window
    is 46: the oldest 16 tokens (one window) go, and the 30 kept sit at raw positions 0 .. 29 again. The next window's
    logits are those of a training sequence whose document starts at the first kept token."""
    model = make_model(vqvae, dtype=torch.float64)
    raw, codes = random_sequence(10, batch=2, prompt_length=46, windows=1)
    generator = RepoGenerator(model, max_context=3 * WINDOW, slide_tokens=WINDOW)
    assert generator.capacity == 2 * WINDOW
    old = generator.prefill(raw[:, :30])
    state = generator.append(old, raw[:, 30:46])
    assert old.keys is None  # the old cache was freed for the rebuild
    assert state.dropped == WINDOW and state.length == 30 and torch.equal(state.tokens, raw[:, 16:46])
    fresh = generator.prefill(raw[:, 16:46])
    assert torch.equal(state.last_hidden, fresh.last_hidden)
    kept = raw[:, 16:]
    teacher = training_logits(model, vqvae, kept, codes, 30, torch.float64)[:, 0]
    got = window_logits(generator.write_window(state, codes=codes[:, 0]))
    torch.testing.assert_close(got, teacher, atol=FP64_ATOL, rtol=0)
    # a stream that still fits is not slid
    assert generator.append(generator.prefill(raw[:, :16]), raw[:, 16:32]).dropped == 0


def test_the_slide_drops_slide_tokens_at_a_time(vqvae):
    model = make_model(vqvae, dtype=torch.float64)
    raw, _ = random_sequence(11, batch=1, prompt_length=46, windows=0)
    generator = RepoGenerator(model, max_context=3 * WINDOW, slide_tokens=20)
    state = generator.append(generator.prefill(raw[:, :30]), raw[:, 30:46])
    assert state.dropped == 20 and torch.equal(state.tokens, raw[:, 20:46])
    with pytest.raises(ValueError, match="slide_tokens"):
        RepoGenerator(model, max_context=3 * WINDOW, slide_tokens=0)
    with pytest.raises(ValueError, match="longer than"):
        generator.prefill(raw)
    assert generator.fit_ids(list(range(40))) == (list(range(8, 40)), True)


def test_generation_slides_as_a_step_by_step_loop_does(vqvae):
    """`generate` over more windows than the context holds equals writing, decoding and appending window by window with
    the same seed (slides included)."""
    model = make_model(vqvae, dtype=torch.float32)
    raw, _ = random_sequence(12, batch=2, prompt_length=10, windows=0)
    generator = RepoGenerator(model, max_context=3 * WINDOW)
    sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
    torch.manual_seed(3)
    written = generator.generate(raw, 5, sampling, eos=-1)
    torch.manual_seed(3)
    state, rows, dropped = generator.prefill(raw), [[], []], []
    for number in range(5):
        tokens = generator.tokens_of(generator.write_window(state, sampling).latent)
        for row, window in zip(rows, tokens.tolist(), strict=True):
            row += window
        if number < 4:
            state = generator.append(state, tokens)
            dropped.append(state.dropped)
            assert state.length <= generator.capacity
    assert written == rows and all(len(row) == 5 * WINDOW for row in rows)
    assert dropped[-1] > 0  # the stream slid
    expected = torch.cat([raw, torch.tensor(rows)], dim=1)[:, :10 + 4 * WINDOW][:, dropped[-1]:]
    assert torch.equal(state.tokens, expected)


def test_the_slide_defaults_to_1024_tokens_at_most_the_capacity(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    assert RepoGenerator(model).slide_tokens == 1024 and RepoGenerator(model).capacity == 8192 - WINDOW
    assert RepoGenerator(model, max_context=3 * WINDOW).slide_tokens == 2 * WINDOW


def test_the_cache_is_one_buffer_per_layer_written_in_place(vqvae):
    """A prefill allocates [batch, heads, capacity, head_dim] per layer; an append writes into those buffers (no new
    allocation, no concatenation) and consumes the state it was given."""
    model = make_model(vqvae, dtype=torch.float64)
    raw, _ = random_sequence(13, batch=2, prompt_length=40, windows=0)
    generator = RepoGenerator(model, max_context=4 * WINDOW)
    state = generator.prefill(raw[:, :10])
    heads, head_dim = 2, 16
    assert [tuple(k.shape) for k in state.keys] == [(2, heads, generator.capacity, head_dim)] * 2
    pointers = [k.data_ptr() for k in state.keys] + [v.data_ptr() for v in state.values]
    longer = generator.append(state, raw[:, 10:26])
    assert [k.data_ptr() for k in longer.keys] + [v.data_ptr() for v in longer.values] == pointers
    assert state.keys is None and longer.length == 26
    with pytest.raises(ValueError, match="consumed"):
        generator.append(state, raw[:, 26:27])
    with pytest.raises(ValueError, match="consumed"):
        generator.write_window(state, {"temperature": 0.0, "top_k": 0, "top_p": 1.0})
    whole = generator.prefill(raw[:, :26])
    for (k, v), (k2, v2) in zip(longer.cache, whole.cache, strict=True):
        torch.testing.assert_close(k, k2, atol=1e-12, rtol=0)
        torch.testing.assert_close(v, v2, atol=1e-12, rtol=0)


# --- generation end to end -------------------------------------------------------------------------------------------


def test_generation_shapes_and_determinism_with_a_seed(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    generator = RepoGenerator(model, max_context=8 * WINDOW)
    prompt = torch.randint(2, VOCAB, (1, 7), generator=torch.Generator().manual_seed(1)).expand(3, -1)
    sampling = {"temperature": 1.0, "top_k": 8, "top_p": 0.9}

    def run(seed):
        torch.manual_seed(seed)
        return generator.generate(prompt, 3, sampling, eos=-1)

    first = run(4)
    assert len(first) == 3 and all(len(row) == 3 * WINDOW for row in first)
    assert all(0 <= token < VOCAB for row in first for token in row)
    assert run(4) == first and run(5) != first
    assert len({tuple(row) for row in first}) > 1  # the samples of one prompt differ
    result = generator.write_window(generator.prefill(prompt), sampling)
    assert result.codes.shape == (3, TOTAL) and result.latent.shape == (3, WINDOW, TINY_VQVAE["embed_dim"])
    assert [logits.shape[1] for logits in result.logits] == LEVELS


def test_a_row_stops_at_its_eos_and_the_others_go_on(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    generator = RepoGenerator(model, max_context=8 * WINDOW)
    prompt = torch.randint(2, VOCAB, (2, 7), generator=torch.Generator().manual_seed(2))
    greedy = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
    free = generator.generate(prompt, 3, greedy, eos=-1)
    stop = free[0][5]  # a token row 0 writes in its first window
    cut = generator.generate(prompt, 3, greedy, eos=stop)
    assert cut[0] == free[0][: free[0].index(stop) + 1]
    if stop not in free[1]:
        assert cut[1] == free[1]


def test_prompts_of_different_lengths_are_grouped(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    generator = RepoGenerator(model, max_context=8 * WINDOW)
    greedy = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12], [5, 6, 7]]
    rows = generator.generate_rows(prompts, 2, greedy, eos=-1, batch_size=1)
    alone = [generator.generate(torch.tensor([ids]), 2, greedy, eos=-1)[0] for ids in prompts]
    assert rows == alone and rows[0] == rows[2]
    with pytest.raises(ValueError, match="empty"):
        generator.generate_rows([[]], 1, greedy, eos=-1)


def test_sampling_is_upstreams(vqvae):
    """`sample_codes` draws what upstream's `_sample_level_raw` (M2's runtime) draws from the same seed."""
    from models.next_concept import NextConceptTransformer

    logits = torch.randn(3, 4, CODEBOOK, generator=torch.Generator().manual_seed(0))
    for settings in [(1.0, 0, 1.0), (0.7, 5, 1.0), (1.3, 0, 0.8), (0.9, 7, 0.5), (0.0, 0, 1.0)]:
        torch.manual_seed(11)
        ours = sample_codes(logits, *settings)
        torch.manual_seed(11)
        theirs = NextConceptTransformer._sample_level_raw(None, logits, *settings)
        assert torch.equal(ours, theirs)


def test_a_level_rope_table_is_read_only_at_its_own_rows():
    table = torch.arange(12.0).view(3, 4)
    rope = _OffsetRope(table, 10)
    assert torch.equal(rope[10:13], table)
    with pytest.raises(IndexError):
        rope[0:3]


# --- the export and the commands -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def repo_export(trained_tokenizer, tmp_path_factory):
    """A tiny random ncm-repo model on the session's trained tokenizer, exported with a 4-window context."""
    from ncm_train.export import export_repo_model
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    torch.manual_seed(3)
    model = build_repo_model(vqvae, tiny_model_block()).eval()
    out = tmp_path_factory.mktemp("repo") / "export"
    export_repo_model(out, model, trained_tokenizer["path"], generation={"max_context": 4 * WINDOW, "top_k": 0})
    return {"dir": out, "model": model, "vqvae": vqvae}


def test_the_export_holds_upstream_names_the_arch_and_the_tokenizer(repo_export, trained_tokenizer):
    from ncm_train.checkpoint import load_checkpoint, state_fingerprint

    out = repo_export["dir"]
    names = {path.name for path in out.iterdir()}
    assert {"tokenizer.pt", "generator.pt", "config.yaml", "bpe_vocab.pickle", "bpe_merges.pickle"} <= names
    assert "generation.yaml" not in names  # upstream generate.py cannot run it
    config = OmegaConf.load(out / "config.yaml")
    assert config.model.arch == "ncm-repo" and config.model.positions == "baseline"
    assert config.generation.max_context == 4 * WINDOW and config.generation.slide_tokens == 3 * WINDOW  # <= 1,024
    assert config.tokenizer.vqvae.checkpoint_path == "tokenizer.pt"
    payload = load_checkpoint(out / "generator.pt")
    assert set(payload["model"]) == set(repo_export["model"].state_dict())
    assert {"ctx_wte.weight", "lm_head_l0.log_inv_T", "lvl_1L"} <= set(payload["model"])
    assert not any(name.startswith("vqvae") for name in payload["model"])
    assert payload["inference"]["weights"] == "raw"
    tokenizer = load_checkpoint(out / "tokenizer.pt")
    assert payload["inference"]["tokenizer_fingerprint"] == state_fingerprint(tokenizer["model"])
    assert set(tokenizer) == set(load_checkpoint(trained_tokenizer["path"]))  # upstream format, unchanged


def test_an_export_refuses_a_model_of_other_compressor_weights(repo_export, trained_tokenizer, tmp_path):
    from ncm_train.export import export_repo_model

    other = build_vqvae(OmegaConf.load(repo_export["dir"] / "config.yaml").tokenizer.vqvae)
    model = build_repo_model(other.eval(), tiny_model_block())
    with pytest.raises(ValueError, match="other compressor weights"):
        export_repo_model(tmp_path / "out", model, trained_tokenizer["path"])
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="cfg_scale"):
        export_repo_model(tmp_path / "out", repo_export["model"], trained_tokenizer["path"],
                          generation={"cfg_scale": 1.5})


def test_the_loaded_export_is_the_model_and_writes_what_the_generator_writes(repo_export):
    from ncm_train.continuation import load_runtime

    runtime = load_runtime(repo_export["dir"], device="cpu")
    assert isinstance(runtime, RepoRuntime) and runtime.capacity == 3 * WINDOW
    for name, tensor in repo_export["model"].state_dict().items():
        assert torch.equal(runtime.model.state_dict()[name], tensor)
    assert runtime.sampling == {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
    assert runtime.provenance["arch"] == "ncm-repo" and runtime.provenance["weights"] == "raw"
    generator = RepoGenerator(repo_export["model"], max_context=4 * WINDOW)
    prompt = [5, 6, 7, 8]
    torch.manual_seed(2)
    expected = generator.generate(torch.tensor([prompt]), 2, runtime.sampling, eos=runtime.eos)
    torch.manual_seed(2)
    assert runtime.generate_rows([prompt], windows=2) == expected


def test_check_and_continue_eval_refuse_an_ncm_repo_export(repo_export):
    from ncm_train.check import load_generator

    with pytest.raises(ValueError, match="ncm-repo"):
        load_generator(repo_export["dir"], repo_export["vqvae"], torch.device("cpu"))


def test_continue_reads_the_whole_prompt_with_an_optional_file_start_and_path(repo_export, monkeypatch):
    from ncm_train.continuation import continue_prompt, load_runtime

    runtime = load_runtime(repo_export["dir"], device="cpu")
    plain = runtime.tokenizer.pre_tokenizer.encode
    # the tiny BPE has no line break: the path header's "\n" is encoded as "#" here
    monkeypatch.setattr(runtime.tokenizer.pre_tokenizer, "encode", lambda text: plain(text.replace("\n", "#")))
    encode = runtime.tokenizer.pre_tokenizer.encode
    text = "X = 1 + 2 + 3 + 4 + 5 + 6 + 7"
    first = continue_prompt(runtime, text, samples=2, windows=2, seed=3)
    assert first == continue_prompt(runtime, text, samples=2, windows=2, seed=3)
    assert first["prompt_tokens"] == len(encode(text)) and first["note"] is None and first["file_start"] == "none"
    assert first["head_tokens"] == 0 and len(first["continuations"]) == 2
    assert all(len(sample["token_ids"]) <= 2 * WINDOW for sample in first["continuations"])
    started = continue_prompt(runtime, text, windows=1, seed=3, file_start="file")
    assert started["prompt_tokens"] == len(encode(text)) + 1 and started["head_tokens"] == 1
    assert started["file_start"] == "file"
    with_path = continue_prompt(runtime, text, windows=1, seed=3, path="A.RB")  # implies a file start
    header = len(encode("A.RB\n"))
    assert with_path["file_start"] == "file" and with_path["head_tokens"] == 1 + header
    assert with_path["prompt_tokens"] == 1 + header + len(encode(text))
    with pytest.raises(ValueError, match="special-token text"):
        continue_prompt(runtime, text, path="A<|endoftext|>.RB")
    # the prompt the model reads is the ids continue_prompt fits, and it is not padded or cut to a window
    torch.manual_seed(3)
    assert [s["token_ids"] for s in started["continuations"]] == runtime.generate_rows([[EOS, *encode(text)]], 1)
    long = continue_prompt(runtime, "1 + " * 40, windows=1, seed=3)
    assert "left out" in long["note"]
    with pytest.raises(ValueError, match="file-start none"):
        continue_prompt(runtime, text, path="A.RB", file_start="none")
    with pytest.raises(ValueError, match="must be one of"):
        continue_prompt(runtime, text, file_start="repo")  # EOS EOS: no start in training has it


def test_file_start_and_path_are_refused_for_an_m2_runtime():
    from ncm_train.continuation import continue_prompt, set_file_start

    class M2Runtime:
        pass

    with pytest.raises(ValueError, match="ncm-repo models only"):
        set_file_start(M2Runtime(), "file", default="none")
    assert set_file_start(M2Runtime(), None, default="file") is None
    with pytest.raises(ValueError, match="ncm-repo models only"):
        continue_prompt(M2Runtime(), "X", path="A.RB")


def test_the_continue_command_on_an_ncm_repo_export(repo_export, tmp_path, capsys):
    from ncm_train.cli import main

    out = tmp_path / "result.json"
    main(["continue", "--checkpoint-dir", str(repo_export["dir"]), "--prompt", "X = 1", "--windows", "2",
          "--seed", "4", "--device", "cpu", "--file-start", "file", "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["arch"] == "ncm-repo" and result["file_start"] == "file" and len(result["continuations"]) == 1
    assert "[continuation 1]" in capsys.readouterr().out

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps({"name": f"P{i}", "prompt": f"X = {i} + 1\n"}) for i in range(3)) + "\n",
                       encoding="utf-8")
    completions = tmp_path / "completions.jsonl"
    main(["continue", "--checkpoint-dir", str(repo_export["dir"]), "--prompts-jsonl", str(prompts), "--samples",
          "2", "--device", "cpu", "--out", str(completions)])
    records = [json.loads(line) for line in completions.read_text(encoding="utf-8").splitlines()]
    assert [record["name"] for record in records] == ["P0", "P1", "P2"]
    assert all(not record["padded"] and len(record["completions"]) == 2 for record in records)
    meta = json.loads((tmp_path / "completions.jsonl.meta.json").read_text(encoding="utf-8"))
    assert all(record["head_tokens"] == 1 for record in records)
    assert meta["file_start"] == "file" and meta["context_tokens"] == 3 * WINDOW and meta["window_tokens"] == WINDOW
    assert meta["padded_prompts"] == 0 and meta["arch"] == "ncm-repo"

    with pytest.raises(SystemExit, match="--path"):
        main(["continue", "--checkpoint-dir", str(repo_export["dir"]), "--prompts-jsonl", str(prompts), "--path",
              "A.RB", "--out", str(tmp_path / "other.jsonl")])


def test_the_ruby_eval_models_on_an_ncm_repo_export(repo_export):
    from ncm_train.continuation import load_runtime
    from ncm_train.ruby_eval import repair, search

    runtime = load_runtime(repo_export["dir"], device="cpu")
    runtime.file_start = "file"
    model = repair.RuntimeModel(runtime)
    assert model.window == runtime.capacity
    ids = model.encode("X = 1")
    assert ids[0] == EOS and ids[1] != EOS and model.encode("") == []
    torch.manual_seed(1)
    windows = model.generate([ids, ids + [5, 6]])
    assert len(windows) == 2 and all(1 <= len(window) <= WINDOW for window in windows)

    searcher = search.RuntimeModel(runtime, batch_size=1)
    assert not searcher.pads_prompts and searcher.window == runtime.capacity
    searcher.seed(5)
    first = searcher.sample([ids, ids + [7]])
    searcher.seed(5)
    assert searcher.sample([ids, ids + [7]]) == first and all(1 <= len(window) <= WINDOW for window in first)


def test_a_generator_run_of_the_ncm_repo_arch_exports_through_the_export_command(repo_export, trained_tokenizer,
                                                                                 tmp_path):
    """`ncm-train export --generator-run` on a checkpoint whose config's model block says ncm-repo (the hook for the
    training loop, chunk 5): the same export as `export_repo_model`'s."""
    from ncm_train.checkpoint import atomic_save, checkpoint_path, load_checkpoint, state_fingerprint
    from ncm_train.export import export

    model = repo_export["model"]
    fingerprint = state_fingerprint(load_checkpoint(trained_tokenizer["path"])["model"])
    checkpoint = {"stage": "generator", "step": 2,
                  "config": {"task": "tiny", "model": dict(tiny_model_block()),
                             "generation": {"temperature": 0.5, "top_k": 0, "top_p": 1.0, "cfg_scale": 0.0}},
                  "model": model.state_dict(),
                  "extra": {"tokenizer_fingerprint": fingerprint, "tokenizer_path": str(trained_tokenizer["path"])}}
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    atomic_save(checkpoint, checkpoint_path(tmp_path / "run" / "checkpoints", 2))
    export(tmp_path / "export", generator_run=tmp_path / "run")
    config = OmegaConf.load(tmp_path / "export" / "config.yaml")
    assert config.model.arch == "ncm-repo" and config.generation.temperature == 0.5
    assert config.generation.max_context == 8192 and config.generation.slide_tokens == 1024
    assert "cfg_scale" not in config.generation
    payload = load_checkpoint(tmp_path / "export" / "generator.pt")
    assert all(torch.equal(payload["model"][name], tensor) for name, tensor in model.state_dict().items())
    assert not (tmp_path / "export" / "generation.yaml").exists()


def _ruby_with_prism() -> bool:
    import shutil
    import subprocess

    if shutil.which("ruby") is None:
        return False
    return subprocess.run(["ruby", "-e", "require 'prism'"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _ruby_with_prism(), reason="needs ruby >= 3.4 with Prism")
def test_the_repair_loop_command_on_an_ncm_repo_export(repo_export, tmp_path, capsys):
    """`ruby-eval repair-loop` loads the ncm-repo export, prompts after one EOS by default (MultiPL-E problems are
    standalone files: file start file) and records it (no repairs: the tiny vocabulary has no lowercase letters for
    a repair prompt)."""
    from ncm_train.cli import build_parser
    from ncm_train.ruby_eval import passk
    from ncm_train.ruby_eval.cli import _repair_loop

    problems = tmp_path / "problems.jsonl"
    passk.write_prompts({"toy": passk.Problem("toy", "X = (1 + 2\n", "", ("\n\n",))}, problems)
    out = tmp_path / "completions.jsonl"
    args = build_parser().parse_args(["ruby-eval", "repair-loop", "--checkpoint-dir", str(repo_export["dir"]),
                                      "--dataset", str(problems), "--out", str(out), "--samples", "2",
                                      "--max-repairs", "0", "--device", "cpu"])
    summary = _repair_loop(args)
    assert summary["arch"] == "ncm-repo" and summary["file_start"] == "file" and summary["windows"] == 2
    assert len(passk.load_completions(out)["toy"]) == 2
    trace = [json.loads(line) for line in (tmp_path / "completions.jsonl.trace.jsonl").read_text().splitlines()]
    steps = [line for line in trace if line["event"] == "step"]
    assert all(line["input_tokens"] == 1 + len("X = (1 + 2") for line in steps)  # EOS + a token per character
    no_eos = build_parser().parse_args(["ruby-eval", "repair-loop", "--checkpoint-dir", str(repo_export["dir"]),
                                        "--dataset", str(problems), "--out", str(tmp_path / "plain.jsonl"),
                                        "--max-repairs", "0", "--device", "cpu", "--file-start", "none"])
    assert _repair_loop(no_eos)["file_start"] == "none"


def test_explicit_nulls_in_the_generation_block_mean_the_defaults(repo_export, tmp_path):
    import shutil

    copy = tmp_path / "export"
    shutil.copytree(repo_export["dir"], copy)
    config = OmegaConf.load(copy / "config.yaml")
    for key in ("temperature", "top_k", "top_p", "slide_tokens"):
        config.generation[key] = None
    OmegaConf.save(config, copy / "config.yaml")
    runtime = RepoRuntime(copy, device="cpu")
    assert runtime.sampling == {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
    assert runtime.generator.slide_tokens == runtime.capacity  # 1,024 at most the capacity


def test_the_generate_command_refuses_an_ncm_repo_export(repo_export):
    from ncm_train.generate import generate

    with pytest.raises(ValueError, match="ncm-train continue"):
        generate(repo_export["dir"])


# --- the file-start head against the training convention ------------------------------------------------------------


def visible_raw(raw: list[int], docs: list[int], ctx_end: int) -> list[int]:
    """The raw tokens the codes of a window at `ctx_end` see in training (the layout's mask, `build_layout`):
    raw positions <= ctx_end of r_ctx_end's document. `docs`: the document of every raw position."""
    layout = build_layout(torch.tensor([docs]), torch.tensor([[ctx_end]]), LEVELS, WINDOW)
    seen = layout.dense_mask()[0, 0, layout.raw_length, : layout.raw_length].nonzero().flatten().tolist()
    return [raw[p] for p in seen]


def test_every_start_sees_exactly_one_eos_as_the_file_head(repo_export):
    """The packer's convention (decided with chunk 2): every new repo or document starts after exactly one EOS that its
    windows can see. Built by hand: a repo at a sequence start (r_0 = EOS, the data tokens start with its header), a
    later file of it (after its predecessor's EOS), and a repo that starts mid-sequence (it owns its separator EOS).
    Under the training mask each sees EOS [header] at its start: the `file` head, and nothing of the repo before it."""
    from ncm_train.continuation import load_runtime

    runtime = load_runtime(repo_export["dir"], device="cpu")
    eos, header_a, header_b, header_c = runtime.eos, [40, 41], [42], [43, 44]
    first, second, third = [11, 12, 13], [21, 22], [31, 32]
    # data tokens and their documents; r_0 = EOS (a true start) belongs to the first document
    tokens = [*header_a, *first, eos, *header_b, *second] + [eos, *header_c, *third]
    token_docs = [0] * (len(header_a) + len(first) + 1 + len(header_b) + len(second)) + [1] * (1 + len(header_c) + 2)
    raw, docs = [eos, *tokens[:-1]], [token_docs[0], *token_docs[:-1]]   # r_p = t_{p-1}
    headers = {"A\n": header_a, "B\n": header_b, "C\n": header_c}
    original = runtime.tokenizer.pre_tokenizer.encode
    runtime.tokenizer.pre_tokenizer.encode = lambda text: headers[text]
    try:
        def seen_before(file_tokens):  # what the window whose first token starts the file sees
            return visible_raw(raw, docs, tokens.index(file_tokens[0]))

        assert seen_before(first) == runtime.prompt_head("file", "A") == [eos, *header_a]   # sequence start
        assert seen_before(third) == runtime.prompt_head("file", "C") == [eos, *header_c]   # mid-sequence repo
        later = seen_before(second)                                                           # later file of a repo
        assert later == [eos, *header_a, *first, *runtime.prompt_head("file", "B")]
        assert later.count(eos) == 2 and runtime.prompt_head("file") == [eos] and runtime.prompt_head("none") == []
        with pytest.raises(ValueError, match="must be one of"):
            runtime.prompt_head("repo")
    finally:
        runtime.tokenizer.pre_tokenizer.encode = original
