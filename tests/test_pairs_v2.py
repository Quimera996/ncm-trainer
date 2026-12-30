"""Pairs v2 (ncm_train/pairs_v2.py): reading the folders (memory-mapped, checked against the manifest and the run's
tokenizer), kind 3, the per-kind heads and `file_start`, a pair as ncm-repo examples (head, stream, multi-window
targets, the runtime's fit and slide as segments, ctx_end), pair packing, sampling without replacement by epochs with
the mix of folders and each folder's own weights, deterministic and resumable updates, the update plan and the loss
scale, evaluation batches, the config block; and against the model: every packed window's logits equal the runtime's
for its prompt (teacher-forced, every level, slides included), and pairs in one sequence never see each other.
Synthetic npz only."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_repo_model import TINY_VQVAE, make_model

from conftest import CODEBOOK, EOS, LEVELS, PAD, VOCAB, WINDOW
from ncm_train.pairs import KINDS, PromptPairs, _sha256, write_pairs
from ncm_train.pairs_v2 import (
    DEFAULT_HEADS,
    DEFAULT_MIX,
    DEFAULT_SLIDE_TOKENS,
    HEADS,
    PAIRS_V2_DEFAULTS,
    SPLITS,
    FolderPlan,
    PairsFolder,
    PairShape,
    PairsV2Source,
    Segment,
    complete_pairs_v2_block,
    loss_scale,
    open_pairs_v2,
    pack_sequences,
    pair_text,
    plan_segments,
    read_npz,
)
from ncm_train.repo_layout import ABSENT, PAD_DOC, build_layout, document_positions
from ncm_train.repo_model import code_inputs_from_codes
from ncm_train.repo_runtime import DEFAULT_SLIDE_TOKENS as RUNTIME_SLIDE_TOKENS
from ncm_train.repo_runtime import FILE_STARTS, RepoGenerator
from ncm_train.upstream import build_vqvae, encode_codes

TOTAL = sum(LEVELS)
# Packed training forward (dense, FP64) against the runtime, teacher-forced: the same function on the same position
# bits, differing only in the order of float sums (as tests/test_repo_runtime.py measures: ~1e-15 in FP64).
FP64_ATOL = 1e-12
FP32_ATOL = 1e-5
TOKENIZER_SHA256 = "a" * 64


# --- synthetic folders -----------------------------------------------------------------------------------------------


def tokens(rng: np.random.Generator, count: int) -> list[int]:
    return rng.integers(2, VOCAB, size=count).tolist()   # never EOS (0) or PAD (1)


def write_folder(directory, splits: dict, special=(EOS, PAD), vocab=VOCAB, tokenizer_sha256=TOKENIZER_SHA256,
                 file_start: dict | None = None):
    """A pairs folder: `splits` maps a split to (prompts, targets, kinds, weights, complete), `file_start` a split to
    its file_start column; manifest with SHA-256s and the tokenizer."""
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for split, (prompts, targets, kinds, weights, complete) in splits.items():
        path = write_pairs(directory / SPLITS[split], prompts, targets, kinds, weights, complete)
        if file_start and split in file_start:
            with np.load(path) as npz:
                arrays = {name: npz[name] for name in npz.files}
            np.savez(path, **arrays, file_start=np.asarray(file_start[split], dtype=np.uint8))
        entries[split] = {"file": path.name, "pairs": len(prompts), "sha256": _sha256(path)}
    tokenizer = {"vocab_size": vocab, "special_tokens": {"<|endoftext|>": special[0], "<|pad|>": special[1]}}
    if tokenizer_sha256:
        tokenizer["tokenizer_sha256"] = tokenizer_sha256
    (directory / "manifest.json").write_text(json.dumps({"tokenizer": tokenizer, "splits": entries}))
    return directory


def mixed_pairs(seed: int, count: int, long_prompts: bool = True):
    """Pairs of every kind: prompts of 1 .. 3 windows, complete targets of 0 .. 2 windows and more, targets that go on
    (whole windows)."""
    rng = np.random.default_rng(seed)
    prompts, targets, kinds, complete = [], [], [], []
    for index in range(count):
        prompts.append(tokens(rng, int(rng.integers(1, 3 * WINDOW if long_prompts else WINDOW))))
        if index % 5 == 4:
            targets.append(tokens(rng, WINDOW * int(rng.integers(1, 3))))
            complete.append(0)
        else:
            targets.append(tokens(rng, int(rng.integers(0, 2 * WINDOW + 5))))
            complete.append(1)
        kinds.append(index % len(KINDS))
    return prompts, targets, kinds, [1.0] * count, complete


def shape_of(**overrides) -> PairShape:
    settings = {"window": WINDOW, "seq_len": 128, "windows": 8, "eos": EOS, "pad": PAD, **overrides}
    return PairShape(**settings)


def read(directory, split="train", **options) -> PairsFolder:
    return PairsFolder(directory, split, WINDOW, EOS, PAD, VOCAB, **options)


@pytest.fixture
def folder(tmp_path):
    write_folder(tmp_path / "mixed", {"train": mixed_pairs(1, 40), "validation": mixed_pairs(2, 12)})
    return read(tmp_path / "mixed")


@pytest.fixture(scope="module")
def vqvae():
    torch.manual_seed(0)
    model = build_vqvae(TINY_VQVAE).eval()
    model.requires_grad_(False)
    return model


# --- reading ---------------------------------------------------------------------------------------------------------


def test_kinds_heads_mix_and_the_runtimes_settings():
    """Kind 3 is commit_edit; heads are the runtime's file starts, `file` for function, repair and commit_edit (and so
    for fnpairs, all functions), `none` for continuation; the default mix; the runtime's slide and its 8,064 stream
    tokens before a window at 8k."""
    assert KINDS == ("function", "repair", "continuation", "commit_edit")
    assert HEADS == FILE_STARTS
    assert DEFAULT_HEADS == {"function": "file", "repair": "file", "continuation": "none", "commit_edit": "file"}
    shape = PairShape(window=128, seq_len=8192, windows=108, eos=EOS, pad=PAD)
    assert shape.heads == ("file", "file", "none", "file") and PAIRS_V2_DEFAULTS["heads"] == DEFAULT_HEADS
    assert shape.head(0) == shape.head(1) == shape.head(3) == [EOS] and shape.head(2) == []
    assert shape.head(2, file_start=True) == [EOS]
    assert DEFAULT_MIX == {"m21": 0.65, "commitpack": 0.30, "fnpairs": 0.05}
    assert DEFAULT_SLIDE_TOKENS == RUNTIME_SLIDE_TOKENS and shape.slide == 1024
    assert shape.capacity == 8064
    assert PairShape(window=128, seq_len=2048, windows=27, eos=EOS, pad=PAD).capacity == 2048
    assert PAIRS_V2_DEFAULTS["seq_len"] == 2048 and PAIRS_V2_DEFAULTS["windows"] == 27


def test_m21_pairs_with_kind_3_still_load(tmp_path):
    """The M2.1 loader (one window per prompt and target) takes commit edits now; its other rules stand."""
    path = write_pairs(tmp_path / "p.npz", [[4, 5], [6]], [[7], [8, 9]], kinds=[3, 0])
    pairs = PromptPairs(path, WINDOW, EOS, PAD, PAD)
    assert pairs.kinds(np.arange(2)).tolist() == [3, 0]
    assert "commit_edit 1" in pairs.summary()


def test_the_npz_is_memory_mapped_and_equals_numpy_load(folder):
    assert isinstance(folder.prompt_tokens, np.memmap) and isinstance(folder.target_tokens, np.memmap)
    with np.load(folder.path) as npz:
        for name in ("prompt_tokens", "target_tokens", "prompt_offsets", "target_offsets", "kind"):
            assert np.array_equal(np.asarray(getattr(folder, name)), npz[name])
        assert np.array_equal(folder.weights, npz["weight"].astype(np.float64))
        assert np.array_equal(folder.complete, npz["target_complete"].astype(bool))
    assert folder.prompt(3).tolist() == folder.prompt_tokens[folder.prompt_offsets[3]:folder.prompt_offsets[4]].tolist()


def test_a_compressed_npz_is_read_too(tmp_path):
    directory = tmp_path / "zipped"
    directory.mkdir()
    prompts, targets, kinds, weights, complete = mixed_pairs(3, 6)
    plain = write_pairs(tmp_path / "plain.npz", prompts, targets, kinds, weights, complete)
    with np.load(plain) as npz:
        np.savez_compressed(directory / SPLITS["train"], **{name: npz[name] for name in npz.files})
    with zipfile.ZipFile(directory / SPLITS["train"]) as archive:
        assert all(info.compress_type != zipfile.ZIP_STORED for info in archive.infolist())
    (directory / "manifest.json").write_text(json.dumps({SPLITS["train"]: _sha256(directory / SPLITS["train"])}))
    arrays = read_npz(directory / SPLITS["train"], ["prompt_tokens", "missing"])
    assert set(arrays) == {"prompt_tokens"} and not isinstance(arrays["prompt_tokens"], np.memmap)
    read = PairsFolder(directory, "train", WINDOW, EOS, PAD, VOCAB)
    assert [read.prompt(i).tolist() for i in range(6)] == prompts


def test_the_manifest_is_checked(tmp_path):
    directory = write_folder(tmp_path / "f", {"train": mixed_pairs(4, 5)})
    path = directory / SPLITS["train"]
    with pytest.raises(FileNotFoundError, match="no pairs_validation.npz"):
        PairsFolder(directory, "valid", WINDOW, EOS, PAD)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="does not match manifest.json"):
        PairsFolder(directory, "train", WINDOW, EOS, PAD)
    PairsFolder(directory, "train", WINDOW, EOS, PAD, verify=False)   # read anyway when asked not to verify
    (directory / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="no manifest.json"):
        PairsFolder(directory, "train", WINDOW, EOS, PAD)


def test_a_manifest_of_other_special_ids_or_vocabulary_is_refused(tmp_path):
    write_folder(tmp_path / "a", {"train": mixed_pairs(5, 3)}, special=(1, 0))
    with pytest.raises(ValueError, match="<\\|endoftext\\|> = 1"):
        PairsFolder(tmp_path / "a", "train", WINDOW, EOS, PAD)
    write_folder(tmp_path / "b", {"train": mixed_pairs(5, 3)}, vocab=VOCAB * 2)
    with pytest.raises(ValueError, match="vocabulary of 128"):
        PairsFolder(tmp_path / "b", "train", WINDOW, EOS, PAD, VOCAB)


@pytest.mark.parametrize(("change", "message"), [
    (lambda p, t, k, c: (p, t, [4, 0], c), "kinds other than 0..3"),
    (lambda p, t, k, c: ([[], [5]], t, k, c), "empty prompts"),
    (lambda p, t, k, c: ([[4, EOS], [5]], t, k, c), "prompt of pair 0 holds 0"),
    (lambda p, t, k, c: (p, [[4], [5, PAD]], k, c), "target of pair 1 holds 1"),
    (lambda p, t, k, c: ([[4], [VOCAB]], t, k, c), "outside the vocabulary"),
    (lambda p, t, k, c: (p, [[4], [5] * (WINDOW + 1)], k, [1, 0]), "whole number of 16-token windows"),
])
def test_bad_pairs_are_refused(tmp_path, change, message):
    prompts, targets, kinds, complete = change([[4], [5]], [[6], [7]], [0, 3], [1, 1])
    write_folder(tmp_path / "f", {"train": (prompts, targets, kinds, [1.0, 1.0], complete)})
    with pytest.raises(ValueError, match=message):
        PairsFolder(tmp_path / "f", "train", WINDOW, EOS, PAD, VOCAB)


def test_the_run_can_require_its_tokenizer(tmp_path):
    """With an expected tokenizer SHA-256 (data.pairs_v2.tokenizer_sha256) a manifest recording another, or none, is
    refused; the same one passes (case aside)."""
    write_folder(tmp_path / "a", {"train": mixed_pairs(6, 3)})
    assert read(tmp_path / "a", tokenizer_sha256="A" * 64).tokenizer_sha256 == TOKENIZER_SHA256
    with pytest.raises(ValueError, match="pairs of another tokenizer"):
        read(tmp_path / "a", tokenizer_sha256="b" * 64)
    write_folder(tmp_path / "b", {"train": mixed_pairs(6, 3)}, tokenizer_sha256=None)
    read(tmp_path / "b")                                       # not required: read
    with pytest.raises(ValueError, match="records no tokenizer SHA-256"):
        read(tmp_path / "b", tokenizer_sha256=TOKENIZER_SHA256)


def test_file_start_gives_a_continuation_pair_the_file_head(tmp_path):
    """The optional per-pair `file_start`: a continuation pair with 1 starts after one EOS, with 0 (or without the
    column) after nothing; other kinds keep their `file` head."""
    pairs = ([[5], [6], [7]], [[8], [9], [10]], [2, 2, 0], [1.0] * 3, [1] * 3)
    write_folder(tmp_path / "with", {"train": pairs}, file_start={"train": [1, 0, 0]})
    write_folder(tmp_path / "without", {"train": pairs})
    shape = shape_of()
    with_column, without = read(tmp_path / "with"), read(tmp_path / "without")
    assert with_column.file_start.tolist() == [True, False, False] and without.file_start is None
    assert [pair_text(with_column, i, shape)[0].tolist() for i in range(3)] == [[EOS, 5], [6], [EOS, 7]]
    assert [pair_text(without, i, shape)[0].tolist() for i in range(3)] == [[5], [6], [EOS, 7]]
    assert FolderPlan(with_column, shape).raw.tolist() == [2, 1, 2]
    write_folder(tmp_path / "bad", {"train": pairs}, file_start={"train": [2, 0, 0]})
    with pytest.raises(ValueError, match="file_start must be 3 uint8 entries of 0 or 1"):
        read(tmp_path / "bad")


# --- a pair as examples ----------------------------------------------------------------------------------------------


def test_a_pair_is_its_head_and_prompt_then_its_target_windows(tmp_path):
    """Head per kind, the target with its end token padded to whole windows, the target that goes on as whole windows
    without an end token, the empty complete target as one window [EOS, pad ...]; the text holds the windows but the
    last."""
    prompts = [[5, 6, 7], [8], [9, 10], [11]]
    targets = [[20] * (WINDOW + 3), [21] * (2 * WINDOW), [], [22] * (WINDOW - 1)]
    write_folder(tmp_path / "f", {"train": (prompts, targets, [0, 3, 2, 1], [1.0] * 4, [1, 0, 1, 1])})
    folder = read(tmp_path / "f")
    shape = shape_of()
    text, windows, stream = pair_text(folder, 0, shape)
    assert stream == 4 and text.tolist() == [EOS, 5, 6, 7] + [20] * WINDOW
    assert windows.reshape(-1).tolist() == [20] * (WINDOW + 3) + [EOS] + [PAD] * (WINDOW - 4)
    text, windows, _ = pair_text(folder, 1, shape)
    assert text.tolist()[:2] == [EOS, 8] and windows.reshape(-1).tolist() == [21] * (2 * WINDOW)   # goes on: no EOS
    text, windows, _ = pair_text(folder, 2, shape)
    assert text.tolist() == [9, 10] and windows.tolist() == [[EOS] + [PAD] * (WINDOW - 1)]   # continuation: none
    _, windows, _ = pair_text(folder, 3, shape)
    assert windows.tolist() == [[22] * (WINDOW - 1) + [EOS]]                                 # exactly one window
    plan = FolderPlan(folder, shape)
    assert plan.target_windows.tolist() == [2, 2, 1, 1] and plan.raw.tolist() == [4 + WINDOW, 2 + WINDOW, 2, 2]
    assert plan.segments(0) == (Segment(0, 4 + WINDOW, (3, 3 + WINDOW), (0, 1)),) and not plan.cut.any()


def test_packing_lays_out_raw_docs_ctx_end_padding_and_absent_windows(tmp_path):
    """Pairs one after another: raw = stream + the target windows before the last, ctx_end of window k = the stream's
    last raw index + window x k, the segment's slot as its doc id, padding doc -1 with the pad id, absent slots -1."""
    write_folder(tmp_path / "f", {"train": ([[5, 6, 7], [8, 9]], [[20] * (WINDOW + 3), [30, 31]], [0, 3],
                                            [1.0, 1.0], [1, 1])})
    plan = FolderPlan(read(tmp_path / "f"), shape_of(seq_len=48, windows=4))
    batch = pack_sequences([plan], [[(0, 0, 0), (0, 1, 0)], []])
    first = [EOS, 5, 6, 7] + [20] * WINDOW             # stream, then target window 0 (window 1 is the last)
    second = [EOS, 8, 9]
    used = len(first) + len(second)
    assert batch.raw[0].tolist() == first + second + [PAD] * (48 - used)
    assert batch.raw_doc[0].tolist() == [0] * len(first) + [1] * len(second) + [PAD_DOC] * (48 - used)
    assert batch.ctx_end[0].tolist() == [3, 3 + WINDOW, len(first) + 2, ABSENT]
    assert batch.windows[0, 0].tolist() == [20] * WINDOW
    assert batch.windows[0, 1].tolist() == [20] * 3 + [EOS] + [PAD] * (WINDOW - 4)
    assert batch.windows[0, 2].tolist() == [30, 31, EOS] + [PAD] * (WINDOW - 3)
    assert batch.windows[0, 3].tolist() == [PAD] * WINDOW
    assert batch.kind[0].tolist() == [0, 0, 3, -1] and batch.part[0].tolist() == [0, 1, 0, -1]
    assert batch.pair[0].tolist() == [0, 0, 1, -1] and batch.folder[0].tolist() == [0, 0, 0, -1]
    assert batch.ctx_end[1].tolist() == [ABSENT] * 4 and batch.raw_doc[1].eq(PAD_DOC).all()   # an empty sequence
    layout = batch.layout(LEVELS)
    mask = layout.dense_mask()[0, 0]
    for slot, seen in ((0, [EOS, 5, 6, 7]), (1, first), (2, second)):
        row = layout.raw_length + slot * layout.code_length
        assert batch.raw[0, mask[row, :layout.raw_length]].tolist() == seen
    assert len(batch.tensors()) == 5 and batch.tensors()[4] is None


def test_segments_follow_the_runtimes_fit_append_and_slide():
    """`plan_segments` by hand (capacity 8, slide 3, window 4): the stream keeps its last 8 tokens; each window is
    appended; a stream over 8 tokens drops 3 at a time (as many as needed); windows from one stream start share a
    segment."""
    shape = shape_of(window=4, seq_len=8, windows=8, max_context=12, slide_tokens=3)
    assert (shape.capacity, shape.slide) == (8, 3)
    # stream 5, three windows: text 0..12; window 0 from [0, 5); window 1 from [0, 9) -> 9 > 8: drop 3 -> [3, 9);
    # window 2 from [3, 13) -> 10 > 8: drop 3 -> [6, 13)
    assert plan_segments(5, 3, shape) == (Segment(0, 5, (4,), (0,)), Segment(3, 9, (5,), (1,)),
                                          Segment(6, 13, (6,), (2,)))
    # a long stream is cut to its last 8, then 2 windows: [2, 10), then [2, 14) -> 12 > 8: drop 6 -> [8, 14)
    assert plan_segments(10, 2, shape) == (Segment(2, 10, (7,), (0,)), Segment(8, 14, (5,), (1,)))
    assert plan_segments(3, 2, shape) == (Segment(0, 7, (2, 6), (0, 1)),)                 # fits: one segment


def test_segment_rules_against_the_runtime(tmp_path, vqvae):
    """For pairs of many shapes, the stream each window is written from (a segment's tokens up to the window's
    ctx_end) is the runtime's stream before that window: `fit_ids`, then `append` with its slide."""
    model = make_model(vqvae, dtype=torch.float32)
    write_folder(tmp_path / "f", {"train": mixed_pairs(7, 30)})
    folder = read(tmp_path / "f")
    shape = shape_of(seq_len=512, windows=8, max_context=40 + WINDOW, slide_tokens=12)
    plan = FolderPlan(folder, shape)
    assert (plan.segment_count > 1).any() and plan.cut.any()
    generator = RepoGenerator(model, max_context=shape.max_context, slide_tokens=12)
    for index in range(len(folder)):
        text, windows, length = pair_text(folder, index, shape)
        streams = {}
        for segment in plan.segments(index):
            for local_end, part in zip(segment.ends, segment.parts, strict=True):
                streams[part] = text[segment.start:segment.start + local_end + 1].tolist()
        stream = torch.tensor([generator.fit_ids(text[:length].tolist())[0]])
        state = generator.prefill(stream)
        for part in range(len(windows)):
            if part:
                state = generator.append(state, torch.as_tensor(windows[part - 1])[None])
            assert state.tokens[0].tolist() == streams[part], (index, part)


def test_a_segment_wider_than_a_sequence_is_refused(tmp_path):
    write_folder(tmp_path / "f", {"train": ([[5]], [[6] * (3 * WINDOW)], [0], [1.0], [1])})   # 4 windows
    folder = read(tmp_path / "f")
    with pytest.raises(ValueError, match="more windows written from one stream than the 3"):
        FolderPlan(folder, shape_of(windows=3))
    plan = FolderPlan(folder, shape_of(seq_len=32, windows=3))     # capacity and slide 32: two segments of 2 windows
    assert [segment.windows for segment in plan.segments(0)] == [2, 2]


# --- sampling and updates ---------------------------------------------------------------------------------------------


def source_of(folders, mix, seed=7, sequences=6, draw_margin=0.05, **shape):
    return PairsV2Source(folders, mix, shape_of(**shape), seed=seed, sequences_per_update=sequences,
                         draw_margin=draw_margin)


def test_updates_are_full_deterministic_and_resumable(folder):
    """An update depends on (seed, step) only: a fresh source gives the same sequences, whatever came before; other
    steps or seeds give others. Every sequence is filled within its limits."""
    source = source_of([folder], [1.0])
    first = [source.update(step)[0] for step in range(4)]
    fresh = source_of([folder], [1.0])
    assert fresh.update(3)[0] == first[3] and fresh.update(0)[0] == first[0]
    assert first[1] != first[2]
    assert source_of([folder], [1.0], seed=8).update(0)[0] != first[0]
    plan = source.plans[0]
    for sequences in first:
        for members in sequences:
            sizes = [plan.sizes(i)[segment] for _, i, segment in members]
            assert sum(raw for raw, _ in sizes) <= source.shape.seq_len
            assert sum(windows for _, windows in sizes) <= source.shape.windows
    stats = source.update_stats(0)
    assert stats["pairs"] == sum(1 for members in first[0] for _, _, segment in members if segment == 0)
    assert abs(stats["candidates"] - source.draw_budget) <= len(source.streams) and stats["window_fill"] > 0.6


def test_every_pair_comes_once_per_epoch(tmp_path):
    """Sampling without replacement: each stream (folder, kind) is read through a seeded permutation per epoch, so
    the candidates of consecutive updates cover every pair of a stream once before any comes again; epochs differ."""
    rng = np.random.default_rng(10)
    count = 50
    write_folder(tmp_path / "f", {"train": ([tokens(rng, 3) for _ in range(count)], [[5]] * count,
                                            [0] * 30 + [1] * 20, [1.0] * count, [1] * count)})
    source = source_of([read(tmp_path / "f")], [1.0], sequences=2, seq_len=64, windows=4)
    seen = {0: [], 1: []}
    for step in range(40):
        for _, index in source._candidates(step):
            seen[0 if index < 30 else 1].append(index)
    for kind, size in ((0, 30), (1, 20)):
        stream = seen[kind]
        # candidates within an update are shuffled together, so count by whole epochs: no pair twice in an epoch
        epochs = len(stream) // size
        assert epochs >= 2
        counts = np.bincount(np.asarray(stream[:epochs * size]) - (0 if kind == 0 else 30), minlength=size)
        assert counts.min() >= epochs - 1 and counts.max() <= epochs + 1
    passes = source.stream_passes(39)
    assert set(passes) == {"f/function", "f/repair"} and abs(passes["f/function"] - passes["f/repair"]) < 0.2
    first, second = source._permutation(0, 0), source._permutation(0, 1)
    assert sorted(first.tolist()) == list(range(30)) and first.tolist() != second.tolist()
    assert source_of([read(tmp_path / "f")], [1.0], sequences=2, seq_len=64, windows=4)._permutation(0, 1).tolist() \
        == second.tolist()


def test_the_mix_of_folders_and_each_folders_own_weights(tmp_path):
    """Folders are drawn by the mix; within a folder, kinds by their share of its weight (weight 0: never)."""
    rng = np.random.default_rng(9)
    a = write_folder(tmp_path / "a", {"train": ([tokens(rng, 3) for _ in range(30)], [[5]] * 30,
                                                [0] * 10 + [1] * 10 + [2] * 10, [3.0] * 10 + [1.0] * 10 + [0.0] * 10,
                                                [1] * 30)})
    b = write_folder(tmp_path / "b", {"train": ([tokens(rng, 3) for _ in range(4)], [[6]] * 4, [3] * 4, [1.0] * 4,
                                                [1] * 4)})
    folders = [read(path) for path in (a, b)]
    source = source_of(folders, [0.6, 0.4], sequences=16, seq_len=256, windows=16)
    counts = np.zeros((2, 30))
    for step in range(60):
        for members in source.update(step)[0]:
            for number, index, _ in members:
                counts[number, index] += 1
    shares = counts.sum(axis=1) / counts.sum()
    assert abs(shares[0] - 0.6) < 0.02
    assert counts[0, 20:].sum() == 0
    assert abs(counts[0, :10].sum() / counts[0, :20].sum() - 0.75) < 0.03
    assert counts[1, :4].max() - counts[1, :4].min() <= 0.1 * counts[1, :4].mean() + 2   # once per epoch each
    only_a = source_of(folders, [1.0, 0.0]).update(0)[0]
    assert only_a and all(number == 0 for members in only_a for number, _, _ in members)


def test_unequal_weights_within_a_kind_order_the_epoch_without_repeats(tmp_path):
    rng = np.random.default_rng(11)
    write_folder(tmp_path / "f", {"train": ([tokens(rng, 3) for _ in range(40)], [[5]] * 40, [0] * 40,
                                            [10.0] * 20 + [1.0] * 20, [1] * 40)})
    source = source_of([read(tmp_path / "f")], [1.0])
    order = source._permutation(0, 0)
    assert sorted(order.tolist()) == list(range(40))
    assert np.mean(order[:20] < 20) > 0.7       # heavy pairs come early in an epoch


def test_skips_unused_candidates_and_overflow_are_counted(tmp_path):
    """A candidate that fits nowhere is skipped; candidates left when every sequence is full are unused; when the
    candidates run out first, the update is completed with draws with replacement (overflow)."""
    write_folder(tmp_path / "f", {"train": ([[5] * 39, [6]] * 4, [[7], [8]] * 4, [0, 1] * 4, [1.0] * 8, [1] * 8)})
    folder = read(tmp_path / "f")
    source = source_of([folder], [1.0], sequences=2, seq_len=64, windows=8, draw_margin=0.5)
    stats = source.update_stats(0)
    assert abs(stats["candidates"] - source.draw_budget) <= 2 and stats["skipped"] + stats["unused"] > 0
    starved = source_of([folder], [1.0], sequences=2, seq_len=64, windows=8)
    starved.draw_budget = 2
    stats = starved.update_stats(0)
    assert stats["candidates"] == 2 and stats["overflow"] > 0 and stats["window_fill"] > 0.5
    assert starved.update(0) == starved.update(0)


def test_micro_batches_and_processes_cut_the_same_update(folder):
    """The rows of an update are the same however they are cut: micro-batch m of b rows on process r of N holds
    sequences (m N + r) b .. + b; update_windows is the whole update's count of present windows."""
    source = source_of([folder], [1.0], sequences=8)
    whole = source.batch(5, 0, 8)
    cuts = [source.batch(5, micro, 2, rank, 2) for micro in range(2) for rank in range(2)]
    assert torch.equal(torch.cat([b.raw for b in cuts]), whole.raw)
    assert torch.equal(torch.cat([b.ctx_end for b in cuts]), whole.ctx_end)
    assert torch.equal(torch.cat([b.windows for b in cuts]), whole.windows)
    total = int(whole.present.sum())
    assert total == source.update_windows(5) and all(b.update_windows == total for b in cuts)
    assert sum(int(b.present.sum()) for b in cuts) == total
    with pytest.raises(ValueError, match="past the 8 sequences"):
        source.batch(5, 2, 2, 0, 2)


def test_the_update_plan_and_the_loss_scale(folder):
    """sequences_per_update = micro-batches x rows x processes, else refused; the loss scale makes the sum over every
    process's micro-batches of (window cross-entropy sums x scale), averaged over processes as DDP does, the mean over
    the update's present windows."""
    source = source_of([folder], [1.0], sequences=8)
    source.check_update_plan(batch_size=2, micro_batches=2, world_size=2)
    with pytest.raises(ValueError, match="holds 8 sequences, the batch plan reads 6"):
        source.check_update_plan(batch_size=3, micro_batches=1, world_size=2)
    world = 2
    cross_entropy = {}                                     # a made-up loss per window: its pair index + its part
    per_process = []
    for rank in range(world):
        total = 0.0
        for micro in range(2):
            batch = source.batch(1, micro, 2, rank, world)
            values = (batch.pair + batch.part).double() * batch.present
            for row, slot in torch.nonzero(batch.present).tolist():
                cross_entropy[(rank, micro, row, slot)] = float(values[row, slot])
            total += float(values.sum()) * loss_scale(batch, world)
        per_process.append(total)
    ddp = sum(per_process) / world
    assert ddp == pytest.approx(sum(cross_entropy.values()) / len(cross_entropy))
    evaluation = next(source.evaluation_batches(2))
    with pytest.raises(ValueError, match="needs a training batch"):
        loss_scale(evaluation)


def test_evaluation_batches_hold_every_pair_once_in_order(folder):
    source = source_of([folder], [1.0])
    seen = []
    for batch in source.evaluation_batches(batch_size=3):
        first = batch.present & (batch.part == 0)
        for row in range(batch.raw.shape[0]):
            seen += batch.pair[row][first[row]].tolist()
        assert batch.update_windows is None
        assert set(batch.kind[batch.present].tolist()) <= set(range(len(KINDS)))
    assert seen == list(range(len(folder)))
    spread = [i for members in source.evaluation_sequences(max_pairs=5) for _, i, segment in members if segment == 0]
    assert spread == folder.evaluation_indices(5).tolist() and len(spread) == 5


# --- config -----------------------------------------------------------------------------------------------------------


def test_the_config_block(tmp_path):
    complete = complete_pairs_v2_block({"root": str(tmp_path)})
    assert complete_pairs_v2_block(OmegaConf.create({"root": str(tmp_path)})) == complete
    assert complete["mix"] == DEFAULT_MIX and complete["heads"] == DEFAULT_HEADS
    assert set(complete) == set(PAIRS_V2_DEFAULTS) and complete["tokenizer_sha256"] is None
    assert complete_pairs_v2_block({"root": "x", "heads": {"continuation": "file"}})["heads"]["continuation"] == "file"
    with pytest.raises(ValueError, match="does not take"):
        complete_pairs_v2_block({"root": "x", "nonsense": 1})
    with pytest.raises(ValueError, match="no folder for m21"):
        complete_pairs_v2_block({})
    with pytest.raises(ValueError, match="one of"):
        complete_pairs_v2_block({"root": "x", "heads": {"repair": "repo"}})
    with pytest.raises(ValueError, match="unknown kinds"):
        complete_pairs_v2_block({"root": "x", "heads": {"essay": "file"}})
    with pytest.raises(ValueError, match="not all 0"):
        complete_pairs_v2_block({"root": "x", "mix": {"m21": 0.0}})


def test_open_pairs_v2_reads_the_folders_of_a_split(tmp_path):
    write_folder(tmp_path / "m21", {"validation": mixed_pairs(10, 6, long_prompts=False)})
    write_folder(tmp_path / "commitpack", {"validation": mixed_pairs(11, 4, long_prompts=False)})
    block = {"root": str(tmp_path), "mix": {"m21": 0.7, "commitpack": 0.3, "fnpairs": 0.0}, "seq_len": 128,
             "windows": 8, "slide_tokens": 32, "tokenizer_sha256": TOKENIZER_SHA256}
    source = open_pairs_v2(block, "valid", window=WINDOW, eos=EOS, pad=PAD, vocab_size=VOCAB, seed=3,
                           sequences_per_update=4)
    assert [f.name for f in source.folders] == ["m21", "commitpack"] and np.allclose(source.mix, [0.7, 0.3])
    assert source.shape.heads == ("file", "file", "none", "file") and source.shape.slide_tokens == 32
    assert "m21/validation: 6 pairs" in source.summary()
    assert source.batch(0, 0, 4).raw.shape == (4, 128)
    with pytest.raises(ValueError, match="pairs of another tokenizer"):
        open_pairs_v2({**block, "tokenizer_sha256": "c" * 64}, "valid", window=WINDOW, eos=EOS, pad=PAD)


def test_document_positions_restart_at_every_document():
    raw_doc = torch.tensor([[0, 0, 0, 1, 1, -1, -1], [5, 5, 5, 5, 5, 5, 5]])
    assert document_positions(raw_doc).tolist() == [[0, 1, 2, 0, 1, 0, 1], [0, 1, 2, 3, 4, 5, 6]]
    ctx_end = torch.tensor([[2, 4], [3, -1]])
    restarted = build_layout(raw_doc, ctx_end, LEVELS, WINDOW, restart_positions=True)
    plain = build_layout(raw_doc, ctx_end, LEVELS, WINDOW)
    assert torch.equal(restarted.doc, plain.doc) and torch.equal(restarted.limit, plain.limit)
    assert torch.equal(restarted.positions[1], plain.positions[1])        # one document from 0: the same
    assert restarted.positions[0, :7].tolist() == [0, 1, 2, 0, 1, 0, 1]
    code = restarted.positions[0, 7:].view(2, -1)
    alone = build_layout(torch.zeros(1, 2, dtype=torch.long), torch.tensor([[1]]), LEVELS, WINDOW).positions
    assert torch.equal(code[1], alone[2:])                               # window after doc 1's r_1 sits as if alone


# --- against the model ------------------------------------------------------------------------------------------------


def packed_logits(model, vqvae, batch, attention, dtype):
    """The training forward of a packed batch, teacher-forced on the clean codes of its windows (what the trainer
    computes before corruption): logits [batch, W, TOTAL, CODEBOOK], the codes, the code inputs and the layout.

    The code inputs are made one window at a time: the compressor computes them in FP32, and its rounding depends on
    how many windows go through at once (measured on the tiny compressor: 6e-7 between 24 windows and 1), while the
    runtime makes them for one window. So the runtime comparison sees the same inputs; the packing is what it tests."""
    count, slots, width = batch.windows.shape
    codes = encode_codes(vqvae, batch.windows.reshape(count * slots, width)).view(count, slots, -1)
    inputs = torch.cat([code_inputs_from_codes(vqvae, window[None, None])
                        for window in codes.reshape(count * slots, -1)])
    inputs = inputs.view(count, slots, *inputs.shape[2:]).to(dtype)
    layout = batch.layout(LEVELS, model.positions)
    with torch.no_grad():
        return model(batch.raw, inputs, layout, attention=attention), codes, inputs, layout


@pytest.mark.parametrize("variant", ["baseline", "centres"])
@pytest.mark.parametrize(("attention", "dtype", "atol"), [("dense", torch.float64, FP64_ATOL),
                                                          ("flex", torch.float32, FP32_ATOL)])
def test_a_packed_window_gets_the_runtimes_logits(tmp_path, vqvae, variant, attention, dtype, atol):
    """Every window of every pair packed into training sequences (several segments per sequence, multi-window targets,
    cut prompts, windows that slide, both heads): the logits of every level, level 0 included, equal the runtime's for
    the pair, teacher-forced: `fit_ids` of its head and prompt, `prefill`, and for window k the target windows before
    it appended (with the runtime's own slide) as generation appends them."""
    model = make_model(vqvae, dtype=dtype, positions=variant)
    write_folder(tmp_path / "f", {"train": mixed_pairs(12, 14)})
    folder = read(tmp_path / "f")
    shape = shape_of(seq_len=160, windows=8, max_context=40 + WINDOW, slide_tokens=12)   # capacity 40, slide 12
    source = PairsV2Source([folder], [1.0], shape)
    plan = source.plans[0]
    assert (plan.segment_count > 1).any() and (plan.stream_lengths > shape.capacity).any()
    assert (plan.target_windows > 1).any() and (folder.kind == 2).any()
    generator = RepoGenerator(model, max_context=shape.max_context, slide_tokens=12)
    checked = set()
    for batch in source.evaluation_batches(batch_size=3):
        assert (batch.raw_doc.amax(dim=1) > 0).any()                    # segments share sequences
        logits, codes, _, _ = packed_logits(model, vqvae, batch, attention, dtype)
        for row in range(batch.raw.shape[0]):
            for slot in torch.nonzero(batch.present[row]).flatten().tolist():
                index, part = int(batch.pair[row, slot]), int(batch.part[row, slot])
                text, windows, length = pair_text(folder, index, shape)
                state = generator.prefill(torch.tensor([generator.fit_ids(text[:length].tolist())[0]]))
                for earlier in range(part):
                    state = generator.append(state, torch.as_tensor(windows[earlier])[None])
                result = generator.write_window(state, codes=codes[row, slot][None])
                got = torch.cat(result.logits, dim=1)[0]
                torch.testing.assert_close(got, logits[row, slot], atol=atol, rtol=0)
                checked.add((index, part))
    assert checked == {(i, k) for i in range(len(folder)) for k in range(int(plan.target_windows[i]))}


@pytest.mark.parametrize("attention", ["dense", "flex"])
def test_pairs_in_one_sequence_do_not_see_each_other(tmp_path, vqvae, attention):
    """Leakage, on packed training batches: changing the tokens of every other document (other pairs, other segments,
    the padding), the code inputs of every other window, or the document's own tokens after ctx_end leaves all of a
    window's logits bit-identical, level 0 included. Changing r_ctx_end does change them (the test can fail)."""
    model = make_model(vqvae)
    write_folder(tmp_path / "f", {"train": mixed_pairs(13, 30)})
    folder = read(tmp_path / "f")
    source = source_of([folder], [1.0], sequences=2, seq_len=128, windows=8)
    generator = torch.Generator().manual_seed(14)
    for step in range(2):
        batch = source.batch(step, 0, 2)
        base, _, inputs, layout = packed_logits(model, vqvae, batch, attention, torch.float64)

        def forward(raw, code_inputs, layout=layout):
            with torch.no_grad():
                return model(raw, code_inputs, layout, attention=attention)

        for row in range(2):
            assert int(batch.raw_doc[row].max()) >= 1                     # at least two documents in the sequence
            for slot in torch.nonzero(batch.present[row]).flatten().tolist():
                end = int(batch.ctx_end[row, slot])
                doc = int(batch.raw_doc[row, end])
                others = batch.raw_doc[row] != doc
                changed = batch.raw.clone()
                changed[row, others] = torch.randint(2, VOCAB, (int(others.sum()),), generator=generator)
                assert torch.equal(forward(changed, inputs)[row, slot], base[row, slot])
                later = torch.zeros_like(others)
                later[end + 1:] = True
                changed = batch.raw.clone()
                changed[row, later] = torch.randint(2, VOCAB, (int(later.sum()),), generator=generator)
                assert torch.equal(forward(changed, inputs)[row, slot], base[row, slot])
                other_slots = [s for s in range(inputs.shape[1]) if s != slot]
                changed_inputs = inputs.clone()
                changed_inputs[row, other_slots] = torch.randn_like(changed_inputs[row, other_slots])
                assert torch.equal(forward(batch.raw, changed_inputs)[row, slot], base[row, slot])
                changed = batch.raw.clone()
                changed[row, end] = 2 + (int(batch.raw[row, end]) - 1) % (VOCAB - 2)
                moved = (forward(changed, inputs)[row, slot] - base[row, slot]).abs().amax(dim=-1)
                assert bool((moved > 0).all()), "a level of the window does not see r_ctx_end"


def test_codes_of_packed_windows_are_the_compressors_codes_of_the_fitted_targets(tmp_path, vqvae):
    write_folder(tmp_path / "f", {"train": mixed_pairs(15, 8)})
    folder = read(tmp_path / "f")
    batch = source_of([folder], [1.0], sequences=2).batch(0, 0, 2)
    row, slot = map(int, torch.nonzero(batch.present)[0])
    windows = folder.fitted_target(int(batch.pair[row, slot]))
    expected = encode_codes(vqvae, torch.as_tensor(windows[int(batch.part[row, slot])])[None])
    got = encode_codes(vqvae, batch.windows[row, slot][None])
    assert torch.equal(got, expected) and got.shape[-1] == TOTAL and int(got.max()) < CODEBOOK
