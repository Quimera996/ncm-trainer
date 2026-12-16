import numpy as np
import pytest

from conftest import EOS, PAD, WINDOW
from ncm_train.data import TokenWindows, WindowSpec, open_tokens, open_windows, story_offsets_from_eos


def windows_of(dataset, mode, short_stories="skip"):
    spec = WindowSpec(length=WINDOW, mode=mode, short_stories=short_stories, pad_token_id=PAD)
    return TokenWindows(dataset["train_tokens"], spec, dataset["train_offsets"])


def test_bin_is_read_as_uint16_memmap(dataset):
    tokens = open_tokens(dataset["data"]["train_bin"], "uint16")
    assert isinstance(tokens, np.memmap)
    assert np.array_equal(tokens, dataset["train_tokens"])


def test_offsets_are_recovered_from_end_of_story_tokens(dataset):
    assert np.array_equal(story_offsets_from_eos(dataset["train_tokens"], EOS), dataset["train_offsets"])
    assert np.array_equal(story_offsets_from_eos(dataset["train_tokens"], EOS, chunk=97), dataset["train_offsets"])


def test_story_start_skip_gives_the_opening_of_every_long_story(dataset):
    tokens, offsets = dataset["train_tokens"], dataset["train_offsets"]
    long_starts = offsets[:-1][np.diff(offsets) >= WINDOW]
    windows = windows_of(dataset, "story_start", "skip")
    assert len(windows) == len(long_starts) < len(offsets) - 1
    batch = windows.get(np.arange(len(windows)))
    assert batch.shape == (len(long_starts), WINDOW) and batch.dtype == np.int64
    for row, start in zip(batch, long_starts, strict=True):
        assert np.array_equal(row, tokens[start : start + WINDOW])
    # a window never reaches past its own story: an end-of-story token can only be the last token
    assert not (batch[:, :-1] == EOS).any()


def test_story_start_pad_fills_short_stories_with_the_pad_token(dataset):
    tokens, offsets = dataset["train_tokens"], dataset["train_offsets"]
    windows = windows_of(dataset, "story_start", "pad")
    assert len(windows) == len(offsets) - 1
    lengths = np.diff(offsets)
    short = int(np.flatnonzero(lengths < WINDOW)[0])
    row = windows.get(np.array([short]))[0]
    assert np.array_equal(row[: lengths[short]], tokens[offsets[short] : offsets[short + 1]])
    assert (row[lengths[short] :] == PAD).all()
    last = windows.get(np.array([len(windows) - 1]))[0]  # the last story must not read past the stream
    assert last.shape == (WINDOW,)


def test_story_start_continue_runs_into_the_next_story(dataset):
    tokens, offsets = dataset["train_tokens"], dataset["train_offsets"]
    windows = windows_of(dataset, "story_start", "continue")
    short = int(np.flatnonzero(np.diff(offsets) < WINDOW)[0])
    row = windows.get(np.array([short]))[0]
    assert np.array_equal(row, tokens[offsets[short] : offsets[short] + WINDOW])
    assert (row[:-1] == EOS).any()


def test_stream_modes(dataset):
    tokens = dataset["train_tokens"]
    chunks = windows_of(dataset, "stream_chunks")
    assert len(chunks) == len(tokens) // WINDOW
    assert np.array_equal(chunks.get(np.array([3]))[0], tokens[3 * WINDOW : 4 * WINDOW])
    anywhere = windows_of(dataset, "stream_random")
    assert len(anywhere) == len(tokens) - WINDOW + 1
    assert np.array_equal(anywhere.get(np.array([len(anywhere) - 1]))[0], tokens[-WINDOW:])


def test_training_batches_depend_only_on_seed_step_and_micro_batch(dataset):
    windows = windows_of(dataset, "story_start")
    first = windows.sample(seed=7, step=3, micro=1, batch_size=8)
    assert first.shape == (8, WINDOW)
    assert np.array_equal(first, windows.sample(seed=7, step=3, micro=1, batch_size=8))
    assert not np.array_equal(first, windows.sample(seed=7, step=3, micro=0, batch_size=8))
    assert not np.array_equal(first, windows.sample(seed=7, step=4, micro=1, batch_size=8))
    assert not np.array_equal(first, windows.sample(seed=8, step=3, micro=1, batch_size=8))


def test_validation_windows_come_in_order_once(dataset):
    windows = windows_of(dataset, "story_start")
    batches = list(windows.in_order(batch_size=5, max_windows=12))
    assert [len(b) for b in batches] == [5, 5, 2]
    assert np.array_equal(np.concatenate(batches), windows.get(np.arange(12)))
    assert sum(len(b) for b in windows.in_order(batch_size=64)) == len(windows)


def test_open_windows_reads_the_data_block(dataset):
    from omegaconf import OmegaConf

    data = OmegaConf.create(dataset["data"])
    train = open_windows(data, "train", WINDOW)
    valid = open_windows(data, "valid", WINDOW)  # no offsets file: found from the end-of-story tokens
    assert len(train) == len(windows_of(dataset, "story_start"))
    assert len(valid) > 0 and valid.get(np.array([0])).shape == (1, WINDOW)


def test_bad_settings_are_rejected(dataset):
    with pytest.raises(ValueError, match="window.mode"):
        WindowSpec(length=WINDOW, mode="sliding")
    with pytest.raises(ValueError, match="pad_token_id"):
        WindowSpec(length=WINDOW, mode="story_start", short_stories="pad")
    with pytest.raises(ValueError, match="offsets"):
        TokenWindows(dataset["train_tokens"], WindowSpec(length=WINDOW), offsets=None)
    with pytest.raises(ValueError, match="shorter than one window"):
        TokenWindows(dataset["train_tokens"][:5], WindowSpec(length=WINDOW, mode="stream_chunks"))


def test_the_evaluation_set_of_stream_random_steps_by_the_window_length(dataset):
    """Windows of this mode start at every token; taken in order they would be the same text again."""
    tokens = dataset["train_tokens"]
    anywhere, chunks = windows_of(dataset, "stream_random"), windows_of(dataset, "stream_chunks")
    assert np.array_equal(anywhere.evaluation_indices(4), [0, WINDOW, 2 * WINDOW, 3 * WINDOW])
    batches = list(anywhere.in_order(batch_size=3, max_windows=7))
    assert [len(b) for b in batches] == [3, 3, 1]
    assert np.array_equal(np.concatenate(batches), tokens[: 7 * WINDOW].reshape(7, WINDOW))
    everything = np.concatenate(list(anywhere.in_order(batch_size=64)))  # 0 = all: one pass over the stream
    assert len(everything) == len(range(0, len(tokens) - WINDOW + 1, WINDOW))
    assert np.array_equal(everything[: len(chunks)], chunks.get(np.arange(len(chunks))))
    assert np.array_equal(chunks.evaluation_indices(3), [0, 1, 2])
    # training still draws from every position
    rng = np.random.default_rng(np.random.SeedSequence([7, 0, 0, 0]))
    drawn = rng.integers(0, len(anywhere), size=64)
    assert np.array_equal(anywhere.sample(seed=7, step=0, micro=0, batch_size=64), anywhere.get(drawn))
    assert (drawn % WINDOW != 0).any()


def test_continue_windows_of_the_evaluation_set_do_not_overlap(dataset):
    tokens, offsets = dataset["train_tokens"], dataset["train_offsets"]
    windows = windows_of(dataset, "story_start", "continue")
    every = windows.starts(np.arange(len(windows)))
    assert (np.diff(every) < WINDOW).any(), "taken one after another, windows of short stories overlap"
    picked = windows.evaluation_indices()
    starts = windows.starts(picked)
    assert picked[0] == 0 and (np.diff(starts) >= WINDOW).all(), "each starts at or past the end of the one before"
    assert len(picked) < len(windows)
    # greedy: every story start that was passed over lies inside a window that was taken
    passed_over = np.setdiff1d(np.arange(len(windows)), picked)
    previous = starts[np.searchsorted(starts, every[passed_over], side="right") - 1]
    assert (every[passed_over] < previous + WINDOW).all()
    assert np.array_equal(windows.evaluation_indices(5), picked[:5])
    batches = list(windows.in_order(batch_size=4, max_windows=6))
    assert np.array_equal(np.concatenate(batches), np.stack([tokens[s : s + WINDOW] for s in starts[:6]]))
    # modes whose windows cannot overlap keep all of them
    skipping = windows_of(dataset, "story_start", "skip")
    assert len(skipping.evaluation_indices()) == len(skipping)
    assert len(windows_of(dataset, "story_start", "pad").evaluation_indices()) == len(offsets) - 1


def test_a_stream_that_uses_the_pad_id_is_refused_when_padding_is_on(dataset, tmp_path):
    from omegaconf import OmegaConf

    from ncm_train.data import first_occurrence

    assert first_occurrence(dataset["train_tokens"], PAD) is None
    first_eos = int(np.flatnonzero(dataset["train_tokens"] == EOS)[0])
    assert first_occurrence(dataset["train_tokens"], EOS, chunk=7) == first_eos
    spoiled = dataset["train_tokens"].copy()
    spoiled[100] = PAD  # the text itself uses the id
    spoiled.tofile(tmp_path / "spoiled.bin")
    data = {**dataset["data"], "train_bin": str(tmp_path / "spoiled.bin"),
            "window": {"mode": "story_start", "short_stories": "pad"}}
    with pytest.raises(ValueError, match=r"data.pad_token_id 1 occurs in .*spoiled.bin \(first at position 100\)"):
        open_windows(OmegaConf.create(data), "train", WINDOW)
    open_windows(OmegaConf.create(data), "valid", WINDOW)  # the validation stream is clean
    unpadded = {**data, "window": {"mode": "story_start", "short_stories": "skip"}}
    assert len(open_windows(OmegaConf.create(unpadded), "train", WINDOW)) > 0, "without padding the id is just a token"


def test_the_identity_of_stream_windows_never_lists_their_starts(monkeypatch):
    tokens = np.arange(1000, dtype=np.uint16)
    random = TokenWindows(tokens, WindowSpec(length=16, mode="stream_random"))
    chunks = TokenWindows(tokens, WindowSpec(length=16, mode="stream_chunks"))
    monkeypatch.setattr(TokenWindows, "starts", lambda *a: pytest.fail("starts materialised"))
    first, other = random.identity(), chunks.identity()
    assert first["count"] == 985 and other["count"] == 62 and first["starts_sha256"] != other["starts_sha256"]
    assert TokenWindows(tokens[:999], WindowSpec(length=16, mode="stream_random")).identity()["starts_sha256"] \
        != first["starts_sha256"]


def test_the_identity_of_story_windows_hashes_every_start():
    import hashlib

    tokens = np.ones(100, dtype=np.uint16)
    offsets = np.array([0, 20, 30, 70, 100])
    windows = TokenWindows(tokens, WindowSpec(length=16), offsets)
    expected = hashlib.sha256(np.array([0, 30, 70], dtype="<i8").tobytes()).hexdigest()
    assert windows.identity()["starts_sha256"] == expected
    moved = TokenWindows(tokens, WindowSpec(length=16), np.array([0, 20, 31, 70, 100]))
    assert moved.identity()["starts_sha256"] != expected
