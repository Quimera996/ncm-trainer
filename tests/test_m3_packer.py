"""Chunk 2, the packer core: repo layout, the sequence packer (doc ids, r_0, cuts, no padding), the repo cap."""

from __future__ import annotations

import numpy as np
import pytest

from ncm_train.m3data.order import train_ready_rank
from ncm_train.m3data.packed import Sequence, pieces, raw_stream
from ncm_train.m3data.packer import (
    Piece,
    RepoFile,
    SequencePacker,
    cap_select,
    cap_units,
    capped_runs,
    layout_repo,
    merged_order,
    rerank,
    run_piece,
)

EOS = 0


def make_piece(doc: int, file_lengths: list[int], base: int) -> Piece:
    """A repo-like piece: EOS, then per file `n` tokens and EOS; tokens are unique per doc (base + position)."""
    files = [RepoFile("ruby", 0, i, f"f{i}.rb", "s", np.arange(n, dtype=np.uint16) % 50 + 2) for i, n in
             enumerate(file_lengths)]
    layout = layout_repo(files, EOS, lambda f: None)
    tokens = layout.tokens.copy()
    body = tokens != EOS
    tokens[body] = (base + np.arange(len(tokens))[body]) % 60000 + 2  # unique, never EOS
    return Piece(tokens, doc, EOS, layout.cuts, start=True)


def run_packer(piece_list, length, cut_window):
    packer = SequencePacker(length, cut_window)
    out = []
    for p in piece_list:
        out.extend(packer.add(p))
    out.extend(packer.finish())
    return out, packer.stats


def docs_back(sequences, length, by_doc):
    """Each doc's tokens reassembled from the sequences, in sequence order; a separator folded into a sequence's r_0
    (a true start at a sequence start) is put back in front."""
    got: dict[int, list] = {}
    for s in sequences:
        ids = s.doc_ids()
        assert len(s.tokens) == length
        for k, doc in enumerate(dict.fromkeys(ids.tolist())):
            if k == 0 and doc not in got and by_doc[doc].start:
                assert s.prev == EOS and s.tokens[0] != EOS  # exactly one EOS: the separator is r_0
                got[doc] = [np.asarray([s.prev], np.uint16)]
            got.setdefault(doc, []).append(s.tokens[ids == doc])
    return {d: np.concatenate(v) for d, v in got.items()}


@pytest.fixture
def corpus():
    rng = np.random.default_rng(0)
    out = []
    base = 0
    for doc in range(60):
        lengths = rng.integers(5, 900, size=int(rng.integers(1, 25))).tolist()
        if doc % 13 == 0:
            lengths += [5000, 3000]  # a repo of several sequences
        p = make_piece(doc, lengths, base)
        base += len(p)
        out.append(p)
    return out


@pytest.mark.parametrize("cut_window", [0, 256, 1024])
def test_every_token_once_in_order_no_padding(corpus, cut_window):
    length = 2048
    sequences, stats = run_packer(corpus, length, cut_window)
    total = sum(len(p) for p in corpus)
    assert len(sequences) * length + stats.separators_as_r0 + stats.dropped_tail_tokens == total
    by_doc = {p.doc: p for p in corpus}
    back = docs_back(sequences, length, by_doc)
    for p in corpus:
        if p.doc in back:  # a doc comes back whole and in order, except the tail dropped at the very end
            assert np.array_equal(back[p.doc], p.tokens[: len(back[p.doc])])
    lost = sum(len(p) - len(back.get(p.doc, [])) for p in corpus)
    assert lost == stats.dropped_tail_tokens
    assert stats.separators_as_r0 == sum(1 for p in corpus if p.doc in back) - mid_starts(sequences)


def mid_starts(sequences) -> int:
    """Docs whose first run starts mid-sequence (their separator is a token)."""
    seen, n = set(), 0
    for s in sequences:
        for k, doc in enumerate(s.seg_docs):
            if doc not in seen and k > 0:
                n += 1
            seen.add(doc)
    return n


def test_pure_greedy_is_the_stream(corpus):
    length = 1024
    sequences, _ = run_packer(corpus, length, 0)
    stream = np.concatenate([p.tokens for p in corpus])
    rebuilt, seen = [], set()
    for s in sequences:
        if s.seg_docs[0] not in seen:  # a fresh repo at the sequence start: its separator is r_0
            rebuilt.append(np.asarray([s.prev], np.uint16))
        rebuilt.append(s.tokens)
        seen.update(s.seg_docs)
    rebuilt = np.concatenate(rebuilt)
    assert np.array_equal(rebuilt, stream[: len(rebuilt)])


def test_r0_is_the_real_preceding_token(corpus):
    length = 2048
    sequences, _ = run_packer(corpus, length, 1024)
    by_doc = {p.doc: p for p in corpus}
    seen_upto: dict[int, int] = {}
    for s in sequences:
        ids = s.doc_ids()
        first = int(ids[0])
        start = seen_upto.get(first, 0)
        if start == 0:  # a true start: r_0 is its separator, the tokens begin with the first real token
            assert s.prev == EOS and s.tokens[0] == by_doc[first].tokens[1]
            seen_upto[first] = 1
        else:
            assert s.prev == int(by_doc[first].tokens[start - 1])
        for doc in dict.fromkeys(ids.tolist()):
            seen_upto[doc] = seen_upto.get(doc, 0) + int(np.sum(ids == doc))


def test_cuts_split_at_most_one_doc_per_boundary(corpus):
    length = 2048
    sequences, stats = run_packer(corpus, length, 1024)
    assert stats.aligned_cuts + stats.near_cuts > 0 and stats.filler_pieces > 0
    seen: set[int] = set()
    for s in sequences:
        ids = s.doc_ids()
        for k, (start, doc) in enumerate(zip(s.seg_starts, s.seg_docs, strict=True)):
            if k > 0:
                assert doc not in seen and s.tokens[start] == EOS  # only the first segment continues a doc
            elif doc not in seen:
                assert s.prev == EOS and s.tokens[0] != EOS  # one EOS at a sequence start too: r_0
            seen.add(doc)
        assert ids[0] == s.seg_docs[0]


def test_exact_fillers_give_an_aligned_cut():
    # EOS f(100) EOS f(100) EOS f(100) EOS (cuts at 1, 102, 203); at the sequence start its separator is r_0, so in
    # the sequence the cuts sit at 101 and 202
    big = make_piece(1, [100, 100, 100], 0)
    small = make_piece(2, [28], 1000)  # 30 tokens: fills 232 - 202 exactly
    tail = make_piece(3, [500], 2000)
    packer = SequencePacker(232, cut_window=100, lookahead=2)
    out = [*packer.add(big), *packer.add(small), *packer.add(tail), *packer.finish()]
    assert packer.stats.aligned_cuts == 1
    first, second = out[0], out[1]
    assert first.prev == EOS and first.tokens[0] == big.tokens[1]
    assert first.seg_docs == [1, 2] and first.seg_starts == [0, 202]
    assert first.tokens[202] == EOS  # a filler mid-sequence keeps its separator
    assert second.prev == EOS and second.seg_docs[0] == 1  # the big repo goes on at its third file's start
    assert np.array_equal(second.tokens[: len(big) - 203], big.tokens[203:])


def test_fillers_that_leave_room_give_a_near_cut():
    big = make_piece(1, [100, 100, 100], 0)
    small = make_piece(2, [20], 1000)  # 22 tokens: 8 tokens of room left, taken by the big repo itself
    packer = SequencePacker(232, cut_window=100, lookahead=2)
    out = [*packer.add(big), *packer.add(small), *packer.add(make_piece(3, [500], 2000)), *packer.finish()]
    assert packer.stats.near_cuts == 1
    assert out[0].seg_docs == [1, 2] and out[0].seg_starts == [0, 210]
    assert out[1].prev == int(big.tokens[210]) and np.array_equal(out[1].tokens[:10], big.tokens[211:221])


def test_cut_window_zero_never_uses_fillers(corpus):
    _, stats = run_packer(corpus, 2048, 0)
    assert stats.filler_pieces == 0 and stats.near_cuts == 0  # only a file start exactly at the end aligns


def test_output_does_not_depend_on_buffering(corpus):
    """Streaming `add` steps with only one sequence of look-ahead; an oracle that queues every piece first and then
    steps must give the same sequences."""
    a, _ = run_packer(corpus, 2048, 1024)
    oracle = SequencePacker(2048, 1024)
    oracle.queue.extend(corpus)
    b = list(oracle.finish())
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.tokens, y.tokens) and x.prev == y.prev
        assert x.seg_starts == y.seg_starts and x.seg_docs == y.seg_docs


def test_doc_segments_and_ids():
    p1 = make_piece(7, [10, 10], 0)  # 23 tokens; 22 in the sequence (its separator is r_0)
    p2 = make_piece(9, [30], 100)
    sequences, _ = run_packer([p1, p2], 32, 0)
    s = sequences[0]
    assert s.seg_starts == [0, 22] and s.seg_docs == [7, 9] and s.seg_prevs == [EOS, EOS]
    assert s.doc_ids().tolist() == [7] * 22 + [9] * 10
    assert s.tokens[22] == EOS  # p2 starts mid-sequence: its separator is a token


def test_layout_separators_and_headers():
    files = [RepoFile("ruby", 0, 0, "a.rb", "s", np.asarray([5, 6], np.uint16)),
             RepoFile("erb", 1, 0, "b.erb", "s", np.asarray([7], np.uint16))]
    layout = layout_repo(files, EOS, lambda f: np.asarray([99, 98], np.uint16) if f.path == "a.rb" else None)
    assert layout.tokens.tolist() == [EOS, 99, 98, 5, 6, EOS, 7, EOS]
    assert layout.cuts.tolist() == [1, 6]  # just after the EOS that starts each file
    assert layout.header_tokens == 2
    assert layout.lang_tokens == {"ruby": 6, "erb": 2}
    assert sum(layout.lang_tokens.values()) == len(layout.tokens)
    # two repos back to back: EOS EOS between them
    both = np.concatenate([layout.tokens, layout.tokens])
    assert both[7:9].tolist() == [EOS, EOS]


def test_merged_order_keeps_each_language_stream_order_and_rerank_puts_tests_last():
    files = [
        RepoFile("ruby", 0, 2, "spec/a_spec.rb", "s", np.zeros(1, np.uint16)),
        RepoFile("ruby", 0, 1, "app/models/a.rb", "commitpack", np.zeros(1, np.uint16)),
        RepoFile("ruby", 0, 0, "app/models/a.rb", "stack", np.zeros(1, np.uint16)),
        RepoFile("ruby", 0, 3, "Gemfile", "s", np.zeros(1, np.uint16)),  # train-ready: spec (8) before other (9)
        RepoFile("yaml", 1, 0, "config/database.yml", "s", np.zeros(1, np.uint16)),
        RepoFile("erb", 2, 0, "app/views/a.html.erb", "s", np.zeros(1, np.uint16)),
    ]
    merged = merged_order(files, train_ready_rank)
    assert [(f.language, f.stream_index) for f in merged if f.language == "ruby"] == [("ruby", i) for i in range(4)]
    ranked = rerank(merged)
    assert [f.path for f in ranked] == ["Gemfile", "config/database.yml", "app/models/a.rb", "app/models/a.rb",
                                        "app/views/a.html.erb", "spec/a_spec.rb"]
    assert [f.source for f in ranked if f.path == "app/models/a.rb"] == ["stack", "commitpack"]


def test_cap_units_and_selection():
    p = make_piece(1, [700] * 40, 0)
    units = cap_units(len(p), p.cuts, 2048, 1024)
    assert units[0][0] == 0 and units[-1][1] == len(p)
    assert all(e - s <= 2048 for s, e in units)
    assert all(units[i][1] == units[i + 1][0] for i in range(len(units) - 1))
    # every unit but the last ends at a file start when one is in its last 1024 tokens
    assert all(e in set(p.cuts.tolist()) for s, e in units[:-1])
    cap = 10000
    chosen = cap_select(units, cap, 2027, 0, "repo\nx")
    assert chosen == sorted(chosen)
    assert sum(units[k][1] - units[k][0] for k in chosen) <= cap
    assert cap - 2048 < sum(units[k][1] - units[k][0] for k in chosen)
    # not a prefix, and each pass picks again; over passes the last units (tests, in Rails order) get picked
    picks = [cap_select(units, cap, 2027, p_, "repo\nx") for p_ in range(8)]
    assert any(c != picks[0] for c in picks)
    assert chosen != list(range(len(chosen)))
    assert any(len(units) - 1 in c for c in picks)


def test_capped_runs_and_r0():
    p = make_piece(1, [300] * 20, 0)
    units = cap_units(len(p), p.cuts, 1024, 256)
    runs = capped_runs(units, [0, 1, 3, 5, 6])
    assert runs == [(units[0][0], units[1][1]), units[3], (units[5][0], units[6][1])]
    piece = run_piece(p.tokens, p.cuts, *runs[1], doc=4, eos=EOS)
    assert piece.prev == int(p.tokens[runs[1][0] - 1])
    assert np.array_equal(piece.tokens, p.tokens[runs[1][0]: runs[1][1]])
    assert all(0 < c < len(piece) for c in piece.cuts)


def test_pieces_and_raw_stream():
    tokens = np.arange(2, 2 + 16, dtype=np.uint16)
    docs = np.asarray([3] * 6 + [4] * 10)
    seq = Sequence(tokens, 0, docs)
    parts = pieces(seq, 4)
    assert [p.prev for p in parts] == [0, int(tokens[3]), int(tokens[7]), int(tokens[11])]
    assert np.array_equal(np.concatenate([p.tokens for p in parts]), tokens)
    raw, raw_docs = raw_stream(parts[1])
    assert raw.tolist() == [int(tokens[3])] + tokens[4:7].tolist()
    assert raw_docs.tolist() == [3, 3, 3, 4]  # doc(r_0) = doc(t_0); doc(r_p) = doc(t_{p-1})
    with pytest.raises(ValueError):
        pieces(seq, 5)


def test_a_cut_at_the_sequence_end_is_aligned():
    big = make_piece(1, [100, 100, 100], 0)  # cuts at 1, 102, 203; in the first sequence at 101, 202
    packer = SequencePacker(101, cut_window=50, lookahead=0)
    out = [*packer.add(big), *packer.finish()]
    assert packer.stats.aligned_cuts >= 1
    assert out[0].seg_docs == [1] and out[1].prev == EOS and out[1].tokens[0] == big.tokens[102]


def test_the_cut_with_the_smallest_residual_wins():
    # cuts at 1, 52, 103, 154 (files of 50); in the first sequence at 51, 102, 153: room after 153 is 47, after 102 98
    big = make_piece(1, [50, 50, 50, 50], 0)
    filler = make_piece(2, [96], 1000)  # 98 tokens: fits exactly after cut 102
    packer = SequencePacker(200, cut_window=120, lookahead=2)
    out = [*packer.add(big), *packer.add(filler), *packer.add(make_piece(3, [400], 3000)), *packer.finish()]
    assert packer.stats.aligned_cuts == 1
    assert out[0].seg_docs == [1, 2] and out[0].seg_starts == [0, 102]
    assert out[1].prev == EOS and np.array_equal(out[1].tokens[:10], big.tokens[103:113])


def test_a_whole_piece_may_wait_for_the_next_sequence():
    first = make_piece(1, [150], 0)  # 152 tokens, 151 in the sequence
    late = make_piece(2, [100], 1000)  # 102: does not fit in the 49 left; starts at a file start
    small = make_piece(3, [47], 2000)  # 49: fills the room exactly
    packer = SequencePacker(200, cut_window=60, lookahead=2)
    out = [*packer.add(first), *packer.add(late), *packer.add(small), *packer.add(make_piece(4, [300], 3000)),
           *packer.finish()]
    assert out[0].seg_docs == [1, 3] and packer.stats.aligned_cuts == 1
    # the waiting repo starts the next sequence: its separator is r_0, its tokens begin with its first real token
    assert out[1].seg_docs[0] == 2 and out[1].prev == EOS and out[1].tokens[0] == late.tokens[1]


def random_pieces(rng, n_docs: int, length: int) -> list[Piece]:
    out, base = [], 0
    for doc in range(n_docs):
        kind = rng.integers(4)
        if kind == 0:
            lengths = rng.integers(1, 30, size=int(rng.integers(1, 5))).tolist()  # tiny repos
        elif kind == 1:
            lengths = [int(rng.integers(length // 2, 3 * length))]  # one big file
        else:
            lengths = rng.integers(1, length // 2, size=int(rng.integers(1, 12))).tolist()
        p = make_piece(doc, lengths, base)
        if rng.integers(3) == 0 and len(p) > 10:  # a capped run: starts at a file start or mid-file, may end mid-file
            cuts = p.cuts.tolist()
            s = int(rng.choice(cuts)) if rng.integers(2) and cuts else int(rng.integers(0, len(p) - 5))
            e = int(rng.integers(s + 1, len(p) + 1))
            p = run_piece(p.tokens, p.cuts, s, e, doc, EOS)
        base += len(p) + 7
        out.append(p)
    return out


@pytest.mark.parametrize("trial", range(60))
def test_packer_properties_on_random_pieces(trial):
    rng = np.random.default_rng(trial)
    length = int(rng.choice([128, 256, 1024]))
    window = int(rng.integers(0, length))
    lookahead = int(rng.integers(0, 20))
    corpus = random_pieces(rng, int(rng.integers(1, 80)), length)
    packer = SequencePacker(length, window, lookahead)
    sequences = []
    for p in corpus:
        sequences.extend(packer.add(p))
    sequences.extend(packer.finish())
    stats = packer.stats
    total = sum(len(p) for p in corpus)
    assert len(sequences) * length + stats.separators_as_r0 + stats.dropped_tail_tokens == total
    assert stats.aligned_cuts + stats.near_cuts + stats.plain_cuts <= len(sequences) + len(corpus)
    by_doc = {p.doc: p for p in corpus}
    placed: dict[int, int] = {}
    folds = 0
    for s in sequences:
        assert len(s.tokens) == length and s.seg_starts[0] == 0
        assert s.seg_starts == sorted(s.seg_starts) and len(set(s.seg_docs)) == len(s.seg_docs)
        ids = s.doc_ids()
        for k, doc in enumerate(s.seg_docs):
            run = s.tokens[ids == doc]
            start = placed.get(doc, 0)
            piece = by_doc[doc]
            if k == 0 and start == 0 and piece.start and len(piece) > 1:
                # a true start at a sequence start: the separator is r_0, the doc sees exactly one EOS
                assert s.prev == EOS == piece.tokens[0] and s.seg_prevs[0] == EOS
                start, folds = 1, folds + 1
            else:
                expected_prev = piece.prev if start == 0 else int(piece.tokens[start - 1])
                assert s.seg_prevs[k] == expected_prev
                if k == 0:
                    assert s.prev == expected_prev
            if k > 0:
                assert start == 0  # only the first segment continues a doc
                if piece.start:
                    assert run[0] == EOS  # mid-sequence a true start shows its separator: one EOS
            assert np.array_equal(run, piece.tokens[start:start + len(run)])
            placed[doc] = start + len(run)
    assert folds == stats.separators_as_r0
    lost = sum(len(p) - placed.get(p.doc, 0) for p in corpus)
    assert lost == stats.dropped_tail_tokens
    # order: a doc is placed only after every earlier doc started, except fillers pulled forward by <= lookahead
    first_seen = []
    for s in sequences:
        for doc in s.seg_docs:
            if doc not in first_seen:
                first_seen.append(doc)
    for position, doc in enumerate(first_seen):
        assert doc - position <= lookahead + 1 or doc <= position


def test_pieces_at_a_capped_run_boundary_use_the_run_prev():
    tokens = np.arange(2, 2 + 8, dtype=np.uint16)
    docs = np.asarray([3] * 4 + [4] * 4)  # doc 4 is a capped run whose real preceding token in its repo is 77
    seq = Sequence(tokens, 9, docs, np.asarray([0, 4]), np.asarray([9, 77]))
    assert [p.prev for p in pieces(seq, 4, eos=EOS)] == [9, 77]
    fresh = Sequence(tokens, 9, docs, np.asarray([0, 4]), np.asarray([9, EOS]))  # a doc start
    assert [p.prev for p in pieces(fresh, 4, eos=EOS)] == [9, EOS]


def test_pieces_at_a_doc_boundary():
    tokens = np.arange(2, 2 + 8, dtype=np.uint16)
    docs = np.asarray([3] * 4 + [4] * 4)
    parts = pieces(Sequence(tokens, 9, docs), 4, eos=EOS)
    assert parts[0].prev == 9 and parts[1].prev == EOS  # the token before belongs to doc 3
    same = pieces(Sequence(tokens, 9, np.full(8, 3)), 4, eos=EOS)
    assert same[1].prev == int(tokens[3])


def test_capped_runs_are_copies():
    p = make_piece(1, [300] * 20, 0)
    whole = run_piece(p.tokens, p.cuts, 0, len(p), 1, EOS)
    part = run_piece(p.tokens, p.cuts, 100, 900, 2, EOS)
    assert whole.tokens is p.tokens and part.tokens.base is None
    assert np.array_equal(part.tokens, p.tokens[100:900])


def test_a_waiting_piece_keeps_its_own_r0():
    """Cut 0 wins (the whole piece waits for the next sequence): its r_0 stays its real preceding token, not its own
    last token (a capped run that ends mid-file)."""
    doc1 = Piece(np.asarray([0] + [5] * 150 + [0], np.uint16), 1, EOS, np.asarray([1], np.int64), start=True)
    doc2 = Piece(np.asarray([0] + list(range(2000, 2101)), np.uint16), 2, EOS, np.asarray([1], np.int64), start=True)
    doc3 = Piece(np.asarray([0] + [7] * 47 + [0], np.uint16), 3, EOS, np.asarray([1], np.int64), start=True)
    doc4 = Piece(np.asarray([0] + [9] * 300 + [0], np.uint16), 4, EOS, np.asarray([1], np.int64), start=True)
    packer = SequencePacker(200, cut_window=60, lookahead=2)
    out = [*packer.add(doc1), *packer.add(doc2), *packer.add(doc3), *packer.add(doc4), *packer.finish()]
    assert out[0].seg_docs == [1, 3]
    assert out[1].seg_docs[0] == 2 and out[1].prev == EOS  # was 2100 before the fix
    assert out[1].tokens[0] == 2000  # the separator is r_0
    capped = Piece(doc2.tokens[1:], 5, EOS, np.zeros(0, np.int64))  # a capped run (not a doc start) keeps its tokens
    later = SequencePacker(50, cut_window=0, lookahead=0)
    first = [*later.add(capped), *later.finish()][0]
    assert first.tokens[0] == 2000 and first.prev == EOS
    head, tail = doc2.split(0)
    assert len(head) == 0 and tail.prev == doc2.prev


def test_a_2k_piece_at_a_true_doc_start_hides_r0_from_the_new_doc():
    # doc 3: 4 tokens ending with EOS; doc 4 starts at 4 with its separator EOS
    tokens = np.asarray([5, 6, 7, 0, 0, 7, 8, 9], np.uint16)  # doc 3's separator is the sequence's r_0
    docs = np.asarray([3] * 4 + [4] * 4)
    seq = Sequence(tokens, 0, docs, np.asarray([0, 4]), np.asarray([0, 0]))
    first, second = pieces(seq, 4, eos=EOS)
    assert second.prev == EOS and second.prev_doc == 3 and second.tokens[0] == EOS
    raw, raw_docs = raw_stream(second)
    assert raw.tolist() == [0, 0, 7, 8] and raw_docs.tolist() == [3, 4, 4, 4]
    # the new doc sees exactly one EOS (its separator) before its first real token
    assert [int(r) for r, d in zip(raw[:2], raw_docs[:2], strict=True) if d == 4] == [EOS]
    assert first.prev_doc is None and raw_stream(first)[1][0] == 3
