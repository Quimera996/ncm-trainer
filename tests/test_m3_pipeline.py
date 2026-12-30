"""Chunk 2 end to end on synthetic train-ready data: merge order, re-rank, headers, doc ids, splits, passes, cap,
determinism and resume."""

from __future__ import annotations

import json

import numpy as np
import pytest

from m3fixtures import file_text, ruby_repo, tiny_tokenizer, tokenizer_record, write_split
from ncm_train.m3data import packed as packed_mod
from ncm_train.m3data.bpe import PathEncoder
from ncm_train.m3data.order import pack_rank
from ncm_train.m3data.packed import PackedPass, pieces, raw_stream
from ncm_train.m3data.pipeline import LanguageStream, PackConfig, PackError, merge_groups, pack
from ncm_train.m3data.source import LocalSource
from ncm_train.m3data.trainready import TrainReadySplit

EOS_TEXT = b"<|endoftext|>"
CODE = ["ruby", "erb", "yaml", "python"]


def corpus_rows(split: str, n_ruby: int, n_python: int, big: bool = False) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {lang: [] for lang in [*CODE, "english"]}
    for i in range(n_ruby):
        repo = f"rb/{split}-{i}"
        rows["ruby"] += ruby_repo(split, repo, extra=i % 4, size=1 + i % 3)
        shard = f"{split}/{repo.replace('/', '_')}"
        view = "app/views/users/index.html.erb"
        rows["erb"].append({"repo_id": repo, "path": view, "source": "stack", "shard": f"{shard}.erb", "row": 0,
                            "text": file_text(split, repo, view)})
        rows["yaml"].append({"repo_id": repo, "path": "config/database.yml", "source": "crawl",
                             "shard": f"{shard}.yml", "row": 0, "text": file_text(split, repo, "config/database.yml")})
    for i in range(n_python):
        repo = f"py/{split}-{i}"
        shard = f"{split}/{repo.replace('/', '_')}"
        for j, path in enumerate(["setup.py", "pkg/core.py", "tests/test_core.py", "pyproject.toml"]):
            rows["python"].append({"repo_id": repo, "path": path, "source": "stack", "shard": f"{shard}.py",
                                   "row": j, "text": file_text(split, repo, path, size=4)})
        rows["ruby"].append({"repo_id": repo, "path": "Rakefile", "source": "stack", "shard": f"{shard}.rb",
                             "row": 0, "text": file_text(split, repo, "Rakefile")})
    if big:
        repo = f"rb/{split}-big"
        rows["ruby"] += ruby_repo(split, repo, extra=60, size=12)
    for i in range(8):
        rows["english"].append({"repo_id": None, "path": f"wiki/{split}/doc{i}.txt", "source": "wiki",
                                "shard": f"{split}/en.parquet", "row": i,
                                "text": f"{split} english document {i}. " * 9})
    return rows


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("m3") / "train-ready"
    tok_dir, size = tiny_tokenizer(root)
    encoder = PathEncoder.from_dir(tok_dir, size)
    record = tokenizer_record(tok_dir, size)
    plan = {"train": (40, 30, True), "validation": (6, 3, False), "test": (8, 4, True)}
    for split, (n_ruby, n_python, big) in plan.items():
        for lang, rows in corpus_rows(split, n_ruby, n_python, big).items():
            write_split(root, lang, split, rows, record, encoder, grouped=lang != "english", chunks=2)
    return root, tok_dir.name, size


def run(corpus, out, split="test", languages=CODE, stream="code", uploader=None, remote_root=None, **settings):
    root, tok, size = corpus
    source = LocalSource(root)
    encoder, files = PathEncoder.from_source(source, tok, size)
    config = PackConfig(vocab_size=size, min_free_gb=0, **({"seq_len": 1024, "cut_window": 256,
                                                             "part_sequences": 8} | settings))
    report = pack(source, split, languages, out, encoder, files, config, stream, log=lambda *_: None,
                  uploader=uploader, remote_root=remote_root)
    return report, encoder


def docs_text(directory, encoder) -> dict[int, bytes]:
    """Each doc's bytes, reassembled from every sequence of a pass (docs cut by the final tail are left out)."""
    p = PackedPass(directory)
    parts: dict[int, list] = {}
    for i in range(len(p)):
        s = p.sequence(i)
        for k, doc in enumerate(dict.fromkeys(s.doc_ids.tolist())):
            if k == 0 and doc not in parts and s.tokens[0] != 0 and s.prev == 0 and s.seg_prevs[0] == 0:
                parts[doc] = [np.asarray([s.prev], np.uint16)]  # a doc start: its separator is the sequence's r_0
            parts.setdefault(doc, []).append(s.tokens[s.doc_ids == doc])
    lengths = dict(zip(p.docs().column("doc_id").to_pylist(), p.docs().column("tokens").to_pylist(), strict=True))
    out = {}
    for doc, chunks in parts.items():
        tokens = np.concatenate(chunks)
        if len(tokens) == lengths[doc]:
            out[doc] = encoder.decode(tokens)
    return out


def files_of(text: bytes) -> list[tuple[str, str]]:
    """(header path or '', body) per file of a repo doc: EOS [path\\n] body EOS ..."""
    assert text.startswith(EOS_TEXT) and text.endswith(EOS_TEXT)
    out = []
    for chunk in text[len(EOS_TEXT):-len(EOS_TEXT)].split(EOS_TEXT):
        s = chunk.decode()
        if s.startswith("# "):
            out.append(("", s))
        else:
            head, body = s.split("\n", 1)
            out.append((head, body))
    return out


def test_merge_keeps_each_language_in_train_ready_order(corpus):
    root, *_ = corpus
    source = LocalSource(root)
    streams = [LanguageStream(TrainReadySplit(source, lang, "train"), i) for i, lang in enumerate(CODE)]
    seen: dict[str, list[int]] = {lang: [] for lang in CODE}
    previous = None
    for position, group, files in merge_groups(streams):
        assert previous is None or (position, group) > previous
        previous = (position, group)
        assert group.startswith("repo\n") and files
        for f in files:
            seen[f.language].append(f.stream_index)
    for lang in CODE:
        n = TrainReadySplit(source, lang, "train").n_files
        assert seen[lang] == list(range(n))


def test_layout_tests_last_headers_and_doc_ids(corpus, tmp_path):
    report, encoder = run(corpus, tmp_path, header_drop=0.0)
    texts = docs_text(tmp_path / "test/code/pass-0", encoder)
    docs = PackedPass(tmp_path / "test/code/pass-0").docs()
    groups = dict(zip(docs.column("doc_id").to_pylist(), docs.column("group").to_pylist(), strict=True))
    assert len(texts) >= len(groups) - 1
    for doc, text in texts.items():
        repo = groups[doc].split("\n", 1)[1]
        files = files_of(text)
        paths = [h for h, _ in files]
        assert all(paths), "header_drop 0: every file has its path header"
        ranks = [pack_rank(p) for p in paths]
        assert ranks == sorted(ranks), paths
        for path, body in files:
            assert body.startswith(f"# test {repo} {path} ")  # the doc holds only its own repo's files
        if repo.startswith("rb/") and not repo.endswith("-big"):
            assert paths[0] in ("Gemfile", "README.md") and paths[-1].startswith(("spec/", "test/"))
            versions = [body.split("\n", 1)[0][-2:] for p, body in files if p == "app/models/user.rb"]
            assert versions == ["v0", "v1"]  # same path: the train-ready tie order (source index, shard, row)
            assert "config/database.yml" in paths and "app/views/users/index.html.erb" in paths
    manifest = json.loads((tmp_path / "test/code/pass-0/manifest.json").read_text())
    assert set(manifest["realised_tokens"]) == set(CODE)
    assert manifest["header_tokens"] > 0 and manifest["headers_dropped"] == 0
    assert report["passes"][0]["sequences"] == manifest["sequences"] > 0


def test_headers_are_dropped_for_about_ten_percent(corpus, tmp_path):
    run(corpus, tmp_path, split="train", seq_len=2048)
    m = json.loads((tmp_path / "train/code/pass-0/manifest.json").read_text())
    files = sum(m["inputs"][lang]["files"] for lang in CODE)
    assert 0.03 < m["headers_dropped"] / files < 0.2


@pytest.mark.parametrize("cap", [2_000_000, 3000])
def test_r0_is_the_real_preceding_token_of_its_doc(corpus, tmp_path, cap):
    run(corpus, tmp_path, cap_tokens=cap)
    p = PackedPass(tmp_path / "test/code/pass-0")
    kinds = dict(zip(p.docs().column("doc_id").to_pylist(), p.docs().column("kind").to_pylist(), strict=True))
    assert ("repo-capped" in kinds.values()) == (cap == 3000)
    last: dict[int, int] = {}  # doc -> its last token placed so far
    for i in range(len(p)):
        s = p.sequence(i)
        first = int(s.doc_ids[0])
        last_before = set(last)
        if first in last:
            assert s.prev == last[first]  # a continued doc: r_0 is its real preceding token
        elif kinds[first] != "repo-capped":
            assert s.prev == 0 and s.tokens[0] != 0  # a true start: its separator is r_0, then its first real token
        for k, doc in enumerate(dict.fromkeys(s.doc_ids.tolist())):
            where = np.flatnonzero(s.doc_ids == doc)
            if k > 0:
                assert doc not in last  # only a sequence's first run continues a doc
                if kinds[doc] != "repo-capped":
                    assert s.tokens[where[0]] == 0  # a repo starts with its separator EOS; a capped run may not
            last[doc] = int(s.tokens[where[-1]])
        # 2k pieces follow the same r_0 rule as the 8k start (the run's own prev at a run start)
        for k, piece in enumerate(pieces(s, 256)):
            start = 256 * k
            raw, raw_docs = raw_stream(piece)
            if k and s.doc_ids[start - 1] == s.doc_ids[start]:
                assert piece.prev == s.tokens[start - 1] and raw_docs[0] == piece.doc_ids[0]
            elif k:
                k_run = list(s.seg_starts).index(start)
                assert piece.prev == s.seg_prevs[k_run]
                if s.tokens[start] == 0 and piece.prev == 0:  # a true doc start: r_0 stays with the previous doc
                    assert raw_docs[0] == s.doc_ids[start - 1]
            # every doc that starts in the piece sees exactly one EOS before its first real token
            # (raw positions up to its first real token, inside its doc)
            for j in range(1, 255):
                if piece.doc_ids[j] != piece.doc_ids[j - 1] and kinds[int(piece.doc_ids[j])] != "repo-capped":
                    visible = [raw[q] for q in range(j + 2) if raw_docs[q] == piece.doc_ids[j]]
                    assert visible == [0]
        if first not in last_before and kinds[first] != "repo-capped":  # an 8k sequence that starts a doc
            raw, raw_docs = raw_stream(s)
            assert [raw[q] for q in range(1) if raw_docs[q] == first] == [0] and s.tokens[0] != 0


def expected_repo_text(split: str, repo: str) -> bytes:
    """The repo laid out as the packer does with header_drop 0: EOS, then per file `path\n` text EOS, re-ranked."""
    from m3fixtures import SOURCES
    from ncm_train.m3data.order import train_ready_rank
    from ncm_train.m3data.packer import RepoFile, merged_order, rerank

    rows = corpus_rows(split, *{"train": (40, 30, True), "validation": (6, 3, False), "test": (8, 4, True)}[split])
    files = []
    for li, lang in enumerate(CODE):
        mine = sorted((r for r in rows[lang] if r["repo_id"] == repo),
                      key=lambda r: (train_ready_rank(r["path"]), r["path"], SOURCES.index(r["source"]), r["shard"],
                                     r["row"]))
        files += [RepoFile(lang, li, k, r["path"], r["source"], np.zeros(0, np.uint16)) for k, r in enumerate(mine)]
        for f, r in zip(files[-len(mine):] if mine else [], mine, strict=True):
            f.text = r["text"]
    ranked = rerank(merged_order(files, train_ready_rank))
    return EOS_TEXT + b"".join(f"{f.path}\n{f.text}".encode() + EOS_TEXT for f in ranked)


def test_capped_runs_are_contiguous_ranges_of_their_repo(corpus, tmp_path):
    _, encoder = run(corpus, tmp_path, cap_tokens=3000, header_drop=0.0)
    texts = docs_text(tmp_path / "test/code/pass-0", encoder)
    docs = PackedPass(tmp_path / "test/code/pass-0").docs().to_pylist()
    capped = [d for d in docs if d["kind"] == "repo-capped" and d["doc_id"] in texts]
    assert capped
    for d in capped:
        full = expected_repo_text("test", d["group"].split("\n", 1)[1])
        assert texts[d["doc_id"]] in full and len(full) > len(texts[d["doc_id"]])
    for d in docs:
        if d["kind"] == "repo" and d["doc_id"] in texts:
            assert texts[d["doc_id"]] == expected_repo_text("test", d["group"].split("\n", 1)[1])


def test_no_split_mixing(corpus, tmp_path):
    for split in ("test", "validation", "train"):
        _, encoder = run(corpus, tmp_path, split=split)
        for text in docs_text(tmp_path / f"{split}/code/pass-0", encoder).values():
            others = {"test", "validation", "train"} - {split}
            for _, body in files_of(text):
                assert body.startswith(f"# {split} ")
                assert not any(f"\n    {o}\n" in body for o in others)


def test_held_out_is_one_pass_of_everything(corpus, tmp_path):
    report, _ = run(corpus, tmp_path, split="validation")
    assert len(report["passes"]) == 1
    docs = PackedPass(tmp_path / "validation/code/pass-0").docs()
    assert len(set(docs.column("group").to_pylist())) == report["prepass"]["groups"]


def test_passes_follow_the_primary_language(corpus, tmp_path):
    report, _ = run(corpus, tmp_path, split="train", seq_len=2048)
    assert report["prepass"]["passes"] == 2
    d0 = PackedPass(tmp_path / "train/code/pass-0").docs().to_pylist()
    d1 = PackedPass(tmp_path / "train/code/pass-1").docs().to_pylist()
    ruby0 = {d["group"] for d in d0 if d["primary"] == "ruby"}
    ruby1 = {d["group"] for d in d1 if d["primary"] == "ruby"}
    py0 = {d["group"] for d in d0 if d["primary"] == "python"}
    assert len(ruby0) == 41  # every Ruby-primary repo (40 + the big one) in pass 0
    assert ruby1 < ruby0 and 0.45 < len(ruby1) / len(ruby0) < 0.9  # a seeded ~68 % in pass 1
    assert 0.2 < len(py0) / 30 < 0.75  # Python 0.47
    assert not {d["group"] for d in d1 if d["primary"] == "python"}
    # the pre-pass and the merge agree on the primary language
    import pyarrow.parquet as pq

    pre = pq.read_table(tmp_path / "train/code/prepass.parquet").to_pylist()
    primary = {r["group"]: r["primary"] for r in pre}
    assert all(primary[d["group"]] == d["primary"] for d in d0)


def test_repo_cap(corpus, tmp_path):
    report, _ = run(corpus, tmp_path, split="test", cap_tokens=3000)
    m = json.loads((tmp_path / "test/code/pass-0/manifest.json").read_text())
    assert m["capped_groups"] >= 1 and m["capped_dropped_tokens"] > 0
    docs = PackedPass(tmp_path / "test/code/pass-0").docs().to_pylist()
    capped = [d for d in docs if d["kind"] == "repo-capped"]
    by_group: dict[str, int] = {}
    for d in capped:
        by_group[d["group"]] = by_group.get(d["group"], 0) + d["tokens"]
    assert by_group and all(n <= 3000 for n in by_group.values())


def test_english_is_one_doc_per_document_without_headers(corpus, tmp_path):
    report, encoder = run(corpus, tmp_path, split="test", languages=["english"], stream="english", seq_len=256,
                          cut_window=64)
    texts = docs_text(tmp_path / "test/english/pass-0", encoder)
    docs = PackedPass(tmp_path / "test/english/pass-0").docs().to_pylist()
    assert {d["kind"] for d in docs} == {"doc"} and len(docs) == 8
    for text in texts.values():
        assert text.startswith(EOS_TEXT + b"test english document") and text.count(EOS_TEXT) == 2


def test_deterministic_and_resumable(corpus, tmp_path, monkeypatch):
    run(corpus, tmp_path / "a", split="train", seq_len=2048)
    run(corpus, tmp_path / "b", split="train", seq_len=2048)
    for p in ("pass-0", "pass-1"):
        ma = json.loads((tmp_path / f"a/train/code/{p}/manifest.json").read_text())
        mb = json.loads((tmp_path / f"b/train/code/{p}/manifest.json").read_text())
        assert ma == mb and ma["parts"]
    # an interrupted run (after two parts) resumes by replay and ends identical
    original = packed_mod.PackedWriter._flush
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        original(self)

    monkeypatch.setattr(packed_mod.PackedWriter, "_flush", flaky)
    with pytest.raises(KeyboardInterrupt):
        run(corpus, tmp_path / "c", split="train", seq_len=2048)
    monkeypatch.setattr(packed_mod.PackedWriter, "_flush", original)
    report, _ = run(corpus, tmp_path / "c", split="train", seq_len=2048)
    assert sum(p["parts_replayed"] for p in report["passes"]) >= 1
    for p in ("pass-0", "pass-1"):
        ma = json.loads((tmp_path / f"a/train/code/{p}/manifest.json").read_text())
        mc = json.loads((tmp_path / f"c/train/code/{p}/manifest.json").read_text())
        assert ma == mc
    # a finished run is skipped
    again, _ = run(corpus, tmp_path / "c", split="train", seq_len=2048)
    assert again["skipped"]


def test_a_wrong_seed_breaks_the_order_check(corpus, tmp_path):
    root, tok, size = corpus
    d = root / "ruby/test/manifest.json"
    original = d.read_text()
    try:
        m = json.loads(original)
        m["order"]["seed"] = 2028
        d.write_text(json.dumps(m))
        with pytest.raises(PackError, match="seed|order"):
            run(corpus, tmp_path, languages=["ruby"])
    finally:
        d.write_text(original)


def test_tokenizer_mismatch_is_refused(corpus, tmp_path):
    root, tok, size = corpus
    source = LocalSource(root)
    encoder, files = PathEncoder.from_source(source, tok, size)
    files = {k: "0" * 64 for k in files}
    with pytest.raises(PackError, match="tokenizer"):
        pack(source, "test", ["ruby"], tmp_path, encoder, files, PackConfig(vocab_size=size, min_free_gb=0))


def test_projected_output_over_the_limit_is_refused(corpus, tmp_path):
    with pytest.raises(PackError, match="max_output_gb"):
        run(corpus, tmp_path, max_output_gb=1e-9)


def test_seq_len_must_be_whole_windows(corpus, tmp_path):
    with pytest.raises(PackError, match="multiple"):
        run(corpus, tmp_path, seq_len=1000)


def packed_group_order(directory) -> list[str]:
    p = PackedPass(directory)
    groups = dict(zip(p.docs().column("doc_id").to_pylist(), p.docs().column("group").to_pylist(), strict=True))
    order: dict[str, None] = {}
    for i in range(len(p)):
        for doc in dict.fromkeys(p.sequence(i).doc_ids.tolist()):
            order.setdefault(groups[doc])
    return list(order)


def test_later_passes_are_reordered(corpus, tmp_path):
    run(corpus, tmp_path, split="train", seq_len=2048, shuffle_repos=8, shuffle_tokens=10**9)
    o0 = packed_group_order(tmp_path / "train/code/pass-0")
    o1 = packed_group_order(tmp_path / "train/code/pass-1")
    in_both = [g for g in o0 if g in set(o1)]
    assert sorted(in_both) == sorted(o1) and in_both != o1
    # a token bound on the shuffle buffer gives the same repos, each still whole
    run(corpus, tmp_path / "t", split="train", seq_len=2048, shuffle_repos=1000, shuffle_tokens=500)
    t1 = PackedPass(tmp_path / "t/train/code/pass-1").docs().column("group").to_pylist()
    assert sorted(t1) == sorted(PackedPass(tmp_path / "train/code/pass-1").docs().column("group").to_pylist())


def test_a_group_over_max_repo_tokens_is_refused_before_reading(corpus, tmp_path):
    with pytest.raises(PackError, match="max_repo_tokens"):
        run(corpus, tmp_path, max_repo_tokens=1000)


def uploading(tmp_path):
    from m3fixtures import FakeRemote
    from ncm_train.m3data.remote import Uploader, UploadLedger

    remote = FakeRemote(tmp_path / "remote")
    return remote, Uploader(remote, UploadLedger(tmp_path / "out" / "upload-ledger.json"), log=lambda *_: None)


def test_upload_keeps_only_small_files_locally_and_resumes(corpus, tmp_path, monkeypatch):
    from ncm_train.m3data.packed import file_sha256

    run(corpus, tmp_path / "plain", split="train", seq_len=2048)
    (tmp_path / "out").mkdir()
    remote, up = uploading(tmp_path)
    original = packed_mod.PackedWriter._flush
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        original(self)

    monkeypatch.setattr(packed_mod.PackedWriter, "_flush", flaky)
    with pytest.raises(KeyboardInterrupt):
        run(corpus, tmp_path / "out", split="train", seq_len=2048, uploader=up, remote_root="/data/packed")
    monkeypatch.setattr(packed_mod.PackedWriter, "_flush", original)
    up.drain()
    up.close()
    remote, up = uploading(tmp_path)
    report, _ = run(corpus, tmp_path / "out", split="train", seq_len=2048, uploader=up, remote_root="/data/packed")
    up.close()
    assert sum(p["parts_replayed"] for p in report["passes"]) >= 1
    for p in ("pass-0", "pass-1"):
        local = tmp_path / f"out/train/code/{p}"
        assert not list(local.glob("part-*"))  # parts live only on the remote
        m = json.loads((local / "manifest.json").read_text())
        assert m == json.loads((tmp_path / f"plain/train/code/{p}/manifest.json").read_text())
        rdir = remote._path(f"/data/packed/train/code/{p}")
        for part in m["parts"]:
            for name, info in part["files"].items():
                assert file_sha256(rdir / name) == info["sha256"]
        for name in ("manifest.json", "docs.parquet", "progress.json"):
            assert (rdir / name).read_bytes() == (local / name).read_bytes()
    assert remote._path("/data/packed/train/code/prepass.parquet").exists()
    # complete and uploaded: skipped
    remote, up = uploading(tmp_path)
    again, _ = run(corpus, tmp_path / "out", split="train", seq_len=2048, uploader=up, remote_root="/data/packed")
    up.close()
    assert again["skipped"]


def test_manifest_records_code_loader_and_table_hashes(corpus, tmp_path):
    from ncm_train.m3data.packed import file_sha256
    from ncm_train.m3data.pipeline import code_sha256

    run(corpus, tmp_path)
    d = tmp_path / "test/code/pass-0"
    m = json.loads((d / "manifest.json").read_text())
    assert m["code_sha256"] == code_sha256() and m["loader"]["buffer_parts"] >= 2
    assert m["docs_sha256"] == file_sha256(d / "docs.parquet")
    assert m["prepass_sha256"] == file_sha256(tmp_path / "test/code/prepass.parquet")


def test_a_changed_fingerprint_removes_the_old_manifest_first(corpus, tmp_path):
    run(corpus, tmp_path, part_sequences=4)
    d = tmp_path / "test/code/pass-0"
    old = json.loads((d / "manifest.json").read_text())
    writer = packed_mod.PackedWriter(d, 1024, 4, "another-fingerprint")
    assert not (d / "manifest.json").exists() and not (d / "docs.parquet").exists() and not list(d.glob("part-*"))
    assert writer.progress["parts"] == {} and old["parts"]


def test_parts_order_is_a_seeded_permutation_across_passes(corpus, tmp_path):
    from ncm_train.m3data.packed import parts_order

    run(corpus, tmp_path, split="train", seq_len=1024, part_sequences=2)
    manifests = [json.loads((tmp_path / f"train/code/pass-{p}/manifest.json").read_text()) for p in (0, 1)]
    order = parts_order(manifests, 7)
    every = [("code", m["pass"], p["index"]) for m in manifests for p in m["parts"]]
    assert sorted(order) == sorted(every) and order != every
    assert order == parts_order(list(reversed(manifests)), 7)  # the input order does not matter
    assert order != parts_order(manifests, 8)
    first_half = order[: len(order) // 2]
    assert {p for _, p, _ in first_half} == {0, 1}  # the passes are interleaved
    with pytest.raises(packed_mod.PackedError):
        parts_order([manifests[0], manifests[0]], 7)
    with pytest.raises(packed_mod.PackedError):
        parts_order([manifests[0], manifests[1] | {"split": "test"}], 7)


def cli(corpus, tmp_path, *extra):
    from ncm_train.cli import main

    root, tok, size = corpus
    main(["m3-pack", str(root), "--split", "test", "--out", str(tmp_path), "--tokenizer", tok,
          "--vocab-size", str(size), "--seq-len", "2048", "--min-free-gb", "0", *extra])


def test_cli_puts_english_in_its_own_stream(corpus, tmp_path, capsys):
    cli(corpus, tmp_path, "--languages", "english")
    assert (tmp_path / "test/english/pass-0/manifest.json").exists()
    with pytest.raises(SystemExit, match="own stream"):
        cli(corpus, tmp_path, "--languages", "ruby,english")
    with pytest.raises(SystemExit, match="english stream"):
        cli(corpus, tmp_path, "--languages", "ruby", "--stream", "english")


def test_cli_upload_needs_a_control_path_and_a_slow_monitor(corpus, tmp_path):
    with pytest.raises(SystemExit, match="control-path"):
        cli(corpus, tmp_path, "--languages", "ruby", "--upload-dest", "host:/data/packed")
    with pytest.raises(SystemExit, match="monitor-seconds"):
        cli(corpus, tmp_path, "--languages", "ruby", "--upload-dest", "host:/data/packed", "--control-path",
            str(tmp_path / "ctl"), "--monitor-seconds", "5")
    with pytest.raises(SystemExit, match="never writes"):
        cli(corpus, tmp_path, "--languages", "ruby", "--upload-dest", "host:/tmp/packed", "--control-path",
            str(tmp_path / "ctl"))


def test_cli_read_one_chunk(corpus, capsys):
    from ncm_train.cli import main

    root, *_ = corpus
    main(["m3-read", str(root), "--language", "ruby", "--split", "train", "--chunk", "1"])
    out = json.loads(capsys.readouterr().out)
    split = TrainReadySplit(LocalSource(root), "ruby", "train")
    assert out["chunks"] == [1] and out["files"] == split.chunks[1].n_files and out["tokens_per_s"] > 0
    with pytest.raises(SystemExit, match="not"):
        main(["m3-read", str(root), "--language", "ruby", "--split", "train", "--chunk", "9"])


def test_a_changed_fingerprint_deletes_the_remote_manifest_first(corpus, tmp_path):
    (tmp_path / "out").mkdir()
    remote, up = uploading(tmp_path)
    run(corpus, tmp_path / "out", uploader=up, remote_root="/data/packed")
    up.drain()
    rdir = "/data/packed/test/code/pass-0"
    assert remote._path(f"{rdir}/manifest.json").exists()
    packed_mod.PackedWriter(tmp_path / "out/test/code/pass-0", 1024, 8, "other", uploader=up, remote_dir=rdir)
    up.close()
    assert not remote._path(f"{rdir}/manifest.json").exists() and not remote._path(f"{rdir}/docs.parquet").exists()
    assert remote.deleted[:2] == [f"{rdir}/manifest.json", f"{rdir}/docs.parquet"]
    assert not up.ledger.verified(f"{rdir}/manifest.json", 1, "x") and f"{rdir}/manifest.json" not in up.ledger.data[
        "files"]


def test_resume_cleans_local_copies_and_rewrites_a_bad_local_part(corpus, tmp_path):
    from ncm_train.m3data.packed import file_sha256

    run(corpus, tmp_path / "plain", split="train", seq_len=2048)
    (tmp_path / "out").mkdir()
    remote, up = uploading(tmp_path)
    run(corpus, tmp_path / "out", split="train", seq_len=2048, uploader=up, remote_root="/data/packed")
    up.close()
    d = tmp_path / "out/train/code/pass-0"
    (d / "manifest.json").unlink()  # pretend the run stopped before its end
    plain = tmp_path / "plain/train/code/pass-0"
    leftover = plain / "part-00000.prev.npy"  # a local copy of an uploaded part (left by an interrupted run)
    (d / leftover.name).write_bytes(leftover.read_bytes())
    remote, up = uploading(tmp_path)
    up.ledger.forget("/data/packed/train/code/pass-0/part-00001.segments.npy")  # part 1 not verified remotely ...
    for name in ("part-00001.tokens.bin.zst", "part-00001.prev.npy", "part-00001.segments.npy"):
        (d / name).write_bytes((plain / name).read_bytes())
    (d / "part-00001.prev.npy").write_bytes(b"corrupt")  # ... and its local copy is bad: it is written again
    report, _ = run(corpus, tmp_path / "out", split="train", seq_len=2048, uploader=up, remote_root="/data/packed")
    up.close()
    assert not list(d.glob("part-*"))
    m = json.loads((d / "manifest.json").read_text())
    assert m == json.loads((plain / "manifest.json").read_text())
    for part in m["parts"]:
        for name, info in part["files"].items():
            assert file_sha256(remote._path(f"/data/packed/train/code/pass-0/{name}")) == info["sha256"]
    assert report["passes"][0]["parts_written"] == 1


def test_parts_order_needs_one_run_and_every_pass(corpus, tmp_path):
    from ncm_train.m3data.packed import parts_order

    run(corpus, tmp_path, split="train", seq_len=1024, part_sequences=2)
    m0, m1 = (json.loads((tmp_path / f"train/code/pass-{p}/manifest.json").read_text()) for p in (0, 1))
    with pytest.raises(packed_mod.PackedError, match="complete set"):
        parts_order([m0], 7)
    with pytest.raises(packed_mod.PackedError, match="fingerprints"):
        parts_order([m0, m1 | {"fingerprint": "x"}], 7)


@pytest.mark.parametrize(("split", "stream"), [("test", "Code"), ("test", "a/b"), ("te st", "code")])
def test_split_and_stream_names_are_plain(corpus, tmp_path, split, stream):
    with pytest.raises(PackError, match="only"):
        run(corpus, tmp_path, split=split, stream=stream)
