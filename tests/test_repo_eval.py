"""`ncm-train repo-eval` on synthetic repo-completion sets and a tiny random ncm-repo model: the target CE equals the
teacher-forced CE of the training forward, batching changes nothing, the greedy metrics, the paired bootstrap, the
subsets and verdict, the set checks, and the command end to end on an export (two checkpoints)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_repo_model import TINY_VQVAE, make_model, tiny_model_block

from conftest import EOS, LEVELS, VOCAB, WINDOW
from ncm_train.repo_eval import (
    COMPARISONS,
    load_set,
    paired_bootstrap,
    score,
    subsets,
    summarise,
    text_metrics,
)
from ncm_train.repo_layout import build_layout
from ncm_train.repo_model import build_repo_model, code_inputs_from_codes
from ncm_train.repo_runtime import RepoGenerator
from ncm_train.upstream import build_vqvae, encode_codes

TOTAL = sum(LEVELS)
# context name -> stream length in the synthetic sets (all end with the same file part of FILE_PART tokens)
LENGTHS = {"none": 3, "file": 10, "repo_1k": 24, "repo_2k": 32, "repo_4k": 40, "repo_8k": 48, "control": 48,
           "related": 32}
FILE_PART = 10
FP32_ATOL = 1e-5


@pytest.fixture(scope="module")
def vqvae():
    torch.manual_seed(0)
    model = build_vqvae(TINY_VQVAE).eval()
    model.requires_grad_(False)
    return model


def write_set(directory, targets: int = 6, seed: int = 0, window: int = WINDOW, related_every: int = 2,
              vocab: int = VOCAB, sha: bool = True) -> dict:
    """A set in the data side's format: per target one repo stream (the longest context) whose tails are the repo
    contexts, the same file part at the end of every context, a control and (every `related_every`) a related
    stream."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    parts, at, rows = [], 0, []
    kinds = ["model", "controller", "view", "helper", "spec"]
    for number in range(targets):
        file_part = np.concatenate([[EOS], rng.integers(2, vocab, FILE_PART - 1)])
        repo = np.concatenate([rng.integers(2, vocab, LENGTHS["repo_8k"] - FILE_PART), file_part])
        target = rng.integers(2, vocab, window)
        base = at
        parts += [repo, target]
        at += len(repo) + window
        longest = LENGTHS["repo_8k"]
        contexts = {"none": {"offset": base + longest - FILE_PART, "length": 3},
                    "file": {"offset": base + longest - FILE_PART, "length": FILE_PART}}
        for name in ("repo_1k", "repo_2k", "repo_4k", "repo_8k"):
            contexts[name] = {"offset": base + longest - LENGTHS[name], "length": LENGTHS[name]}
        control = np.concatenate([rng.integers(2, vocab, LENGTHS["control"] - FILE_PART), file_part])
        contexts["control"] = {"offset": at, "length": len(control)}
        parts.append(control)
        at += len(control)
        if related_every and number % related_every == 0:
            related = np.concatenate([rng.integers(2, vocab, LENGTHS["related"] - FILE_PART), file_part])
            contexts["related"] = {"offset": at, "length": len(related)}
            parts.append(related)
            at += len(related)
        rows.append({
            "id": f"t{number:05d}", "repo": f"r{number % 3}", "kind": kinds[number % len(kinds)], "language": "ruby",
            "target": {"offset": base + longest, "length": window}, "contexts": contexts,
            "identifiers": {"elsewhere": {"Thing": ["a.rb"]} if number % 2 else {}},
            "elsewhere_visible": {"repo_2k": 0, "repo_8k": 1 if number % 4 == 1 else 0},
            "component": f"c{number % 4}", "family": f"c{number % 4}", "repo_type": "rails" if number % 3 else "gem",
            "copy_any": number == 11,
            "train_twin": {"clean": number != 0},
        })
    tokens = np.concatenate(parts).astype(np.uint16)
    np.save(directory / "tokens.npy", tokens)
    (directory / "targets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"dataset": "synthetic", "format_version": 2, "window": window, "eos_token_id": EOS,
                "contexts": {name: "" for name in LENGTHS}}
    if sha:
        manifest["files_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                    for name in ("tokens.npy", "targets.jsonl")}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return {"tokens": tokens, "targets": rows}


def decode(ids) -> str:
    return "".join(chr(int(i) + 30) if int(i) > 1 else "\n" for i in ids)


# --- the scores ------------------------------------------------------------------------------------------------------


def test_target_ce_equals_the_teacher_forced_ce_of_the_training_forward(vqvae, tmp_path):
    """Per context, the mean code CE of the target window equals the CE of `NcmRepoModel.forward` on a pair-style
    sequence (the stream, then the target; ctx_end at the stream's last token), every level included."""
    model = make_model(vqvae, dtype=torch.float32)
    write_set(tmp_path / "set", targets=3)
    data = load_set(tmp_path / "set")
    generator = RepoGenerator(model, max_context=64 + WINDOW)
    scored = score(generator, data, greedy=False)
    for target in data.targets:
        window = torch.as_tensor(data.ids(target["target"]))[None]
        codes = encode_codes(vqvae, window)                                        # [1, TOTAL]
        for name, span in target["contexts"].items():
            stream = torch.as_tensor(data.ids(span))[None]
            raw = torch.cat([stream, window], dim=1)
            layout = build_layout(torch.zeros_like(raw), torch.tensor([[stream.shape[1] - 1]]), LEVELS, WINDOW,
                                  model.positions)
            with torch.no_grad():
                logits = model(raw, code_inputs_from_codes(vqvae, codes[:, None]), layout, attention="dense")
            expected = F.cross_entropy(logits[0, 0].double(), codes[0].long()).item()
            got = scored["targets"][target["id"]][name]
            assert got["ce"] == pytest.approx(expected, abs=FP32_ATOL), name
            assert len(got["ce_levels"]) == len(LEVELS) and got["length"] == span["length"]
    assert set(scored["seconds"]) == set(data.contexts())


def test_batching_and_greedy_metrics(vqvae, tmp_path):
    model = make_model(vqvae, dtype=torch.float32)
    write_set(tmp_path / "set", targets=5)
    data = load_set(tmp_path / "set")
    generator = RepoGenerator(model, max_context=64 + WINDOW)
    one = score(generator, data, batch_size=1, greedy=True, decode=decode)
    three = score(generator, data, batch_size=3, greedy=True, decode=decode)
    for target in data.targets:
        for name in target["contexts"]:
            a, b = one["targets"][target["id"]][name], three["targets"][target["id"]][name]
            assert a["ce"] == pytest.approx(b["ce"], abs=FP32_ATOL)
            assert a["token_acc"] == b["token_acc"] and a["line_exact"] == b["line_exact"]
    # the greedy window is the generator's own greedy window, decoded by the compressor
    target = data.targets[0]
    state = generator.prefill(torch.as_tensor(data.ids(target["contexts"]["repo_8k"]))[None])
    written = generator.tokens_of(generator.write_window(state, {"temperature": 0.0, "top_k": 0, "top_p": 1.0}).latent)
    wanted = torch.as_tensor(data.ids(target["target"]))
    assert one["targets"][target["id"]]["repo_8k"]["token_acc"] == pytest.approx((written[0] == wanted).float().mean())
    with pytest.raises(ValueError, match="decode"):
        score(generator, data, greedy=True)


def test_the_set_and_model_checks(vqvae, tmp_path):
    model = make_model(vqvae, dtype=torch.float32)
    write_set(tmp_path / "wide", window=WINDOW * 2)
    with pytest.raises(ValueError, match="window"):
        score(RepoGenerator(model, max_context=128), load_set(tmp_path / "wide"), greedy=False)
    write_set(tmp_path / "big", vocab=VOCAB + 50)
    with pytest.raises(ValueError, match="vocabulary"):
        score(RepoGenerator(model, max_context=128), load_set(tmp_path / "big"), greedy=False)
    write_set(tmp_path / "ok")
    with pytest.raises(ValueError, match="longer"):
        score(RepoGenerator(model, max_context=32), load_set(tmp_path / "ok"), greedy=False)
    (tmp_path / "ok" / "targets.jsonl").write_text((tmp_path / "ok" / "targets.jsonl").read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_set(tmp_path / "ok")
    write_set(tmp_path / "nosha", sha=False)
    lines = (tmp_path / "nosha" / "targets.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["contexts"]["file"]["offset"] = 10**9
    (tmp_path / "nosha" / "targets.jsonl").write_text("\n".join([json.dumps(row), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="outside"):
        load_set(tmp_path / "nosha")
    manifest = json.loads((tmp_path / "nosha" / "manifest.json").read_text())
    (tmp_path / "nosha" / "manifest.json").write_text(json.dumps({**manifest, "format_version": 3}))
    with pytest.raises(ValueError, match="format"):
        load_set(tmp_path / "nosha")
    write_set(tmp_path / "ok2")
    assert len(load_set(tmp_path / "ok2", limit=2).targets) == 2


# --- statistics ------------------------------------------------------------------------------------------------------


def test_paired_bootstrap():
    constant = paired_bootstrap([-1.0] * 20, resamples=500)
    assert constant["mean"] == constant["lo"] == constant["hi"] == -1.0 and constant["below_zero"] == 1.0
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, 200)
    found = paired_bootstrap(noise, resamples=2000, seed=3)
    assert found["lo"] < 0 < found["hi"] and found["n"] == 200
    assert paired_bootstrap(noise, resamples=2000, seed=3) == found
    shifted = paired_bootstrap(noise - 1.0, resamples=2000, seed=3)
    assert shifted["hi"] < 0
    # the interval is about the standard error wide: 2 x 1.96 / sqrt(200) ~ 0.28
    assert 0.2 < found["hi"] - found["lo"] < 0.36
    assert paired_bootstrap([], resamples=10)["mean"] is None


def test_text_metrics():
    assert text_metrics("def total\n  x", "def total\n  y")["line_exact"] == 1.0
    assert text_metrics("def totl\n", "def total\n")["line_exact"] == 0.0
    found = text_metrics("user.name + other", "user.name + title")
    assert found["ident_recall"] == pytest.approx(2 / 3) and 0 < found["edit_sim"] < 1
    assert text_metrics("x", "1 + 2")["ident_recall"] is None


def fabricated(data, shift: dict[str, float], noise: float = 0.01, seed: int = 0) -> dict:
    """Scores with CE = 3 + shift[context] + noise per target."""
    rng = np.random.default_rng(seed)
    out = {}
    for target in data.targets:
        out[target["id"]] = {name: {"ce": 3.0 + shift.get(name, 0.0) + float(rng.normal(0, noise)), "token_acc": 0.5,
                                    "token_ce": 1.0, "line_exact": 0.0, "edit_sim": 0.5, "ident_recall": None}
                             for name in target["contexts"]}
    return {"targets": out, "seconds": {name: 0.1 for name in LENGTHS}}


def test_subsets_and_the_verdict(tmp_path):
    write_set(tmp_path / "set", targets=12)
    data = load_set(tmp_path / "set")
    groups = subsets(data)
    assert len(groups["all"]) == 12 and groups["copy_in_context"] == ["t00011"]
    assert len(groups["main"]) == 11 and "t00011" not in groups["main"]  # a verbatim copy in the context is left out
    assert "t00000" not in groups["clean"] and len(groups["clean"]) == 10
    assert len(groups["ident_elsewhere"]) == 5 and groups["elsewhere_more_at_8k"] == ["t00001", "t00005", "t00009"]
    assert {g for g in groups if g.startswith("type:")} == {"type:gem", "type:rails"}
    assert {g for g in groups if g.startswith("kind:")} == {f"kind:{k}" for k in
                                                           ("model", "controller", "view", "helper", "spec")}
    passing = summarise(data, fabricated(data, {"none": 0.6, "file": 0.5, "control": 0.5, "repo_2k": 0.3,
                                                "repo_8k": 0.1}), resamples=500)
    verdict = passing["verdict"]
    assert verdict["equivalence_margin"] == pytest.approx(0.1, abs=0.01)  # a quarter of CE(file) - CE(8k)
    assert {k: v for k, v in verdict.items() if k != "equivalence_margin"} == {
        "8k_below_2k": True, "2k_below_file": True, "8k_below_control": True, "control_about_file": True}
    main = passing["subsets"]["main"]["comparisons"]
    assert main["repo_8k - repo_2k"]["mean"] == pytest.approx(-0.2, abs=0.02)
    assert main["repo_8k - repo_2k"]["clusters"] == 4 and passing["subsets"]["main"]["clusters"] == 4
    assert main["related - repo_2k"]["n"] == 6  # only the targets with a related stream
    assert set(main) == {f"{a} - {b}" for a, b in COMPARISONS}
    failing = summarise(data, fabricated(data, {"file": 0.5, "control": 0.2, "repo_2k": 0.3, "repo_8k": 0.35}),
                        resamples=500)
    assert failing["verdict"]["8k_below_2k"] is False and failing["verdict"]["control_about_file"] is False
    assert passing["means"]["repo_8k"]["ce"] == pytest.approx(3.1, abs=0.02) and passing["means"]["file"]["n"] == 11


def test_the_cluster_bootstrap_resamples_whole_clusters():
    """Ten clusters of 20 targets, each cluster with its own offset: resampling targets ignores that the targets of
    a cluster move together and gives a far too narrow interval; resampling clusters does not."""
    rng = np.random.default_rng(0)
    offsets = rng.normal(0, 1, 10)
    values = np.repeat(offsets, 20) + rng.normal(0, 0.05, 200)
    labels = np.repeat([f"c{i}" for i in range(10)], 20)
    flat = paired_bootstrap(values, resamples=2000, seed=1)
    clustered = paired_bootstrap(values, resamples=2000, seed=1, clusters=labels)
    assert clustered["clusters"] == 10 and flat["clusters"] == 200 and clustered["n"] == flat["n"] == 200
    assert clustered["mean"] == pytest.approx(flat["mean"])
    assert clustered["hi"] - clustered["lo"] > 3 * (flat["hi"] - flat["lo"])
    assert clustered["se"] == pytest.approx(offsets.std(ddof=1) / np.sqrt(10), rel=0.3)
    assert clustered["detectable"] == pytest.approx(2.8 * clustered["se"])
    # unequal cluster sizes: the mean over the drawn clusters' targets, not the mean of cluster means
    weighted = paired_bootstrap([0.0, 0.0, 0.0, 3.0], resamples=4000, seed=2, clusters=["a", "a", "a", "b"])
    assert weighted["mean"] == 0.75 and weighted["clusters"] == 2 and weighted["lo"] == 0.0 and weighted["hi"] == 3.0


# --- the command -----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def repo_export(trained_tokenizer, tmp_path_factory):
    from ncm_train.export import export_repo_model
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    torch.manual_seed(3)
    model = build_repo_model(vqvae, tiny_model_block()).eval()
    out = tmp_path_factory.mktemp("repo") / "export"
    # the export's own max_context (2 windows) is shorter than the set's streams: repo-eval makes room
    export_repo_model(out, model, trained_tokenizer["path"], generation={"max_context": 2 * WINDOW})
    return out


def test_the_command_writes_the_report_for_two_checkpoints(repo_export, tmp_path, capsys):
    from ncm_train.cli import main

    write_set(tmp_path / "set", targets=4)
    out = tmp_path / "out"
    main(["repo-eval", "--set", str(tmp_path / "set"), "--checkpoint-dir", str(repo_export), "--checkpoint-dir",
          str(repo_export), "--label", "g1", "--label", "final", "--out", str(out), "--device", "cpu",
          "--bootstrap", "200", "--batch-size", "2"])
    report = json.loads((out / "report.json").read_text())
    assert [c["label"] for c in report["checkpoints"]] == ["g1", "final"]
    first, second = (c["summary"] for c in report["checkpoints"])
    assert first["contexts"] == ["none", "file", "repo_1k", "repo_2k", "repo_4k", "repo_8k", "control", "related"]
    assert first["means"] == second["means"]  # the same model twice
    between = report["between_checkpoints"]["final - g1"]
    assert between["repo_8k"]["mean"] == 0.0 and between["gain 8k - 2k"]["mean"] == 0.0
    text = (out / "report.md").read_text()
    assert "## g1" in text and "## final" in text and "repo_8k - repo_2k" in text and "Between checkpoints" in text
    rows = [json.loads(line) for line in (out / "per_target.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and set(rows[0]["scores"]) == {"g1", "final"}
    assert rows[1]["component"] == "c1" and rows[1]["repo"] == "r1" and rows[1]["repo_type"] == "rails"
    assert report["set"]["components"] == 4
    assert all(m["token_acc"] is not None for m in rows[0]["scores"]["g1"].values())
    assert "wrote report.json" in capsys.readouterr().out


def test_the_command_takes_contexts_and_a_limit_and_refuses_bad_input(repo_export, tmp_path):
    from ncm_train.cli import main

    write_set(tmp_path / "set", targets=4)
    out = tmp_path / "out"
    main(["repo-eval", "--set", str(tmp_path / "set"), "--checkpoint-dir", str(repo_export), "--out", str(out),
          "--device", "cpu", "--contexts", "file,repo_8k", "--limit", "2", "--no-greedy", "--bootstrap", "50"])
    report = json.loads((out / "report.json").read_text())
    summary = report["checkpoints"][0]["summary"]
    assert summary["contexts"] == ["file", "repo_8k"] and summary["means"]["file"]["n"] == 2
    assert summary["means"]["file"]["token_acc"] is None and report["checkpoints"][0]["label"] == "export"
    for bad in (["--contexts", "repo_16k"], ["--label", "a", "--label", "b"], ["--batch-size", "0"]):
        with pytest.raises(SystemExit):
            main(["repo-eval", "--set", str(tmp_path / "set"), "--checkpoint-dir", str(repo_export), "--out",
                  str(out), "--device", "cpu", *bad])

