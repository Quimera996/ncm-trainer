"""Code generation perplexity: the perplexity of each text under a judge causal LM (default
Qwen/Qwen2.5-Coder-0.5B), the Ruby counterpart of upstream's GPT-2 genPPL (`evaluation/gen_ppl.py`).

As upstream: no prompt, every judge token after the first is scored, corpus perplexity =
exp(sum of token NLLs / number of scored tokens). Also: the mean and median per-text perplexity, a
seeded bootstrap 95 % interval of the corpus perplexity over texts, and the spread across generation
seeds when the samples carry more than one. Always read next to the judge's perplexity on real held-out
windows: a low value alone also rewards repetitive text, hence the repetition guard next to it: the mean
unigram entropy of each sample's token ids (`raw_ids`), as upstream's genPPL reports.

torch and transformers are imported only here, lazily: `uv run --with "transformers>=4.56" ncm-train ruby-eval
judge-ppl ...` (transformers 4.56 or later: the dtype= keyword)."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-0.5B"
DEFAULT_BATCH = 2  # 0.5B judge on ~110-token windows: under 4 GB peak RSS on CPU
PAD_MULTIPLE = 32


def pick_device(name: str = "auto") -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_judge(model_id: str = DEFAULT_MODEL, device: str = "auto", revision: str | None = None):
    """(model, tokenizer, device) in eval mode, float32."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    return model.to(device).eval(), tokenizer, device


def text_nll(
    model, tokenizer, texts: list[str], batch_size: int = DEFAULT_BATCH, max_length: int = 512, device: str = "cpu"
):
    """Per text: (sum of token NLLs in nats, number of scored tokens). Texts are batched by judge-token
    length to keep padding small. The loss is taken row by row on the scored positions only, so beyond the
    model's own logits only one length x vocab float32 block exists at a time."""
    import torch
    import torch.nn.functional as F

    sums = np.zeros(len(texts), dtype=np.float64)
    counts = np.zeros(len(texts), dtype=np.int64)
    lengths = [len(ids) for ids in tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            encoded = tokenizer(  # lengths padded to a multiple of 32: few distinct shapes, or CPU memory creeps
                [texts[i] for i in rows],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                pad_to_multiple_of=PAD_MULTIPLE,
            )
            ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            if ids.shape[1] < 2:
                continue  # nothing to score
            logits = model(input_ids=ids, attention_mask=mask).logits
            scored = mask[:, 1:].bool()
            for position, row in enumerate(rows):
                keep = scored[position]
                targets = ids[position, 1:][keep]
                if len(targets) == 0:
                    continue
                nll = F.cross_entropy(logits[position, :-1][keep].float(), targets, reduction="sum")
                sums[row] = float(nll.cpu())
                counts[row] = len(targets)
            del logits
    return sums, counts


def unigram_entropy(ids) -> float:
    """Entropy (nats) of the token-id frequencies of one sample: upstream genPPL's `entropy(ids)`."""
    _, counts = np.unique(np.asarray(ids), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def mean_unigram_entropy(id_lists) -> float:
    return float(np.mean([unigram_entropy(ids) for ids in id_lists if len(ids)]))


def ppl_stats(sums, counts, seeds: list | None = None, bootstrap: int = 1000, rng_seed: int = 0) -> dict:
    sums = np.asarray(sums, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    scored = counts > 0
    out: dict = {"n": int(len(sums)), "n_scored": int(scored.sum()), "tokens": int(counts.sum())}
    if not scored.any():
        return out
    out["corpus_ppl"] = math.exp(sums.sum() / counts.sum())
    per_text = np.exp(sums[scored] / counts[scored])
    out["mean_text_ppl"] = float(per_text.mean())
    out["median_text_ppl"] = float(np.median(per_text))
    if bootstrap:
        rng = np.random.default_rng(rng_seed)
        s, c = sums[scored], counts[scored]
        draws = np.concatenate(
            [  # in chunks of 100 resamples: memory stays ~100 x n
                np.exp(s[picks].sum(1) / c[picks].sum(1))
                for picks in (
                    rng.integers(0, len(s), size=(min(100, bootstrap - i), len(s))) for i in range(0, bootstrap, 100)
                )
            ]
        )
        out["corpus_ppl_ci95"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        out["bootstrap"] = bootstrap
    if seeds is not None and len(set(seeds)) > 1:
        per_seed = {}
        for seed in dict.fromkeys(seeds):
            rows = np.array([s == seed for s in seeds]) & scored
            if rows.any():
                per_seed[str(seed)] = math.exp(sums[rows].sum() / counts[rows].sum())
        values = np.array(list(per_seed.values()))
        out["per_seed_corpus_ppl"] = per_seed
        if len(values) > 1:
            out["seed_mean"] = float(values.mean())
            out["seed_std"] = float(values.std(ddof=1))
    return out


def render(report: dict) -> str:
    columns = [name for name in ("samples", "reference") if report.get(name)]
    rows = [
        ("corpus PPL", lambda r: f"{r['corpus_ppl']:.3f}"),
        (
            "95 % CI (bootstrap)",
            lambda r: "{:.3f}-{:.3f}".format(*r["corpus_ppl_ci95"]) if "corpus_ppl_ci95" in r else "-",
        ),
        ("mean / median text PPL", lambda r: f"{r['mean_text_ppl']:.3f} / {r['median_text_ppl']:.3f}"),
        ("seed mean ± std", lambda r: f"{r['seed_mean']:.3f} ± {r['seed_std']:.3f}" if "seed_std" in r else "-"),
        ("scored texts / tokens", lambda r: f"{r['n_scored']:,} / {r['tokens']:,}"),
        (
            "mean unigram entropy of raw_ids (nats)",
            lambda r: f"{r['mean_unigram_entropy']:.3f}" if "mean_unigram_entropy" in r else "-",
        ),
    ]
    lines = [
        f"judge: {report['judge']['model']} (max {report['judge']['max_length']} tokens, {report['judge']['device']})",
        "",
        "| metric | " + " | ".join(f"{c} (n={report[c]['n']:,})" for c in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for label, cell in rows:
        lines.append(
            f"| {label} | " + " | ".join(cell(report[c]) if "corpus_ppl" in report[c] else "-" for c in columns) + " |"
        )
    return "\n".join(lines)
