"""`ncm-train repo-eval`: does an ncm-repo model use its long context? (the M3 design notes, section 8,
"Repo completion").

The set (a directory, built by the data side; format versions 1 and 2):
    manifest.json   format_version, window, eos_token_id, contexts (name -> description), counts, files_sha256
    tokens.npy      uint16 token ids: every context stream and target window back to back
    targets.jsonl   one target per line (`--targets` reads another list of the set, e.g. targets whose window is in
                    the training data, kept apart):
        id, repo, component, family, repo_type (rails / gem), kind (model / controller / view / helper / lib / spec)
        target              {offset, length}: the window to predict (length = the model's window)
        contexts.<name>     {offset, length}: a raw stream the target follows (its last token is ctx_end)
        identifiers.elsewhere   {name: [paths]}: identifiers the target uses that only other repo files define
        elsewhere_visible.<context>   how many of those have a defining line inside that context
        copy_any            the window's start occurs verbatim in a context left of the same file part
        train_twin.clean    no known copy in the training data (format 1: near_twin.flag false)
    Context names: none (EOS + path header), file (+ the same-file prefix), repo_1k .. repo_8k (the last n - window
    repo tokens before the target), control (unrelated repo text of the 8k length, then the same file part), related
    (the spec / implementation partner file right before the same file part, 2k length). The same-file part sits at
    the end of every context; only what lies to its left changes, so a lower CE with more context does not come from
    more of the target's own file.

Per target and context (`score`):
    ce          teacher-forced code cross-entropy of the target window: the mean over all its codes (every level,
                level 0 included) of -log p(code | stream, the window's lower-level codes), from
                `RepoGenerator.write_window(codes=...)`, the runtime path tested equal to the training forward
    ce_levels   the same per level
    with greedy decoding (default; `greedy=False` skips it): the window written greedily (temperature 0) and decoded
    by the compressor, against the target's tokens:
    token_acc   share of the window's positions with the right token
    token_ce    cross-entropy of the target tokens under the compressor decoder's distribution given the greedy codes
                (the codes are the model's; a teacher-forced token CE does not exist: tokens come from codes)
    line_exact  the first line of the written text equals the target's first line
    edit_sim    difflib similarity of the written text and the target text
    ident_recall  share of the target's identifiers (3+ characters) that the written text contains (None without any)
    seconds     wall time per target of the context's passes (prefill, teacher-forced window, greedy window, decode)

Every stream is run as written: no EOS is added (the set's file starts already hold theirs). The generator is built
with room for the longest stream plus one window, whatever the export's own `max_context` is, so a checkpoint trained
at 2k is scored at 8k too (its positions beyond 2k were never trained: that is the point of scoring it).

Summary (`summarise`): mean of every metric per context; CE per subset: `main` (every target without a verbatim
copy of its window in a context: the means and the verdict), `clean` (main and no known copy in training), the
identifiers-defined-elsewhere targets, those whose definition is inside 8k but not 2k, each repo type and kind, and
`all` / `copy_in_context` for reference; for each pair in COMPARISONS (target CE of the first context minus the second;
negative: the first context helps) the mean and a 95 % interval of a cluster bootstrap that resamples components
(targets of one repo family move together), with the number of clusters and the difference detectable at 80 % power.
Verdict: CE(8k) < CE(2k) < CE(file) beyond the interval, and control about file: the whole interval of CE(control) -
CE(file) within a quarter of CE(file) - CE(8k). With several checkpoints, the later ones are also compared with the
first (e.g. the 2k phase's last checkpoint first, then the final one): per context CE(later) - CE(first), and the
change of the 8k gain.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SET_FORMAT_VERSION = 2
READABLE_FORMATS = (1, 2)
GREEDY = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
CONTEXT_ORDER = ("none", "file", "repo_1k", "repo_2k", "repo_4k", "repo_8k", "control", "related")
# (a, b): target CE in context a minus in context b, paired over the targets that have both
COMPARISONS = (
    ("repo_8k", "repo_2k"),
    ("repo_2k", "file"),
    ("repo_8k", "control"),
    ("control", "file"),
    ("file", "none"),
    ("repo_4k", "repo_2k"),
    ("repo_8k", "repo_4k"),
    ("related", "repo_2k"),
    ("repo_8k", "file"),
)
METRICS = ("ce", "token_acc", "token_ce", "line_exact", "edit_sim", "ident_recall")
_IDENT = re.compile(r"(?<![\w@$:])[A-Za-z_]\w*[?!]?")
_KEYWORDS = frozenset("and begin break case class def defined? do else elsif end ensure false for if in module next "
                      "nil not or redo rescue retry return self super then true undef unless until when while yield "
                      "the".split())


# --- the set ---------------------------------------------------------------------------------------------------------


@dataclass
class RepoEvalSet:
    directory: Path
    manifest: dict
    targets: list[dict]
    tokens: np.ndarray

    @property
    def window(self) -> int:
        return int(self.manifest["window"])

    def ids(self, span: dict) -> np.ndarray:
        return np.asarray(self.tokens[int(span["offset"]): int(span["offset"]) + int(span["length"])], np.int64)

    def contexts(self) -> list[str]:
        """Every context name the targets hold, in CONTEXT_ORDER (others after, sorted)."""
        names = {name for target in self.targets for name in target["contexts"]}
        return [n for n in CONTEXT_ORDER if n in names] + sorted(names - set(CONTEXT_ORDER))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_set(directory: str | Path, limit: int | None = None, targets_file: str = "targets.jsonl") -> RepoEvalSet:
    """The set in `directory` (format above), its files checked against the manifest's SHA-256s when it has them;
    `limit` keeps the first targets; `targets_file`: another target list of the set (e.g. the targets whose window
    is in the training data, kept apart for the report)."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format_version") not in READABLE_FORMATS:
        raise ValueError(f"{directory}: set format {manifest.get('format_version')!r}, this reads "
                         f"{', '.join(map(str, READABLE_FORMATS))}")
    for name, expected in (manifest.get("files_sha256") or {}).items():
        if _sha256(directory / name) != expected:
            raise ValueError(f"{directory / name}: SHA-256 differs from the manifest")
    tokens = np.load(directory / "tokens.npy", mmap_mode="r")
    lines = (directory / targets_file).read_text().splitlines()
    targets = [json.loads(line) for line in lines if line.strip()]
    if limit is not None:
        targets = targets[: int(limit)]
    window = int(manifest["window"])
    for target in targets:
        spans = [target["target"], *target["contexts"].values()]
        if int(target["target"]["length"]) != window:
            raise ValueError(f"target {target['id']}: {target['target']['length']} tokens, the window is {window}")
        if any(int(s["length"]) < 1 or int(s["offset"]) < 0 or int(s["offset"]) + int(s["length"]) > len(tokens)
               for s in spans):
            raise ValueError(f"target {target['id']}: a span lies outside tokens.npy (or is empty)")
    return RepoEvalSet(directory, manifest, targets, tokens)


# --- scoring ---------------------------------------------------------------------------------------------------------


def identifiers(text: str) -> set[str]:
    return {word for word in _IDENT.findall(text) if len(word) >= 3 and word not in _KEYWORDS}


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0].rstrip()


def text_metrics(written: str, target: str) -> dict:
    """line_exact, edit_sim and ident_recall of a written window against the target (texts)."""
    wanted = identifiers(target)
    found = identifiers(written)
    return {
        "line_exact": float(_first_line(written) == _first_line(target)),
        "edit_sim": difflib.SequenceMatcher(None, written, target, autojunk=False).ratio(),
        "ident_recall": (len(wanted & found) / len(wanted)) if wanted else None,
    }


def level_ce(logits: list[torch.Tensor], codes: torch.Tensor) -> torch.Tensor:
    """Per row and code the cross-entropy of `codes` [batch, sum(levels)] under the per-level logits
    ([batch, l_k, codebook_k] each, level 0 first): [batch, sum(levels)]."""
    out, start = [], 0
    for level_logits in logits:
        length = level_logits.shape[1]
        chosen = codes[:, start:start + length].long()
        flat = level_logits.float().reshape(-1, level_logits.shape[-1])
        out.append(F.cross_entropy(flat, chosen.reshape(-1), reduction="none").view(chosen.shape))
        start += length
    return torch.cat(out, dim=1)


# Target windows encoded at a time: the quantizer's distance matrices and their temporaries take ~25 MB per window at
# 32k / 4,096 codes (measured: 80 windows at once peaked 2 GB above the model on CPU).
ENCODE_WINDOWS = 8


@torch.no_grad()
def target_codes(vqvae, windows: np.ndarray, device) -> torch.Tensor:
    """The compressor's codes of every target window ([N, window] ids): [N, sum(levels)], ENCODE_WINDOWS at a time."""
    from ncm_train.runtime import no_autocast

    tokens = torch.as_tensor(windows, dtype=torch.long, device=device)
    with no_autocast(torch.device(device).type):
        return torch.cat([vqvae.encode(part) for part in tokens.split(ENCODE_WINDOWS)], dim=0)


@torch.no_grad()
def score(generator, data: RepoEvalSet, contexts: list[str] | None = None, batch_size: int = 1, greedy: bool = True,
          decode=None, progress=None) -> dict:
    """Per target id, per context its metrics (module docstring). `generator`: a `RepoGenerator` whose
    `max_context` holds the longest stream plus one window; `decode(ids) -> str` for the text metrics (greedy);
    `batch_size`: streams of one length run together. Returns {"targets": {id: {context: metrics}}, "seconds":
    {context: seconds per target}}."""
    from ncm_train.runtime import no_autocast

    model = generator.model
    vqvae = generator.vqvae
    window = int(model.window)
    if data.window != window:
        raise ValueError(f"the set's window is {data.window} tokens, the model's {window}")
    vocab = int(model.ctx_wte.weight.shape[0])
    top = int(np.max(data.tokens)) if len(data.tokens) else 0
    if top >= vocab:
        raise ValueError(f"the set holds token id {top}; the model's vocabulary has {vocab}")
    names = contexts or data.contexts()
    longest = max(int(t["contexts"][n]["length"]) for t in data.targets for n in names if n in t["contexts"])
    if longest > generator.capacity:
        raise ValueError(f"a stream of {longest} tokens is longer than the {generator.capacity} the generator "
                         f"writes a window from")
    if greedy and decode is None:
        raise ValueError("greedy metrics need a decode function")
    device = generator.device
    windows = np.stack([data.ids(t["target"]) for t in data.targets])
    codes = target_codes(vqvae, windows, device)
    target_ids = torch.as_tensor(windows, dtype=torch.long, device=device)
    target_text = [decode(w.tolist()) for w in windows] if greedy else None
    levels = list(model.levels)
    results: dict[str, dict] = {t["id"]: {} for t in data.targets}
    seconds: dict[str, float] = {}
    for name in names:
        members = [i for i, t in enumerate(data.targets) if name in t["contexts"]]
        by_length: dict[int, list[int]] = {}
        for i in members:
            by_length.setdefault(int(data.targets[i]["contexts"][name]["length"]), []).append(i)
        spent = 0.0
        for length, rows in sorted(by_length.items()):
            for first in range(0, len(rows), int(batch_size)):
                part = rows[first:first + int(batch_size)]
                stream = torch.as_tensor(np.stack([data.ids(data.targets[i]["contexts"][name]) for i in part]),
                                         dtype=torch.long, device=device)
                started = time.perf_counter()
                state = generator.prefill(stream)
                forced = generator.write_window(state, codes=codes[part])
                ce = level_ce(forced.logits, codes[part]).cpu()
                extra = [{} for _ in part]
                if greedy:
                    written = generator.write_window(state, GREEDY)
                    with no_autocast(device.type):
                        logits = vqvae.decoder(written.latent.float())
                    guess = logits.argmax(dim=-1)
                    wanted = target_ids[part]
                    token_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), wanted.reshape(-1),
                                               reduction="none").view(wanted.shape).mean(dim=1).cpu()
                    token_acc = (guess == wanted).float().mean(dim=1).cpu()
                    for k, (i, row) in enumerate(zip(part, guess.tolist(), strict=True)):
                        extra[k] = {"token_acc": float(token_acc[k]), "token_ce": float(token_ce[k]),
                                    **text_metrics(decode(row), target_text[i])}
                state.release()
                elapsed = time.perf_counter() - started
                spent += elapsed
                for k, i in enumerate(part):
                    per_level, start = [], 0
                    for level_length in levels:
                        per_level.append(float(ce[k, start:start + level_length].mean()))
                        start += level_length
                    results[data.targets[i]["id"]][name] = {
                        "ce": float(ce[k].mean()), "ce_levels": per_level, "length": length,
                        "seconds": elapsed / len(part), **extra[k],
                    }
                if progress is not None:
                    progress(name, len(part))
        seconds[name] = spent / len(members) if members else 0.0
    return {"targets": results, "seconds": seconds}


# --- statistics ------------------------------------------------------------------------------------------------------


def paired_bootstrap(differences, resamples: int = 10000, seed: int = 0, level: float = 0.95,
                     clusters=None) -> dict:
    """Mean of paired differences and its percentile bootstrap interval. With `clusters` (one label per difference,
    e.g. the target's component) the bootstrap resamples whole clusters with replacement and takes the mean over the
    targets of the drawn clusters (cluster bootstrap: targets of one repo family are not independent); else it
    resamples targets. `se`: the standard deviation of the resampled means; `detectable`: 2.8 x se, the true
    difference a test at 5 % (two-sided) finds with 80 % power at this spread; `below_zero`: share of resampled
    means below 0; `clusters`: how many clusters (targets when not clustered)."""
    values = np.asarray(differences, dtype=np.float64)
    n = len(values)
    if n == 0:
        return {"n": 0, "clusters": 0, "mean": None, "lo": None, "hi": None, "se": None, "detectable": None,
                "below_zero": None}
    if clusters is None:
        sums, counts = values, np.ones(n)
    else:
        _, label = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)
        sums = np.bincount(label, weights=values)
        counts = np.bincount(label).astype(np.float64)
    k = len(sums)
    rng = np.random.default_rng(seed)
    means = np.empty(int(resamples))
    step = max(1, (1 << 22) // k)  # resamples per chunk: ~4M indices at a time
    for first in range(0, int(resamples), step):
        count = min(step, int(resamples) - first)
        drawn = rng.integers(0, k, size=(count, k))
        means[first:first + count] = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    alpha = (1.0 - level) / 2
    se = float(means.std(ddof=1)) if len(means) > 1 else 0.0
    return {"n": n, "clusters": k, "mean": float(values.mean()), "lo": float(np.quantile(means, alpha)),
            "hi": float(np.quantile(means, 1 - alpha)), "se": se, "detectable": 2.8 * se,
            "below_zero": float((means < 0).mean())}


def cluster_of(target: dict) -> str:
    """The bootstrap cluster of a target: its component (fork family as the split step joined it), else its repo."""
    return str(target.get("component") or target.get("repo") or target["id"])


def is_clean(target: dict) -> bool:
    """No known copy in the training data (set format 2: train_twin.clean; format 1: near_twin.flag)."""
    if "train_twin" in target:
        return bool(target["train_twin"].get("clean", False))
    return not (target.get("near_twin") or {}).get("flag", False)


def subsets(data: RepoEvalSet) -> dict[str, list[str]]:
    """Target ids per subset. `main`: every target without its window copied verbatim into a left context
    (copy_in_context; the verdict uses it); `clean`: main and no known copy in the training data (no train fork
    family, no window span in train, low same-path file overlap); inside main: identifiers defined only elsewhere,
    such a definition more visible at 8k than at 2k, each repo type and kind; `all` and `copy_in_context` for
    reference."""
    targets = data.targets
    main = [t for t in targets if not t.get("copy_any", False)]
    out = {"main": [t["id"] for t in main], "clean": [t["id"] for t in main if is_clean(t)]}
    out["ident_elsewhere"] = [t["id"] for t in main if (t.get("identifiers") or {}).get("elsewhere")]
    out["elsewhere_more_at_8k"] = [
        t["id"] for t in main
        if (t.get("elsewhere_visible") or {}).get("repo_8k", 0) > (t.get("elsewhere_visible") or {}).get("repo_2k", 0)
    ]
    for repo_type in sorted({t.get("repo_type") for t in main if t.get("repo_type")}):
        out[f"type:{repo_type}"] = [t["id"] for t in main if t.get("repo_type") == repo_type]
    for kind in sorted({t.get("kind") for t in main if t.get("kind")}):
        out[f"kind:{kind}"] = [t["id"] for t in main if t.get("kind") == kind]
    out["all"] = [t["id"] for t in targets]
    out["copy_in_context"] = [t["id"] for t in targets if t.get("copy_any", False)]
    return {name: ids for name, ids in out.items() if ids or name in ("main", "clean", "all")}


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


# The control matches the file-only context when |CE(control) - CE(file)| stays within this share of the 8k gain
# (CE(file) - CE(8k)): the whole bootstrap interval of the difference inside +-margin.
EQUIVALENCE_SHARE = 0.25


def summarise(data: RepoEvalSet, scored: dict, resamples: int = 10000, seed: int = 0) -> dict:
    """Means per context, CE by subset, and the cluster-bootstrap comparisons (module docstring). The verdict is on
    the `main` subset."""
    per_target = scored["targets"]
    names = [n for n in data.contexts() if any(n in r for r in per_target.values())]
    groups = subsets(data)
    cluster = {t["id"]: cluster_of(t) for t in data.targets}
    main_ids = set(groups["main"])
    means = {}
    for name in names:
        rows = [r[name] for i, r in per_target.items() if name in r and i in main_ids]
        means[name] = {"n": len(rows), **{m: _mean(row.get(m) for row in rows) for m in METRICS}}
    by_subset = {}
    for group, ids in groups.items():
        block = {"n": len(ids), "clusters": len({cluster[i] for i in ids}), "ce": {}}
        for name in names:
            block["ce"][name] = _mean(per_target[i][name]["ce"] for i in ids if name in per_target.get(i, {}))
        comparisons = {}
        for a, b in COMPARISONS:
            both = [i for i in ids if a in per_target.get(i, {}) and b in per_target.get(i, {})]
            if both:
                pairs = [per_target[i][a]["ce"] - per_target[i][b]["ce"] for i in both]
                comparisons[f"{a} - {b}"] = paired_bootstrap(pairs, resamples, seed,
                                                             clusters=[cluster[i] for i in both])
        block["comparisons"] = comparisons
        by_subset[group] = block
    main = by_subset["main"]["comparisons"]

    def beyond(key: str) -> bool | None:
        found = main.get(key)
        return None if found is None else found["hi"] < 0

    control = main.get("control - file")
    gain = main.get("repo_8k - file")
    margin = None if gain is None else EQUIVALENCE_SHARE * -gain["mean"]
    about = None
    if control is not None and margin is not None:
        about = margin > 0 and -margin < control["lo"] and control["hi"] < margin
    verdict = {
        "8k_below_2k": beyond("repo_8k - repo_2k"),
        "2k_below_file": beyond("repo_2k - file"),
        "8k_below_control": beyond("repo_8k - control"),
        "control_about_file": about,
        "equivalence_margin": margin,
    }
    return {"contexts": names, "means": means, "subsets": by_subset, "verdict": verdict,
            "seconds_per_target": scored.get("seconds", {})}


def compare_checkpoints(data: RepoEvalSet, first: dict, later: dict, resamples: int = 10000, seed: int = 0) -> dict:
    """Per context CE(later) - CE(first), paired over targets, and the change of the 8k gain
    ((8k - 2k) later minus (8k - 2k) first)."""
    a, b = first["targets"], later["targets"]
    cluster = {t["id"]: cluster_of(t) for t in data.targets}
    main = set(subsets(data)["main"])
    out = {}
    for name in data.contexts():
        ids = [i for i in a if i in main and name in a[i] and name in b.get(i, {})]
        if ids:
            out[name] = paired_bootstrap([b[i][name]["ce"] - a[i][name]["ce"] for i in ids], resamples, seed,
                                         clusters=[cluster[i] for i in ids])
    ids = [i for i in a if i in main and all(n in a[i] and n in b.get(i, {}) for n in ("repo_8k", "repo_2k"))]
    if ids:
        gains = [(b[i]["repo_8k"]["ce"] - b[i]["repo_2k"]["ce"]) - (a[i]["repo_8k"]["ce"] - a[i]["repo_2k"]["ce"])
                 for i in ids]
        out["gain 8k - 2k"] = paired_bootstrap(gains, resamples, seed, clusters=[cluster[i] for i in ids])
    return out


# --- report ----------------------------------------------------------------------------------------------------------


def _fmt(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _interval(found: dict) -> str:
    return f"{_fmt(found['mean'], 4)} [{_fmt(found['lo'], 4)}, {_fmt(found['hi'], 4)}]"


def markdown(report: dict) -> str:
    """The report as markdown: per checkpoint the CE per context, the comparisons, the subsets and the speed."""
    lines = ["# Repo completion", ""]
    info = report["set"]
    lines += [f"Set: {info['targets']} targets from {info.get('repos', '?')} repos ({info.get('components', '?')} "
              f"components), window {info['window']}. CE: teacher-forced code cross-entropy of the target window "
              f"(nats per code, lower is better). Means and the verdict: the `main` subset (targets without a verbatim "
              f"copy of their window in a context). Differences: first context minus second, mean [95 % interval of a "
              f"bootstrap that resamples components]; below 0 means the first context helps.", ""]
    for checkpoint in report["checkpoints"]:
        summary = checkpoint["summary"]
        names = summary["contexts"]
        lines += [f"## {checkpoint['label']}", "", "| context | n | CE | token acc | line exact | edit sim | "
                  "ident recall | s / target |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            m = summary["means"][name]
            lines.append(f"| {name} | {m['n']} | {_fmt(m['ce'])} | {_fmt(m['token_acc'])} | {_fmt(m['line_exact'])} | "
                         f"{_fmt(m['edit_sim'])} | {_fmt(m['ident_recall'])} | "
                         f"{_fmt(summary['seconds_per_target'].get(name), 2)} |")
        verdict = summary["verdict"]
        lines += ["", f"Pass rule: CE(8k) < CE(2k) < CE(file) beyond the interval, control about file. "
                      f"8k < 2k: {verdict['8k_below_2k']}; 2k < file: {verdict['2k_below_file']}; "
                      f"8k < control: {verdict['8k_below_control']}; control about file (within "
                      f"{_fmt(verdict.get('equivalence_margin'))}, a quarter of CE(file) - CE(8k)): "
                      f"{verdict['control_about_file']}.", ""]
        found = summary["subsets"]["main"]["comparisons"].get("repo_8k - repo_2k")
        if found:
            lines += [f"Detectable with 80 % power at this spread (2.8 x bootstrap SE): {_fmt(found['detectable'], 4)} "
                      f"nats per code for CE(8k) - CE(2k) ({found['n']} targets, {found['clusters']} components).", ""]
        groups = list(summary["subsets"])
        keys = [f"{a} - {b}" for a, b in COMPARISONS]
        keys = [k for k in keys if any(k in summary["subsets"][g]["comparisons"] for g in groups)]
        lines += ["| subset | n | clusters | " + " | ".join(keys) + " |", "|---|---:|---:|" + "---|" * len(keys)]
        for group in groups:
            block = summary["subsets"][group]
            cells = [_interval(block["comparisons"][k]) if k in block["comparisons"] else "-" for k in keys]
            lines.append(f"| {group} | {block['n']} | {block['clusters']} | " + " | ".join(cells) + " |")
        lines += ["", "| subset | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for group in groups:
            ce = summary["subsets"][group]["ce"]
            lines.append(f"| {group} | " + " | ".join(_fmt(ce.get(n)) for n in names) + " |")
        lines.append("")
    if report.get("between_checkpoints"):
        lines += ["## Between checkpoints", "", "CE(later) - CE(first), per context; `gain 8k - 2k`: the change of "
                  "CE(8k) - CE(2k).", ""]
        for label, found in report["between_checkpoints"].items():
            lines += [f"### {label}", "", "| context | n | clusters | difference |", "|---|---:|---:|---|"]
            lines += [f"| {name} | {r['n']} | {r['clusters']} | {_interval(r)} |" for name, r in found.items()]
            lines.append("")
    return "\n".join(lines) + "\n"


# --- the command -----------------------------------------------------------------------------------------------------


def run(set_dir: str | Path, checkpoint_dirs: list[str], out_dir: str | Path, labels: list[str] | None = None,
        contexts: list[str] | None = None, limit: int | None = None, batch_size: int = 1, device: str = "auto",
        precision: str = "fp32", resamples: int = 10000, seed: int = 0, greedy: bool = True,
        targets_file: str = "targets.jsonl", log=None) -> dict:
    """Score the set with every checkpoint (exports of ncm-repo models), write report.json, report.md and
    per_target.jsonl into `out_dir`; returns the report."""
    from ncm_train.repo_runtime import RepoGenerator, RepoRuntime

    log = log or (lambda message: print(message, flush=True))
    if not checkpoint_dirs:
        raise ValueError("give at least one checkpoint directory")
    labels = list(labels or [])
    if labels and len(labels) != len(checkpoint_dirs):
        raise ValueError(f"{len(labels)} labels for {len(checkpoint_dirs)} checkpoints")
    labels = labels or [Path(d).name for d in checkpoint_dirs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must differ: {labels}")
    data = load_set(set_dir, limit, targets_file)
    names = contexts or data.contexts()
    unknown = sorted(set(names) - set(data.contexts()))
    if unknown:
        raise ValueError(f"the set has no context {', '.join(unknown)} (it has {', '.join(data.contexts())})")
    longest = max(int(t["contexts"][n]["length"]) for t in data.targets for n in names if n in t["contexts"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"set": {"dir": str(Path(set_dir)), "dataset": data.manifest.get("dataset"),
                      "targets": len(data.targets), "repos": len({t.get("repo") for t in data.targets}),
                      "components": len({cluster_of(t) for t in data.targets}),
                      "window": data.window, "files_sha256": data.manifest.get("files_sha256")},
              "settings": {"contexts": names, "limit": limit, "targets_file": targets_file, "batch_size": batch_size,
                           "device": device,
                           "precision": precision, "bootstrap_resamples": resamples, "seed": seed, "greedy": greedy},
              "checkpoints": []}
    scored_all = []
    for label, checkpoint_dir in zip(labels, checkpoint_dirs, strict=True):
        runtime = RepoRuntime(checkpoint_dir, device=device, precision=precision)
        generator = RepoGenerator(runtime.model, max_context=longest + data.window,
                                  autocast=runtime.generator.autocast)
        log(f"[repo-eval] {label}: {len(data.targets)} targets x {len(names)} contexts on {runtime.device}")
        started = time.perf_counter()
        totals = {n: sum(1 for t in data.targets if n in t["contexts"]) for n in names}
        done: dict[str, int] = {}

        def progress(name: str, count: int, label=label, totals=totals, done=done, started=started) -> None:
            done[name] = done.get(name, 0) + count
            if done[name] == totals[name]:
                log(f"[repo-eval] {label}: {name} done ({totals[name]} targets, "
                    f"{time.perf_counter() - started:.0f} s so far)")

        scored = score(generator, data, names, batch_size, greedy, decode=runtime.decode, progress=progress)
        summary = summarise(data, scored, resamples, seed)
        report["checkpoints"].append({"label": label, "dir": str(checkpoint_dir), "provenance": runtime.provenance,
                                      "seconds": round(time.perf_counter() - started, 2), "summary": summary})
        scored_all.append(scored)
        del generator, runtime
    if len(scored_all) > 1:
        report["between_checkpoints"] = {
            f"{label} - {labels[0]}": compare_checkpoints(data, scored_all[0], scored, resamples, seed)
            for label, scored in zip(labels[1:], scored_all[1:], strict=True)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(markdown(report), encoding="utf-8")
    with open(out_dir / "per_target.jsonl", "w", encoding="utf-8") as stream:
        for target in data.targets:
            row = {"id": target["id"], "kind": target.get("kind"), "repo": target.get("repo"),
                   "component": target.get("component"), "family": target.get("family"),
                   "repo_type": target.get("repo_type"), "copy_any": target.get("copy_any", False),
                   "clean": is_clean(target),
                   "scores": {label: scored["targets"][target["id"]] for label, scored in
                              zip(labels, scored_all, strict=True)}}
            stream.write(json.dumps(row) + "\n")
    log(f"[repo-eval] wrote report.json, report.md and per_target.jsonl into {out_dir}")
    return report
