"""Syntax-guided search: the continuation model writes a window, Ruby's own parser (Prism) checks it, the
windows that are only unfinished go back in as the prompt for the next window.

Per MultiPL-E problem (`search_problem`):

1. Round 1: K candidates of one window each, prompted by the problem's prompt.
2. Every candidate is checked (`verdict`): its completion so far (all its windows, prompt whitespace healed as
   `ncm-train continue` does) is cut at the problem's stop tokens, and `prompt + cut` is parsed. A head or other
   error the prompt alone already has (same type at the same offset) does not count ("excused"); one that is tail
   in the prompt alone (it stops there) counts once the completion makes it head or other. Error classes are
   `syntax.classify_error`'s, except two that more text cannot fix (`classify`): a stray closer (`end`) is head
   even at the very end, and "unexpected X, expecting end-of-input" (a token where the statement should end) is
   other, even at the very end.
   * dead: a head or other error the completion brought in; or it is unfinished (tail errors) but cannot go on: a
     stop token cut it, or the model wrote its end token;
   * done: no error the completion brought in and no tail error left (the function is closed);
   * alive: tail errors only (the text stops too early: a missing `end`, `)`, ...), and the model can go on.
   `unclosed` counts the `*_term` errors among them (a construct without its closer: `end`, `)`, quote, ...).
3. Up to B alive candidates are kept (`--keep-rule`): fewest-unclosed (default: fewest unclosed constructs, then
   sampling order) or random (shuffled by an RNG seeded from the seed and the problem's name); identical
   completions count once. Nothing is kept after the last round or once S candidates are done. Round r + 1
   spends K windows again, split over the kept candidates (K // kept each, the remainder to the first ones), each
   window prompted by the last 128 tokens of prompt + that candidate's windows. A round with no alive candidate is
   followed by a round of K fresh windows from the prompt (`restart`, default; without it the search stops
   there), so the budget is spent. At most R rounds; the search stops early once S candidates are done.
4. Exactly S completions come out (`fill`): the done ones in the order found, then alive ones (deepest path first,
   then fewest unclosed constructs, then longest), then dead ones (fewest brought-in errors, then deepest); if all the
   candidates are still fewer than S, the list is repeated (a repeated completion is the same sample again).
   Completions are written cut at the stop tokens (what `ruby-eval passk` runs anyway; `passk --no-truncate` is
   no different for them).

Budget: at most K x R windows per problem, the budget of plain `ncm-train continue --samples S --windows W` when
K x R = S x W (defaults: K 20, R 3 = S 20, W 3). The windows really generated are in each output record.
The S completions are not independent samples (siblings share windows): pass@k is that of this set of S.

Trace (`--trace`, one self-contained JSON object per problem; `search-show` prints one, `search-link` adds the
test results of `passk --results`):

    name, prompt, stop_tokens, settings, windows, budget,
    prompt_errors: the prompt's own Prism errors (`error_record`),
    rounds: [{round, windows,
              inputs: [{parent, prompt_text: the exact text the model was given (the window cut, padding left out),
                        prompt_tokens, padded, windows, prefix_ids: the token ids given (padding included)}],
              candidates: [{id, parent, path, round, raw: the window as the model wrote it (decoded),
                            window_ids: its token ids (up to and with the end token),
                            raw_completion: all the path's windows, healed, before the stop-token cut,
                            completion: after the cut, stop_token: the one that cut it (null: none), eos,
                            checked: the text Prism parsed (prompt + completion),
                            verdict, reason, unclosed, tail, errors: [error_record], kept,
                            decision: why kept or dropped}],
              kept: [ids of the candidates that became the next round's prompts],
              next: what the next round samples from ("continue <ids>" or "restart from the prompt: ..."),
              stopped: why the search ended after this round (null: it went on)}],
    final: [{index, id, path, verdict, completion, sha256: of the completion}] (+ status, passed, exit_code, stderr
           after `search-link`)

`error_record`: {type, message, class: tail / head / other, line, column (1-based; column in characters),
start, end (byte offsets in the checked text), in_prompt: the prompt alone has it (same type and offset),
excused: in_prompt and not tail in the prompt alone, so it does not count}."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ncm_train.ruby_eval.passk import Problem
from ncm_train.ruby_eval.syntax import HEAD_TOKEN, classify_error, clean

KEEP_RULES = ("fewest-unclosed", "random")
_UNCLOSED = re.compile(r"_term(_|$)")  # Prism's "expected a closer" error types


@dataclass(frozen=True)
class Settings:
    candidates: int = 20  # K: windows per round
    keep: int = 4  # B: alive candidates carried to the next round
    rounds: int = 3  # R
    samples: int = 20  # S: completions written per problem
    keep_rule: str = "fewest-unclosed"
    restart: bool = True  # a round without an alive candidate: the next one samples from the prompt again

    def __post_init__(self) -> None:
        for name in ("candidates", "keep", "rounds", "samples"):
            if getattr(self, name) < 1:
                raise ValueError(f"--{name} must be at least 1, got {getattr(self, name)}")
        if self.keep_rule not in KEEP_RULES:
            raise ValueError(f"--keep-rule must be one of {', '.join(KEEP_RULES)}, got {self.keep_rule!r}")

    @property
    def budget(self) -> int:
        return self.candidates * self.rounds


class Model(Protocol):
    """What the search needs of a continuation model (`RuntimeModel` wraps upstream's `Generator`)."""

    window: int  # tokens per window (the prompt length)
    eos: int
    pad: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def seed(self, value: int) -> None: ...

    def sample(self, prefixes: list[list[int]]) -> list[list[int]]:
        """One window per prefix (each `window` tokens long)."""
        ...


@dataclass(eq=False)
class Candidate:
    id: str  # "<round>.<index>"
    parent: Candidate | None
    round: int
    window_ids: list[int]
    generated: list[int]  # every token after the prompt: the parents' windows and this one
    raw: str = ""  # this window, decoded
    raw_completion: str = ""  # healed, before the stop-token cut
    completion: str = ""  # after the cut
    stop_token: str | None = None
    aligned: bool = True  # the model's text started with the prompt's trailing whitespace
    eos: bool = False
    checked: str = ""
    verdict: str = ""
    reason: str = ""
    unclosed: int = 0  # `*_term` errors: constructs without their closer
    tail: int = 0  # tail errors (unclosed ones included)
    errors: list[dict] = field(default_factory=list)  # every Prism error of `checked`
    kept: bool = False
    decision: str = ""

    @property
    def stopped(self) -> bool:
        return self.stop_token is not None

    @property
    def bad(self) -> list[dict]:
        """The head / other errors the completion brought in."""
        return [e for e in self.errors if e["class"] != "tail" and not e["excused"]]

    @property
    def path(self) -> list[str]:
        node, out = self, []
        while node is not None:
            out.append(node.id)
            node = node.parent
        return out[::-1]

    def trace(self) -> dict:
        return {
            "id": self.id,
            "parent": self.parent.id if self.parent else None,
            "path": self.path,
            "round": self.round,
            "raw": self.raw,
            "window_ids": self.window_ids,
            "window_tokens": len(self.window_ids),
            "raw_completion": self.raw_completion,
            "completion": self.completion,
            "stop_token": self.stop_token,
            "eos": self.eos,
            "whitespace_aligned": self.aligned,
            "checked": self.checked,
            "verdict": self.verdict,
            "reason": self.reason,
            "unclosed": self.unclosed,
            "tail": self.tail,
            "errors": self.errors,
            "kept": self.kept,
            "decision": self.decision,
        }


def cut_at_stop(completion: str, stop_tokens: tuple[str, ...]) -> tuple[str, str | None]:
    """`passk.truncate`, and which stop token cut (the first one found; None: none)."""
    best, token = len(completion), None
    for stop in stop_tokens:
        index = completion.find(stop)
        if index != -1 and index < best:
            best, token = index, stop
    return completion[:best], token


def locate(text: str, offset: int) -> tuple[int, int]:
    """1-based line and column (in characters) of a byte offset of `text`."""
    head = clean(text).encode("utf-8")[:offset].decode("utf-8", errors="replace")
    return head.count("\n") + 1, len(head) - (head.rfind("\n") + 1) + 1


def error_key(error: list) -> tuple:
    return error[0], error[2]  # type, start offset


def classify(error: list, text: str) -> str:
    """`syntax.classify_error`, with two changes, as writing more text cannot fix these errors: a closer with no
    opener ("unexpected 'end', ignoring it") is head wherever it is, and "unexpected ')', expecting end-of-input" (a
    token where the statement should end; only "unexpected end-of-input" is the text stopping) is other wherever it
    is. `classify_error` calls both tail at the very end of the text."""
    kind, _level, _start, _end, message = error
    if kind == "unexpected_token_ignore" and HEAD_TOKEN.match(message):
        return "head"
    if "expecting end-of-input" in message and not message.startswith("unexpected end-of-input"):
        return "other"
    return classify_error(error, text)


def error_record(error: list, text: str, prompt_keys: dict[tuple, str]) -> dict:
    """`prompt_keys`: the prompt's own errors, `error_key` -> their class in the prompt alone (`prompt_classes`)."""
    kind, _level, start, end, message = error
    line, column = locate(text, start)
    return {
        "type": kind,
        "message": message,
        "class": classify(error, text),
        "line": line,
        "column": column,
        "start": start,
        "end": end,
        "in_prompt": error_key(error) in prompt_keys,
        "excused": prompt_keys.get(error_key(error), "tail") != "tail",
    }


def prompt_classes(prompt: str, parsed: dict) -> dict[tuple, str]:
    """`error_key` -> class of each of the prompt's own errors, in the prompt alone."""
    return {error_key(e): classify(e, prompt) for e in parsed["errors"]}


def verdict(prompt: str, completion: str, stopped: bool, eos: bool, parsed: dict, prompt_keys: dict) -> dict:
    """{verdict, reason, unclosed, tail, errors} of `prompt + completion` from its Prism result `parsed` (see the
    module doc). `prompt_keys`: `prompt_classes` of the prompt alone."""
    text = clean(prompt + completion)
    errors = [error_record(e, text, prompt_keys) for e in parsed["errors"]]
    tail = sum(e["class"] == "tail" for e in errors)
    unclosed = sum(e["class"] == "tail" and bool(_UNCLOSED.search(e["type"])) for e in errors)
    bad = [e for e in errors if e["class"] != "tail" and not e["excused"]]
    counts = {"unclosed": unclosed, "tail": tail, "errors": errors}
    left = f"{unclosed} unclosed construct(s), {tail} tail error(s)"
    if bad:
        first = bad[0]
        reason = f"{first['class']} error at {first['line']}:{first['column']}: {first['message']}"
        if len(bad) > 1:
            reason += f" (+{len(bad) - 1} more)"
        return {"verdict": "dead", "reason": reason, **counts}
    if tail == 0:
        how = "cut at a stop token" if stopped else "end token" if eos else "clean parse"
        return {"verdict": "done", "reason": f"{how}, function closed", **counts}
    if stopped:
        return {"verdict": "dead", "reason": f"cut at a stop token with {left}", **counts}
    if eos:
        return {"verdict": "dead", "reason": f"end token with {left}", **counts}
    return {"verdict": "alive", "reason": left, **counts}


def select(alive: list[Candidate], keep: int, rule: str) -> tuple[list[Candidate], dict[str, str]]:
    """Up to `keep` alive candidates with distinct completions: by fewest unclosed constructs then the order given
    (`fewest-unclosed`), or in the order given (`random`: the caller shuffles). Also the decision on every one."""
    distinct, seen, decisions = [], {}, {}
    for candidate in alive:
        if candidate.completion in seen:
            decisions[candidate.id] = f"dropped: same completion as {seen[candidate.completion]}"
        else:
            seen[candidate.completion] = candidate.id
            distinct.append(candidate)
    if rule == "fewest-unclosed":
        distinct = sorted(distinct, key=lambda c: c.unclosed)  # stable: the order given among equals
    order = "fewest unclosed first" if rule == "fewest-unclosed" else "seeded shuffle"
    for rank, candidate in enumerate(distinct, 1):
        if rank <= keep:
            decisions[candidate.id] = f"kept: rank {rank} of {len(distinct)} distinct alive ({order})"
        else:
            decisions[candidate.id] = f"dropped: rank {rank} of {len(distinct)} distinct alive, keep {keep} ({order})"
    return distinct[:keep], decisions


def split_budget(total: int, parents: int) -> list[int]:
    """Windows per parent: `total` split evenly, the remainder to the first parents."""
    base, extra = divmod(total, parents)
    return [base + (i < extra) for i in range(parents)]


def fill(candidates: list[Candidate], samples: int) -> list[Candidate]:
    """Exactly `samples` candidates (see the module doc)."""
    order = {c.id: i for i, c in enumerate(candidates)}
    done = [c for c in candidates if c.verdict == "done"]
    alive = sorted(
        (c for c in candidates if c.verdict == "alive"),
        key=lambda c: (-len(c.path), c.unclosed, -len(c.completion), order[c.id]),
    )
    dead = sorted((c for c in candidates if c.verdict == "dead"), key=lambda c: (len(c.bad), -len(c.path), order[c.id]))
    ranked = done + alive + dead
    if not ranked:
        raise ValueError("no candidates to fill from")
    return [ranked[i % len(ranked)] for i in range(samples)]


def encode_prompt(model: Model, problem: Problem) -> tuple[list[int], str]:
    """The prompt's token ids without its trailing whitespace, and that whitespace (as `continue_jsonl`). An empty
    prompt, or one the export cannot pad, is a ValueError."""
    from ncm_train.continuation import split_trailing_whitespace

    text, suffix = split_trailing_whitespace(problem.prompt)
    ids = model.encode(text)
    if not ids:
        raise ValueError(f"prompt {problem.name!r} is empty")
    return ids, suffix


def search_problem(
    model: Model,
    problem: Problem,
    settings: Settings,
    parse: Callable[[list[str]], list[dict]],
    seed: int,
    encoded: tuple[list[int], str] | None = None,
) -> dict:
    """The search for one problem: {"record": the output line, "trace": every step's input and output}.
    `parse(texts)` gives Prism results (`syntax.PrismParser.parse`); `encoded`: `encode_prompt`'s result."""
    from ncm_train.continuation import heal_completion, prompt_seed, prompt_window

    prompt_ids, suffix = encoded or encode_prompt(model, problem)
    model.seed(prompt_seed(seed, problem.name))
    rng = random.Random(prompt_seed(seed, problem.name))
    (prompt_parsed,) = parse([problem.prompt])
    prompt_keys = prompt_classes(problem.prompt, prompt_parsed)
    prompt_errors = [error_record(e, problem.prompt, prompt_keys) for e in prompt_parsed["errors"]]
    every: list[Candidate] = []
    rounds: list[dict] = []
    parents: list[Candidate | None] = [None]
    windows = 0
    for number in range(1, settings.rounds + 1):
        shares = split_budget(settings.candidates, len(parents))
        prefixes, owners, inputs = [], [], []
        for parent, share in zip(parents, shares, strict=True):
            history = prompt_ids + (parent.generated if parent else [])
            real = min(len(history), model.window)
            pads = getattr(model, "pads_prompts", True)
            if pads:
                prefix = prompt_window(history, model.window, model.pad)[0]
            else:  # a model that reads prompts of any length up to `window` (ncm-repo): the last `window` tokens
                prefix = history[-model.window:]
            inputs.append(
                {
                    "parent": parent.id if parent else None,
                    "prompt_text": model.decode(prefix[:real]),
                    "prompt_tokens": real,
                    "padded": pads and real < model.window,
                    "windows": share,
                    "prefix_ids": list(prefix),
                }
            )
            prefixes += [prefix] * share
            owners += [parent] * share
        written = model.sample(prefixes)
        windows += len(written)
        batch = []
        for index, (parent, window) in enumerate(zip(owners, written, strict=True)):
            window = list(window)
            ended = model.eos in window
            if ended:
                window = window[: window.index(model.eos) + 1]
            generated = (parent.generated if parent else []) + window
            healed, aligned = heal_completion(model.decode(generated), suffix)
            cut, stop = cut_at_stop(healed, problem.stop_tokens)
            batch.append(
                Candidate(
                    f"{number}.{index}",
                    parent,
                    number,
                    window,
                    generated,
                    raw=model.decode(window),
                    raw_completion=healed,
                    completion=cut,
                    stop_token=stop,
                    aligned=aligned,
                    eos=ended,
                    checked=problem.prompt + cut,
                )
            )
        for candidate, parsed in zip(batch, parse([c.checked for c in batch]), strict=True):
            result = verdict(
                problem.prompt, candidate.completion, candidate.stopped, candidate.eos, parsed, prompt_keys
            )
            candidate.verdict, candidate.reason = result["verdict"], result["reason"]
            candidate.unclosed, candidate.tail, candidate.errors = result["unclosed"], result["tail"], result["errors"]
        every += batch
        alive = [c for c in batch if c.verdict == "alive"]
        done_so_far = sum(c.verdict == "done" for c in every)
        stopped, restart = None, False
        if number == settings.rounds:
            stopped = f"last round ({settings.rounds})"
        elif done_so_far >= settings.samples:
            stopped = f"{done_so_far} done candidates, S = {settings.samples}"
        elif not alive and settings.restart:
            restart = True
        elif not alive:
            stopped = "no alive candidate"
        if stopped is None and alive:
            if settings.keep_rule == "random":
                rng.shuffle(alive)
            kept, decisions = select(alive, settings.keep, settings.keep_rule)
        else:
            kept, decisions = [], {c.id: f"not continued: {stopped}" for c in alive}
        kept_ids = {c.id for c in kept}
        for candidate in batch:
            candidate.kept = candidate.id in kept_ids
            candidate.decision = decisions.get(candidate.id) or f"not continued: {candidate.verdict}"
        following = None
        if kept:
            following = f"continue {', '.join(c.id for c in kept)}"
        elif restart:
            following = "restart from the prompt: no alive candidate"
        rounds.append(
            {
                "round": number,
                "windows": len(written),
                "inputs": inputs,
                "candidates": [c.trace() for c in batch],
                "kept": [c.id for c in kept],
                "next": following,
                "stopped": stopped,
            }
        )
        if stopped is not None:
            break
        parents = kept if kept else [None]
    final = fill(every, settings.samples)
    sources = {"done": 0, "alive": 0, "dead": 0}
    for candidate in final:
        sources[candidate.verdict] += 1
    record = {
        "name": problem.name,
        "completions": [c.completion for c in final],
        "windows": windows,
        "budget": settings.budget,
        "rounds": len(rounds),
        "final_sources": sources,
        "done_found": sum(c.verdict == "done" for c in every),
        "prompt_tokens": len(prompt_ids),
        "padded": getattr(model, "pads_prompts", True) and len(prompt_ids) < model.window,
        "whitespace_mismatch": sum(not c.aligned for c in final),
    }
    trace = {
        "name": problem.name,
        "prompt": problem.prompt,
        "stop_tokens": list(problem.stop_tokens),
        "settings": {
            "candidates": settings.candidates,
            "keep": settings.keep,
            "rounds": settings.rounds,
            "samples": settings.samples,
            "keep_rule": settings.keep_rule,
            "restart": settings.restart,
            "seed": seed,
            "window_tokens": model.window,
        },
        "windows": windows,
        "budget": settings.budget,
        "prompt_errors": prompt_errors,
        "rounds": rounds,
        "final": [
            {
                "index": i,
                "id": c.id,
                "path": c.path,
                "verdict": c.verdict,
                "completion": c.completion,
                "sha256": digest(c.completion),
            }
            for i, c in enumerate(final)
        ],
    }
    return {"record": record, "trace": trace}


def digest(completion: str) -> str:
    return hashlib.sha256(completion.encode("utf-8", errors="surrogatepass")).hexdigest()


def search(
    model: Model, problems: list[Problem], settings: Settings, parse: Callable[[list[str]], list[dict]], seed: int
) -> Iterator[dict]:
    """`search_problem` for every problem, in order. Every prompt is encoded and checked here, before the first
    result is asked for, so an empty prompt fails before anything is generated or written."""
    encoded = [encode_prompt(model, problem) for problem in problems]

    def results() -> Iterator[dict]:
        for problem, given in zip(problems, encoded, strict=True):
            yield search_problem(model, problem, settings, parse, seed, given)

    return results()


# --- the real model -------------------------------------------------------------------------------------------------


class RuntimeModel:
    """Upstream's `Generator` (`continuation.load_runtime`) as a `Model`; `batch_size` windows per call (None: all)."""

    def __init__(self, runtime, batch_size: int | None = None) -> None:
        from ncm_train.continuation import prompt_capacity
        from ncm_train.repo_runtime import is_repo_runtime

        self.runtime = runtime
        # an ncm-repo export reads each prefix whole up to its context (`window`), never padded
        self.repo = is_repo_runtime(runtime)
        self.pads_prompts = not self.repo
        self.window = prompt_capacity(runtime)
        self.eos, self.pad = runtime.eos, runtime.pad
        self.batch_size = batch_size

    def encode(self, text: str) -> list[int]:
        from ncm_train.continuation import require_prompt_pad

        ids = self.runtime.tokenizer.pre_tokenizer.encode(text)
        if ids and self.repo:  # the prompt head (a leading EOS for a file start) before a prompt that has tokens
            return self.runtime.prompt_head() + list(ids)
        if ids:
            require_prompt_pad(self.runtime, ids, self.window)
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.runtime.decode(ids)

    def seed(self, value: int) -> None:
        import torch

        torch.manual_seed(value)

    def sample(self, prefixes: list[list[int]]) -> list[list[int]]:
        import torch

        if self.repo:
            return self.runtime.generate_rows([list(prefix) for prefix in prefixes], windows=1,
                                              batch_size=self.batch_size)
        step = len(prefixes) if self.batch_size is None else self.batch_size
        out: list[list[int]] = []
        with torch.no_grad():
            for start in range(0, len(prefixes), step):
                rows = torch.tensor(prefixes[start : start + step], dtype=torch.long, device=self.runtime.device)
                out += self.runtime.generate_tokens(rows, None).tolist()
        return out


def load_model(
    checkpoint_dir: str,
    device: str,
    precision: str,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    batch_size: int | None,
    file_start: str | None = None,
) -> tuple[RuntimeModel, dict]:
    """The export as a `Model`, and its provenance with the sampling settings in use. `file_start`: ncm-repo exports
    only (`continuation.set_file_start`; default file, MultiPL-E prompts are standalone files)."""
    from ncm_train.continuation import load_runtime, set_file_start, set_sampling

    runtime = load_runtime(checkpoint_dir, device, precision)
    set_file_start(runtime, file_start, default="file")
    sampling = set_sampling(runtime, temperature, top_k, top_p)
    return RuntimeModel(runtime, batch_size), {**runtime.provenance, "sampling": sampling}


# --- traces: test results, reading, showing -------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def read_trace(path: str | Path, name: str) -> dict:
    for row in read_jsonl(path):
        if row["name"] == name:
            return row
    raise ValueError(f"{path}: no problem named {name!r}")


def link_results(traces: list[dict], results: list[dict], completions: dict[str, list[str]]) -> int:
    """Add each final completion's test result (`passk --results` lines: name, index, status, passed, ...) to the
    traces, in place: `status`, `passed`, `exit_code`, `stderr` (tail). The results must be for exactly the traces'
    final completions (the same names and indices), and `completions` (the search's output, `passk.
    load_completions`) must hold the very texts the traces record (`sha256`): else a ValueError, and nothing is
    changed. Returns how many were linked."""
    finals = {(t["name"], item["index"]): item for t in traces for item in t["final"]}
    by_key = {}
    for result in results:
        key = (result["name"], result["index"])
        if key in by_key:
            raise ValueError(f"two results for {key[0]} #{key[1]}")
        by_key[key] = result
    missing, extra = sorted(set(finals) - set(by_key)), sorted(set(by_key) - set(finals))
    if missing or extra:
        raise ValueError(
            f"the results are not for the trace's final completions: {len(missing)} missing (e.g. "
            f"{missing[:3]}), {len(extra)} not in the trace (e.g. {extra[:3]})"
        )
    for (name, index), item in finals.items():
        texts = completions.get(name, [])
        if index >= len(texts):
            raise ValueError(f"the completions file has no completion {name} #{index}")
        if digest(texts[index]) != item.get("sha256"):
            raise ValueError(f"completion {name} #{index} in the completions file is not the one in the trace")
    for key, item in finals.items():
        result = by_key[key]
        item.update(
            status=result["status"],
            passed=result["passed"],
            exit_code=result.get("exit_code"),
            stderr=result.get("stderr", "")[-500:],
        )
    return len(finals)


def _block(text: str, indent: str, width: int | None) -> list[str]:
    """`text` as indented lines, each prefixed with "| "; ⏎ marks the end of a text without a final line break."""
    if text == "":
        return [f"{indent}| (empty)"]
    lines = text.split("\n")
    out = []
    for number, line in enumerate(lines):
        last = number == len(lines) - 1
        if last and line == "":
            break
        if width is not None and len(line) > width:
            line = line[: width - 1] + "…"
        out.append(f"{indent}| {line}" + ("⏎" if last else ""))
    return out


def _errors(errors: list[dict], indent: str) -> list[str]:
    return [
        f"{indent}- {e['class']:<5} {e['line']}:{e['column']} {e['type']}: {e['message']}"
        + (
            " (in the prompt alone too, not counted)"
            if e.get("excused")
            else " (in the prompt alone too)"
            if e["in_prompt"]
            else ""
        )
        for e in errors
    ]


def render_tree(trace: dict, width: int | None = None, full: bool = True) -> str:
    """One problem's search, every step's input and output, indented by round: the prompt and its own errors; per
    round the model's input per parent; every candidate with its verdict, reason, decision, raw window, the text
    after the stop-token cut, and its Prism errors; then the final completions (with test results after
    `search-link`). `full` False: one header line per candidate, no texts."""
    count = {"done": 0, "alive": 0, "dead": 0}
    for round_ in trace["rounds"]:
        for candidate in round_["candidates"]:
            count[candidate["verdict"]] += 1
    settings = trace.get("settings", {})
    lines = [
        f"== {trace['name']}",
        f"windows {trace['windows']} / {trace['budget']}, rounds {len(trace['rounds'])}; candidates: "
        f"{count['done']} done, {count['alive']} alive, {count['dead']} dead; "
        + ", ".join(f"{k} {v}" for k, v in settings.items()),
        f"stop tokens: {', '.join(json.dumps(t) for t in trace['stop_tokens'])}",
        "prompt:",
        *_block(trace["prompt"], "  ", width),
        "prompt errors, the prompt alone (head / other ones are not counted against candidates):"
        if trace["prompt_errors"]
        else "prompt errors: none",
        *_errors(trace["prompt_errors"], "  "),
    ]
    for round_ in trace["rounds"]:
        indent = "  " * round_["round"]
        lines.append("")
        after = f"stopped: {round_['stopped']}" if round_["stopped"] else f"next: {round_.get('next')}"
        lines.append(
            f"{indent}-- round {round_['round']}: {round_['windows']} windows; kept "
            f"{', '.join(round_['kept']) or 'none'}; {after}"
        )
        for given in round_["inputs"]:
            pad = ", padded" if given["padded"] else ""
            lines.append(
                f"{indent}input for {given['parent'] or 'the prompt'} ({given['windows']} windows, "
                f"{given['prompt_tokens']} tokens{pad}):"
            )
            if full:
                lines += _block(given["prompt_text"], indent + "  ", width)
        for c in round_["candidates"]:
            mark = "*" if c["kept"] else " "
            lines.append(
                f"{indent}{mark}{c['id']} (path {' > '.join(c['path'])}) {c['verdict'].upper()}: "
                f"{c['reason']} -- {c['decision']}"
            )
            if not full:
                continue
            sub = indent + "    "
            lines.append(f"{sub}raw window ({c['window_tokens']} tokens{', end token' if c['eos'] else ''}):")
            lines += _block(c["raw"], sub + "  ", width)
            if c["stop_token"] is not None:
                lines.append(f"{sub}cut at stop token {json.dumps(c['stop_token'])}; completion now:")
                lines += _block(c["completion"], sub + "  ", width)
            elif c["round"] > 1:
                lines.append(f"{sub}completion now (no stop token):")
                lines += _block(c["completion"], sub + "  ", width)
            if c["errors"]:
                lines.append(f"{sub}Prism errors:")
                lines += _errors(c["errors"], sub + "  ")
            else:
                lines.append(f"{sub}Prism: no errors")
    lines.append("")
    lines.append("final completions:")
    for item in trace["final"]:
        status = f" -> {item['status']}" if "status" in item else ""
        lines.append(
            f"  {item['index']:>3} {item['id']:<6} {item['verdict']:<5} path {' > '.join(item['path'])}{status}"
        )
        if full and item.get("stderr") and not item.get("passed"):
            tail = item["stderr"].strip().split("\n")[-1]
            lines.append(f"        {tail[:width] if width else tail}")
    return "\n".join(lines)
