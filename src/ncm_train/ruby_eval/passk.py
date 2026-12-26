"""pass@k on MultiPL-E Ruby (humaneval-rb, mbpp-rb), for completions of the problem prompts: needs a
prompted (continuation) model (`ncm-train continue --prompts-jsonl`); the unconditional generator has no prompt.

As MultiPL-E: a completion is cut at the first of the problem's stop tokens (MultiPL-E's generation step
does this; `truncate=False` keeps it whole), the program is `prompt + completion + "\\n" + tests` (the
programs recorded in nuprl/MultiPL-E-completions are built so), it is run with `ruby` and passes when it
exits 0 within the timeout: MultiPL-E's `evaluation/src/eval_ruby.py` (commit 982def0) runs
`subprocess.run(["ruby", path], timeout=5)`, so the default timeout is 5 s. pass@k is the unbiased estimator
of Chen et al. (2021), averaged over problems.

Each program runs in its own temporary directory (also its HOME and TMPDIR), in its own process group
(killed whole on a timeout), with output to files capped by `ulimit -f` and CPU time by `ulimit -t`.
A process that leaves the group (`setsid`, `Process.daemon`) survives. This is not a sandbox: run
untrusted completions in a container or VM."""

from __future__ import annotations

import errno
import json
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASETS = ("humaneval-rb", "mbpp-rb")
TIMEOUT = 5.0  # seconds per program, MultiPL-E's (eval_ruby.py)
KS = (1, 10, 100)
OUTPUT_LIMIT_BLOCKS = 32768  # `ulimit -f` (512-byte blocks in POSIX sh): 16 MB per output file
TAIL = 2000  # characters of stdout / stderr kept per result
# test-unit's summary line: "1 tests, 7 assertions, 0 failures, 0 errors, 0 pendings, ..."
_SUMMARY = re.compile(r"(\d+) tests, \d+ assertions, (\d+) failures, (\d+) errors")


@dataclass(frozen=True)
class Problem:
    name: str
    prompt: str
    tests: str
    stop_tokens: tuple[str, ...]


def load_problems(source: str | Path, data_dir: str | Path = "data/multipl-e") -> dict[str, Problem]:
    """A dataset name (`humaneval-rb`, `mbpp-rb`: the parquet under `data_dir`) or a parquet / JSONL path
    with MultiPL-E's columns (name, prompt, tests, stop_tokens)."""
    path = Path(data_dir) / str(source) if str(source) in DATASETS else Path(source)
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet file in {path}")
        rows = [row for f in files for row in _read_parquet(f)]
    elif path.suffix == ".parquet":
        rows = _read_parquet(path)
    else:
        rows = _read_jsonl(path)
    problems = {}
    for row in rows:
        name = row.get("name") or row["problem"]
        problems[name] = Problem(name, row["prompt"], row["tests"], tuple(row.get("stop_tokens") or ()))
    return problems


def _read_jsonl(path: Path) -> list[dict]:
    """One JSON value per line; lines end at "\\n" only. str.splitlines() would also break at U+2028, U+2029,
    U+0085, ..., which a JSON writer with ensure_ascii=False leaves raw inside strings."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ValueError(f"reading {path} needs pyarrow: uv run --with pyarrow ncm-train ruby-eval ...") from error
    return pq.read_table(path).to_pylist()


def write_prompts(problems: dict[str, Problem], out: str | Path) -> int:
    """The problems as JSONL for `ncm-train continue --prompts-jsonl`: one line per problem with name, prompt,
    tests and stop_tokens (continue reads name and prompt; the file is also a `passk --dataset`). ASCII-escaped,
    so no U+2028 or the like breaks a line. Refused if `out` exists."""
    with Path(out).open("x", encoding="utf-8") as stream:
        for problem in problems.values():
            row = {"name": problem.name, "prompt": problem.prompt, "tests": problem.tests,
                   "stop_tokens": list(problem.stop_tokens)}
            stream.write(json.dumps(row) + "\n")
    return len(problems)


def load_completions(path: str | Path) -> dict[str, list[str]]:
    """JSONL, one line per problem or per completion: {"name": ..., "completions": [...]} or
    {"name": ..., "completion": "..."} (`problem` is accepted for `name`), or a nuprl/MultiPL-E-completions
    parquet (columns problem, completions). Lines for the same problem are concatenated in order."""
    path = Path(path)
    if path.suffix == ".parquet":
        rows = _read_parquet(path)
    else:
        rows = _read_jsonl(path)
    out: dict[str, list[str]] = {}
    for row in rows:
        name = row.get("name") or row["problem"]
        items = row["completions"] if "completions" in row else [row["completion"]]
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError(f"{path}: completions of {name!r} must be a list of strings, got {type(items).__name__}")
        out.setdefault(name, []).extend(items)
    return out


def truncate(completion: str, stop_tokens: tuple[str, ...]) -> str:
    """Cut at the first stop token (MultiPL-E's `stop_at_stop_token`)."""
    cut = min((i for i in (completion.find(t) for t in stop_tokens) if i != -1), default=len(completion))
    return completion[:cut]


def build_program(problem: Problem, completion: str, cut: bool = True) -> str:
    if cut:
        completion = truncate(completion, problem.stop_tokens)
    return problem.prompt + completion + "\n" + problem.tests


def _tail(path: Path) -> str:
    size = path.stat().st_size
    with open(path, "rb") as fh:
        fh.seek(max(0, size - TAIL * 4))
        return fh.read().decode("utf-8", errors="replace")[-TAIL:]


def status_of(exit_code: int | None, timed_out: bool, stdout: str, stderr: str) -> str:
    """MultiPL-E counts exit 0 as a pass; the other statuses are for reading the failures."""
    if timed_out:
        return "Timeout"
    if exit_code == 0:
        return "OK"
    text = stdout + stderr
    if "(SyntaxError)" in text or "syntax error" in text:
        return "SyntaxError"
    summary = _SUMMARY.search(text)
    if summary and (int(summary.group(2)) or int(summary.group(3))):
        return "Failure" if int(summary.group(2)) else "Exception"
    return "Exception"


def wait_unreaped(pid: int, timeout: float) -> bool:
    """Wait until our child `pid` exits, at most `timeout` seconds, without reaping it: True when it exited.
    Until it is reaped its pid is not reused, so its process group (pgid = pid) can still be killed safely."""
    if hasattr(select, "kqueue"):  # macOS, BSD: no os.waitid
        queue = select.kqueue()
        try:
            change = select.kevent(pid, filter=select.KQ_FILTER_PROC, fflags=select.KQ_NOTE_EXIT,
                                   flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT)
            events = queue.control([change], 1, timeout)
        finally:
            queue.close()
        for event in events:
            if event.flags & select.KQ_EV_ERROR and event.data != errno.ESRCH:  # ESRCH: exited already
                raise OSError(event.data, os.strerror(event.data))
        return bool(events)
    deadline, delay = time.monotonic() + timeout, 0.001
    while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(delay, remaining))
        delay = min(2 * delay, 0.02)
    return True


def run_program(program: str, timeout: float = TIMEOUT, ruby: str = "ruby") -> dict:
    """Run one program; {status, passed, exit_code, ran_tests, seconds, stdout, stderr} (output tails)."""
    binary = shutil.which(ruby) or ruby
    with tempfile.TemporaryDirectory(prefix="ncm-rb-") as tmp:
        work = Path(tmp)
        source = work / "program.rb"
        source.write_text(program, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("RUBYOPT", "RUBYLIB")}
        env.update(HOME=tmp, TMPDIR=tmp)
        cpu = max(1, int(timeout) + 1)
        command = [
            "/bin/sh",
            "-c",
            f'ulimit -f {OUTPUT_LIMIT_BLOCKS}; ulimit -t {cpu}; exec "$0" "$1"',
            binary,
            "program.rb",
        ]
        started = time.monotonic()
        with open(work / "stdout", "wb") as out, open(work / "stderr", "wb") as err:
            process = subprocess.Popen(
                command, cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True
            )
            timed_out = True
            try:
                timed_out = not wait_unreaped(process.pid, timeout)
            finally:
                # The program and anything it started. Its pid is not reaped yet, so the group id cannot have been
                # reused by an unrelated process. macOS answers EPERM for a group left with only the zombie.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                returncode = process.wait()
            exit_code: int | None = None if timed_out else returncode
        seconds = time.monotonic() - started
        stdout, stderr = _tail(work / "stdout"), _tail(work / "stderr")
    summary = _SUMMARY.search(stdout + stderr)
    status = status_of(exit_code, timed_out, stdout, stderr)
    return {
        "status": status,
        "passed": status == "OK",
        "exit_code": exit_code,
        "ran_tests": bool(summary and int(summary.group(1)) > 0),
        "seconds": round(seconds, 3),
        "stdout": stdout,
        "stderr": stderr,
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem with n samples, c correct: 1 - C(n-c, k) / C(n, k)."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def evaluate(
    problems: dict[str, Problem],
    completions: dict[str, list[str]],
    workers: int | None = None,
    timeout: float = TIMEOUT,
    ruby: str = "ruby",
    cut: bool = True,
    skip_unknown: bool = False,
    allow_partial: bool = False,
    on_result=None,
    log=None,
) -> list[dict]:
    """Run every completion; one result per (problem, completion index), in input order. Completions for
    names the dataset does not have are an error, or left out with `skip_unknown`; completions for only
    some of the problems are an error unless `allow_partial`. `on_result(result)` is called as each
    program finishes (in finishing order). A job that fails in the harness itself is a "HarnessError"
    result (counted as a fail), not an abort."""
    unknown = sorted(set(completions) - set(problems))
    if unknown and not skip_unknown:
        raise ValueError(f"{len(unknown)} completion names are not problems of the dataset, e.g. {unknown[:3]}")
    if unknown and log:
        log(f"passk: left out {len(unknown)} completion names the dataset does not have, e.g. {unknown[:3]}")
    completions = {name: texts for name, texts in completions.items() if name in problems and texts}
    if len(completions) < len(problems) and not allow_partial:
        raise ValueError(
            f"completions cover {len(completions)} of {len(problems)} problems (allow_partial / --allow-partial "
            f"to score the subset)"
        )
    jobs = [(name, index, text) for name, texts in completions.items() for index, text in enumerate(texts)]
    workers = workers or min(8, os.cpu_count() or 1)

    def run(job):
        name, index, text = job
        try:
            result = run_program(build_program(problems[name], text, cut), timeout, ruby)
        except Exception as error:  # noqa: BLE001 - one broken job must not end the run
            result = {
                "status": "HarnessError",
                "passed": False,
                "exit_code": None,
                "ran_tests": False,
                "seconds": 0.0,
                "stdout": "",
                "stderr": f"{type(error).__name__}: {error}"[-TAIL:],
            }
        return {"name": name, "index": index, **result}

    results: list[dict | None] = [None] * len(jobs)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(run, job): position for position, job in enumerate(jobs)}
        for number, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results[futures[future]] = result
            if on_result:
                on_result(result)
            if log and (number % 500 == 0 or number == len(jobs)):
                log(f"passk: {number:,} / {len(jobs):,} programs")
    except BaseException:  # Ctrl-C, or on_result failing: drop the queued jobs, let running ones end
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown()
    return results  # type: ignore[return-value]


def summarize(results: list[dict], problems: dict[str, Problem], ks=KS) -> dict:
    """`pass_at_k`: MultiPL-E's convention, the mean over the problems with completions;
    `pass_at_k_missing_as_0`: the mean over all problems of the dataset, a problem without completions
    counting 0. The two agree when every problem has completions (`subset` false)."""
    per_problem: dict[str, list[bool]] = {}
    for result in results:
        per_problem.setdefault(result["name"], []).append(result["passed"])
    n_min = min((len(v) for v in per_problem.values()), default=0)
    out: dict = {
        "problems": len(problems),
        "problems_with_completions": len(per_problem),
        "subset": len(per_problem) < len(problems),
        "programs": len(results),
        "samples_per_problem_min": n_min,
        "problems_with_a_pass": sum(any(v) for v in per_problem.values()),
        "statuses": dict(Counter(r["status"] for r in results).most_common()),
        "passes_without_test_summary": sum(1 for r in results if r["passed"] and not r["ran_tests"]),
        "pass_at_k": {},
        "pass_at_k_missing_as_0": {},
    }
    for k in ks:
        if 0 < k <= n_min:
            values = [pass_at_k(len(v), sum(v), k) for v in per_problem.values()]
            out["pass_at_k"][f"pass@{k}"] = float(np.mean(values))
            out["pass_at_k_missing_as_0"][f"pass@{k}"] = float(np.sum(values) / len(problems))
    return out
