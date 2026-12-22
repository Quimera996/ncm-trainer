"""Training on Modal (modal.com): jobs on a deployed app, started with .spawn(), independent of this machine.

Run from the repo root, through the project's environment (the commands read the config locally):

    uv run --group cloud python cloud/modal_app.py deploy        # optional: every job command deploys first
    uv run --group cloud python cloud/modal_app.py fetch_data
    uv run --group cloud python cloud/modal_app.py train --stage generator \\
        --config configs/tinystories/generator_ablation.yaml --gpu H100 --max-hours 7.5 [--yes]
    uv run --group cloud python cloud/modal_app.py status --run-dir runs/tinystories/generator_ablation
    uv run --group cloud python cloud/modal_app.py logs --call-id fc-... [--follow]
    uv run --group cloud python cloud/modal_app.py cancel --call-id fc-...
    uv run --group cloud python cloud/modal_app.py evaluate --config ... --gpu H100 --max-hours 0.25 [--yes]
    uv run --group cloud python cloud/modal_app.py export --out artifacts/x --generator-run runs/x \\
        [--weights raw|ema]
    uv run --group cloud python cloud/modal_app.py check --checkpoint-dir artifacts/x \\
        --config configs/tinystories/generator.yaml --gpu T4 --max-hours 0.5 [--yes]
    uv run --group cloud python cloud/modal_app.py download --run runs/x --export artifacts/x

The app is deployed as `ncm-jobs` (modal_plan.APP_NAME) with the code of this checkout; a job command
deploys again only when that code changed (the deployment's tag is a fingerprint of it). Deployed
functions keep no warm containers and have no schedule: an idle deployment costs nothing. Remove it with
`modal app stop ncm-jobs`.

Volumes: `ncm-tinystories` holds the data (training jobs mount it read-only at data/), `ncm-runs` holds
`runs/` and `artifacts/` (run directories, checkpoints, metrics, logs, call records, exports). A GPU job
starts only with `--max-hours` and `--yes`, after the cost estimate is printed. The pure parts (prices,
speeds, guard, time limit, commands, call states, the order of the launch) are in modal_plan.py.

Launch from one checkout at a time: another machine that deploys different code between this machine's
check and its spawn is not detected. A pending launch without a call id (its process died during the
spawn) blocks the run until its deadline; if a job did start, find it with `modal app list` or the
dashboard and stop it there.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modal_plan as plan  # noqa: E402  (beside this file, here and in the container)

LOCAL_REPO = Path(__file__).resolve().parents[1]  # only meaningful on this machine
REPO = plan.REPO_IN_CONTAINER
RUNS_MOUNT = "/vol/ncm-runs"

# The image: Python 3.12, the exact dependency versions of uv.lock (torch 2.15.0 among them), upstream
# cloned at the pinned commit by scripts/setup.sh (so the checkout has its .git and every checkpoint
# records the commit), then our source. The source and configs are added at container start, so
# editing them does not rebuild the image.
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(str(LOCAL_REPO), extra_options="--no-dev")
    .add_local_file(LOCAL_REPO / "scripts" / "setup.sh", f"{REPO}/scripts/setup.sh", copy=True)
    .run_commands(f"bash {REPO}/scripts/setup.sh")
    .env({"PYTHONPATH": f"{REPO}/src", "NCM_UPSTREAM": f"{REPO}/vendor/ncm", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(LOCAL_REPO / "src", f"{REPO}/src", ignore=["**/__pycache__/**"])
    .add_local_dir(LOCAL_REPO / "configs", f"{REPO}/configs")
    .add_local_file(LOCAL_REPO / "cloud" / "modal_plan.py", "/root/modal_plan.py")
)
fetch_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub").add_local_file(
    LOCAL_REPO / "cloud" / "modal_plan.py", "/root/modal_plan.py")

data_volume = modal.Volume.from_name("ncm-tinystories", create_if_missing=True)
runs_volume = modal.Volume.from_name("ncm-runs", create_if_missing=True)
VOLUMES = {f"{REPO}/data": data_volume.read_only(), RUNS_MOUNT: runs_volume}
# Every job: no retries (a retry would repeat a failure at full GPU price; a stopped run is continued by
# hand, from its newest checkpoint), no warm containers (min_containers stays 0, no buffer containers), idle
# containers go after 2 s, no schedules: the deployed app costs nothing while no job runs.
JOB = {"retries": 0, "scaledown_window": 2, "cpu": plan.JOB_CPU_CORES, "memory": plan.JOB_MEMORY_GIB * 1024}

app = modal.App(plan.APP_NAME, image=train_image)


# --- in the container ----------------------------------------------------------------------------------


def _prepare() -> None:
    """Repo layout in the container: data/ is the data volume; runs/ and artifacts/ point into ncm-runs."""
    for name in ("runs", "artifacts"):
        os.makedirs(f"{RUNS_MOUNT}/{name}", exist_ok=True)
        if not os.path.lexists(f"{REPO}/{name}"):
            os.symlink(f"{RUNS_MOUNT}/{name}", f"{REPO}/{name}")
    os.chdir(REPO)


def _commit(reason: str) -> None:
    try:
        runs_volume.commit()
        print(f"[modal] ncm-runs committed ({reason})", flush=True)
    except Exception as error:  # a failed commit must not end the training; the next one retries
        print(f"[modal] warning: committing ncm-runs failed ({reason}): {error}", flush=True)


def _run(command: list[str], log_path: str | None = None, commit_on: str | None = None) -> tuple[int, list[str]]:
    """Run `command`, echo and keep its output (also into `log_path`), commit the volume after every
    line that starts with `commit_on`."""
    import subprocess

    print("[modal] " + " ".join(command), flush=True)
    lines: list[str] = []
    log = None
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log = open(log_path, "a", encoding="utf-8")
        log.write("$ " + " ".join(command) + "\n")
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip("\n"))
            if log:
                log.write(line)
                log.flush()
            if commit_on and line.startswith(commit_on):
                _commit("checkpoint")
        return process.wait(), lines
    finally:
        if log:
            log.close()


@app.function(image=fetch_image, volumes={"/data": data_volume}, timeout=1800, cpu=2, memory=4096, retries=0,
              scaledown_window=2)
def fetch_data_job() -> str:
    import shutil

    from huggingface_hub import hf_hub_download

    folder = "/data/tinystories"
    os.makedirs(folder, exist_ok=True)
    present = {name: os.path.getsize(f"{folder}/{name}") for name in os.listdir(folder)}
    missing = plan.files_to_fetch(present)
    for name in missing:
        repo, repo_type, file, _ = plan.TINYSTORIES_FILES[name]
        print(f"[fetch] {repo}/{file} -> tinystories/{name}", flush=True)
        path = hf_hub_download(repo, file, repo_type=repo_type, local_dir="/tmp/hf")
        shutil.copyfile(path, f"{folder}/{name}.part")
        os.replace(f"{folder}/{name}.part", f"{folder}/{name}")
    if missing:
        data_volume.commit()
    present = {name: os.path.getsize(f"{folder}/{name}") for name in os.listdir(folder)}
    wrong = plan.files_to_fetch(present)
    report = [f"{name}: {present.get(name, 'missing')} bytes (expected {size})"
              for name, (*_, size) in plan.TINYSTORIES_FILES.items()]
    status = f"sizes WRONG for {', '.join(wrong)}" if wrong else "all sizes as expected"
    return f"fetched: {', '.join(missing) or 'nothing (all present)'}; {status}\n" + "\n".join(report)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(path + ".part", path)


@app.function(gpu="T4", timeout=600, volumes=VOLUMES, **JOB)
def train_job(stage: str, config: str, overrides: list[str], machine: str | None, gpu: str, timeout_s: int,
              continue_command: str = "") -> dict:
    """One training job: resume when the run directory holds a checkpoint, save every
    CHECKPOINT_EVERY_MINUTES, stop on time, commit after every save and at the end, and leave the result
    next to the call's record."""
    job_start = time.time()  # Modal's timeout runs from about here: the trainer's deadline is set from it
    _prepare()
    from ncm_train.checkpoint import latest_checkpoint
    from ncm_train.config import load_config

    call_id = modal.current_function_call_id()
    loaded = load_config(config, overrides, machine=machine)
    run_dir = plan.volume_path(loaded.run_dir, "runs", "run_dir")
    _mark_started(run_dir, call_id, job_start)
    max_steps, global_batch = int(loaded.train.max_steps), int(loaded.train.global_batch_size)
    latest = latest_checkpoint(Path(run_dir) / "checkpoints")
    start_step = plan.latest_step([latest.name]) if latest else 0
    result = {"run_dir": run_dir, "start_step": start_step, "step": start_step, "max_steps": max_steps,
              "call_id": call_id}
    try:
        if start_step >= max_steps:
            result.update(outcome="already finished", exit_code=0)
        else:
            result.update(_train(stage, config, overrides, machine, gpu, timeout_s, job_start, loaded, run_dir,
                                 latest, start_step, global_batch, call_id))
        _finish_job(result, run_dir, call_id, continue_command)
    finally:
        _commit("end of job")
    return result


def _finish_job(result: dict, run_dir: str, call_id: str | None, continue_command: str) -> dict:
    """The end of a training job, before its last commit: the continue command (stopped on time) goes to
    the console and the end of the job's log; the result goes to <call id>.result.json. A failure to write
    either is a warning: the training is done and the call returns its result all the same."""
    result["ended_unix"] = time.time()
    if result.get("outcome") == "stopped on time" and continue_command:
        line = f"[modal] stopped on time with a checkpoint; continue the run with:\n  {continue_command}\n"
        print(line, end="", flush=True)
        if result.get("log"):
            try:
                with open(result["log"], "a", encoding="utf-8") as log:
                    log.write(line)
            except OSError as error:
                print(f"[modal] warning: the continue command was not added to {result['log']}: {error}", flush=True)
    _write_result(run_dir, call_id, result)
    return result


def _mark_started(run_dir: str, call_id: str | None, job_start: float) -> None:
    """<call id>.started.json with the container's start, committed at once: from it on, the launch's
    deadline is that start + its timeout (modal_plan, THE RULE). A failure is a warning only."""
    if not (call_id and run_dir):
        return
    try:
        _write_text(plan.started_path(run_dir, call_id), json.dumps({"call_id": call_id, "started_unix": job_start}))
    except OSError as error:
        print(f"[modal] warning: {plan.started_path(run_dir, call_id)} was not written ({error})", flush=True)
        return
    _commit("job started")


def _write_result(run_dir: str, call_id: str | None, result: dict) -> None:
    """<call id>.result.json next to the call's record, before the job's last commit: with it the call has
    positively ended for `status` and the busy check. A failure to write it is a warning only."""
    if not (call_id and run_dir):
        return
    try:
        _write_text(plan.result_path(run_dir, call_id), plan.result_text(result))
    except OSError as error:
        print(f"[modal] warning: {plan.result_path(run_dir, call_id)} was not written ({error}); the call's "
              f"result still says how it ended", flush=True)


def _train(stage, config, overrides, machine, gpu, timeout_s, job_start, loaded, run_dir, latest, start_step,
           global_batch, call_id) -> dict:
    update_s = global_batch / plan.SPEEDS[(gpu, stage)].windows_per_s
    # a deadline the user gave is read from the loaded config (every spelling of null works) and checked
    # again here, against this job's real start
    deadline = plan.deadline_unix(job_start, timeout_s, update_s, time.time(), loaded.train.deadline_unix)
    command = plan.train_command(sys.executable, stage, config, overrides, machine, latest is not None, deadline)
    log_path = plan.train_log_path(run_dir, time.time(), call_id)
    print(f"[modal] call {call_id}: {'resuming from ' + latest.name if latest else 'fresh start'}; "
          f"train.deadline_unix={deadline:.0f}, {(deadline - time.time()) / 60:.1f} minutes from now (job timeout "
          f"{timeout_s / 60:g} min, margin {plan.margin_minutes(timeout_s, update_s):.1f} min); checkpoint every "
          f"{plan.CHECKPOINT_EVERY_MINUTES} min; log {log_path}", flush=True)
    exit_code, lines = _run(command, log_path, commit_on=f"[{stage}] checkpoint ")
    summary = plan.last_summary(lines)
    return {"step": (summary or {}).get("step", start_step), "exit_code": exit_code,
            "outcome": plan.outcome(start_step, summary, exit_code), "log": log_path, "deadline_unix": deadline}


@app.function(timeout=900, volumes=VOLUMES, **JOB)
def export_job(out: str, tokenizer_run: str, generator_run: str, overwrite_tokenizer: bool,
               weights: str = "") -> int:
    """`ncm-train export` on ncm-runs. `weights` (`raw` | `ema`; empty: ncm-train's default, the EMA when the
    checkpoint holds one) is passed on as `--weights`."""
    _prepare()
    command = plan.export_command(sys.executable, out, tokenizer_run, generator_run, overwrite_tokenizer, weights)
    try:
        exit_code, _ = _run(command)
    finally:
        _commit("export")
    return exit_code


@app.function(gpu="T4", timeout=600, volumes=VOLUMES, **JOB)
def evaluate_job(config: str, overrides: list[str], machine: str | None, step: int, run_dir: str = "") -> dict:
    """`ncm-train evaluate` on one checkpoint of a run on ncm-runs; its eval record goes into the run's
    evals.jsonl (plan.EVAL_LOG: a training job may be writing metrics.jsonl meanwhile; refused when either
    file already has that step), its result next to the call's record."""
    job_start = time.time()
    _prepare()
    _mark_started(run_dir, modal.current_function_call_id(), job_start)
    command = plan.evaluate_command(sys.executable, config, overrides, machine, step)
    answer = None
    try:
        exit_code, lines = _run(command)
        result = next((record for record in map(_json_or_none, reversed(lines))
                       if record and record.get("event") == "evaluated"), None)
        answer = {"exit_code": exit_code, "result": result, "ended_unix": time.time()}
        _write_result(run_dir, modal.current_function_call_id(), answer)
    finally:
        _commit("evaluate")
    return answer


def _json_or_none(line: str) -> dict | None:
    import json

    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


@app.function(gpu="T4", timeout=600, volumes=VOLUMES, **JOB)
def check_job(arguments: list[str], checkpoint_dir: str) -> int:
    _prepare()
    command = [sys.executable, "-m", "ncm_train.cli", "check", "--checkpoint-dir", checkpoint_dir, *arguments,
               "--out", f"{checkpoint_dir}/check.json"]
    try:
        exit_code, _ = _run(command, f"{checkpoint_dir}/check.log")
    finally:
        _commit("check")
    return exit_code


# --- on this machine -------------------------------------------------------------------------------------


def _refuse(error: Exception) -> None:
    raise SystemExit(f"\n{error}")


def _load_locally(config: str, overrides: list[str], machine: str | None):
    try:
        from ncm_train.config import load_config
    except ImportError as error:
        raise SystemExit(f"ncm_train is not importable here ({error}). Run through the project environment: "
                         f"{plan.CLI} ...") from error
    try:
        if machine and "/" in machine:  # a file under configs/machines/: relative to the repo, like the config
            machine = str(LOCAL_REPO / machine)
        return load_config(LOCAL_REPO / config, overrides, machine=machine)
    except ValueError as error:
        raise SystemExit(f"Config {config}: {error}") from error


def _volume_files(path: str, volume=None) -> list:
    from modal.exception import NotFoundError

    try:
        return (volume or runs_volume).listdir(path, recursive=True)
    except NotFoundError:
        return []
    except Exception as error:  # older volumes raise a generic error for a missing path
        if "not found" in str(error).lower() or "no such" in str(error).lower():
            return []
        raise


def _volume_text(path: str, volume=None) -> str:
    """A text file of ncm-runs, or "" when it does not exist."""
    from modal.exception import NotFoundError

    try:
        return b"".join((volume or runs_volume).read_file(path)).decode("utf-8", errors="replace")
    except NotFoundError:
        return ""
    except Exception as error:  # older volumes raise a generic error for a missing path
        if "not found" in str(error).lower() or "no such" in str(error).lower():
            return ""
        raise


def _put_text(path: str, text: str, volume=None) -> None:
    """Write a small text file to ncm-runs from this machine (replacing it)."""
    with (volume or runs_volume).batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(text.encode("utf-8")), "/" + path.lstrip("/"))


def _paths(entries) -> list[str]:
    return [entry.path.lstrip("/") for entry in entries]


# --- the deployment -------------------------------------------------------------------------------------

_DEPLOYED_FILES = ("cloud/modal_app.py", "cloud/modal_plan.py", "scripts/setup.sh", "uv.lock", "pyproject.toml")
_DEPLOYED_DIRS = ("src", "configs")


def _code_files(root: Path = LOCAL_REPO) -> dict[str, bytes]:
    """Every file of this checkout that goes into the deployed image or its mounts."""
    files = {name: (root / name).read_bytes() for name in _DEPLOYED_FILES if (root / name).is_file()}
    for top in _DEPLOYED_DIRS:
        for path in sorted((root / top).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def _deployed_tag() -> str | None:
    """The tag of the deployed app (the fingerprint of its code), "" when it has none, None when the app is
    not deployed (never, or stopped)."""
    from modal.exception import NotFoundError

    try:
        modal.Function.from_name(plan.APP_NAME, "train_job").hydrate()
    except NotFoundError:
        return None
    found = subprocess.run([sys.executable, "-m", "modal", "app", "history", plan.APP_NAME, "--json"],
                           capture_output=True, text=True)
    if found.returncode != 0:
        return ""
    try:
        return plan.newest_tag(json.loads(found.stdout)) or ""
    except ValueError:
        return ""


def _ensure_deployed(force: bool = False) -> None:
    """Deploy the app when it is not deployed or its code is not this checkout's; say which."""
    tag = plan.code_tag(_code_files())
    deployed = _deployed_tag()
    if deployed == tag and not force:
        print(f"Deployed app {plan.APP_NAME} is current (code {tag}): not deployed again.")
        return
    reason = ("not deployed yet" if deployed is None else "forced" if deployed == tag else
              f"the code changed (deployed {deployed or 'untagged'}, here {tag})")
    print(f"Deploying {plan.APP_NAME}: {reason}. Calls already running keep the version they started with "
          f"(rolling deployment); idle, the app costs nothing.")
    with modal.enable_output():
        app.deploy(name=plan.APP_NAME, tag=tag, strategy="rolling")
    print(f"Deployed {plan.APP_NAME} (code {tag}). Remove it when no longer needed: modal app stop {plan.APP_NAME}")


# --- calls -----------------------------------------------------------------------------------------------


def _graph_status(call) -> str | None:
    try:
        for info in call.get_call_graph():
            if info.function_call_id == call.object_id:
                return info.status.name
    except Exception:  # best effort: Modal fills the call graph with a delay
        return None
    return None


def _poll_kind(error: BaseException) -> str:
    """What an exception from FunctionCall.get(timeout=0) says about the call (client 1.7.0). Only what is
    known to come from the call's stored result says that it ended; anything else is no answer.

    - Not ready yet: `_Invocation.poll_function` (modal/_functions.py) raises the builtin TimeoutError with
      no arguments when Modal has no output and the input is unfinished. A job's own TimeoutError comes back
      rebuilt from its pickle with the remote traceback's `__line_cache__` (modal/_traceback.py,
      append_modal_tb) or wrapped in RemoteError / FunctionCallError, so it never is a bare builtin
      TimeoutError without arguments and without `__line_cache__`.
    - Ended: FunctionTimeoutError (Modal's timeout), OutputExpiredError (no output and no unfinished input),
      RemoteError and FunctionCallError, InternalFailure, ExecutionError (a remote exception that cannot be
      rebuilt here), InputCancellation, and any exception carrying `__line_cache__` (the job's own, rebuilt).
    - Everything else (gRPC errors of the request, grpclib's StreamTerminatedError and closed-connection
      AttributeError, RetryTimeoutError, connection and OS errors, ...): no answer."""
    from modal import exception as errors

    if type(error) is TimeoutError and not error.args and not hasattr(error, "__line_cache__"):
        return plan.POLL_PENDING
    if isinstance(error, errors.FunctionTimeoutError):
        return plan.POLL_TIMEOUT
    if isinstance(error, errors.OutputExpiredError):
        return plan.POLL_EXPIRED
    if hasattr(error, "__line_cache__") or isinstance(
            error, (errors.RemoteError, errors.InternalFailure, errors.ExecutionError, errors.InputCancellation)):
        return plan.POLL_ERROR
    return plan.POLL_NO_ANSWER


def _poll(call_id: str, cancel_requested: bool = False) -> plan.CallState:
    """The state of a call, from its result (FunctionCall.get with no wait)."""
    call = modal.FunctionCall.from_id(call_id)
    try:
        value = call.get(timeout=0)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # InputCancellation is a BaseException
        kind = _poll_kind(error)
        return plan.classify_call(kind, message=f"{type(error).__name__}: {error}",
                                  graph_status=_graph_status(call) if kind == plan.POLL_ERROR else None,
                                  cancel_requested=cancel_requested)
    return plan.classify_call(plan.POLL_RETURNED, value)


def _json_record(path: str) -> dict | None:
    """A JSON object file of ncm-runs, or None when it is missing or not a JSON object."""
    try:
        value = json.loads(_volume_text(path) or "null")
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _launch_records(target: str) -> tuple[dict[str, dict], list[dict], list[str]]:
    """A run's call records (call id -> record; a pending record holding a call id stands in for a missing
    call record, and a cancel noted in either counts), its pending launches without a call id, and the file
    names of its modal-calls/."""
    names = _paths(_volume_files(f"{target}/{plan.CALLS_DIR}"))
    records = {}
    for call_id in plan.record_call_ids(names):
        records[call_id] = {**(_json_record(plan.record_path(target, call_id)) or {}), "call_id": call_id}
    pending = []
    for name in plan.pending_ids(names):
        record = {"pending_id": name, **(_json_record(plan.pending_path(target, name)) or {})}
        call_id = record.get("call_id")
        if call_id and plan.check_call_id_quietly(call_id):
            known = records.setdefault(call_id, record)
            if "cancelled_unix" in record:
                known.setdefault("cancelled_unix", record["cancelled_unix"])
        else:
            pending.append(record)
    return records, pending, names


def _calls(target: str, now: float | None = None) -> list[tuple[dict, str, plan.CallState]]:
    """The launches of a run (newest first) with their states (modal_plan.state_of_launch: result file,
    deadline, pending, else Modal)."""
    now = time.time() if now is None else now
    records, pending, names = _launch_records(target)
    found = []
    for call_id, record in records.items():
        result = _json_record(plan.result_path(target, call_id)) if plan.result_path(target, call_id) in names \
            else None
        started = _json_record(plan.started_path(target, call_id)) if plan.started_path(target, call_id) in names \
            else None
        if started and isinstance(started.get("started_unix"), (int, float)):
            record["job_started_unix"] = float(started["started_unix"])
        found.append((record, call_id, plan.state_of_launch(record, now, result, _poll)))
    for record in pending:
        found.append((record, record["pending_id"], plan.state_of_launch(record, now)))
    return sorted(found, key=lambda item: float(item[0].get("started_unix", 0)), reverse=True)


def _newest_step(run_dir: str) -> int | None:
    return plan.latest_step(_paths(_volume_files(f"{run_dir}/checkpoints")))


class ModalOps:
    """What modal_plan.start_training and modal_plan.launch need, on Modal and this machine."""

    def load(self, config, overrides, machine):
        return _load_locally(config, overrides, machine)

    def checkpoint_files(self, run_dir):
        return _paths(_volume_files(f"{run_dir}/checkpoints"))

    def calls(self, target):
        return [(record, state) for record, _, state in _calls(target)]

    def ensure_deployed(self):
        _ensure_deployed()

    def app_url(self):
        try:
            return modal.App.lookup(plan.APP_NAME).get_dashboard_url()
        except Exception as error:  # only a link: the job is started already
            return f"(not found: {error}); modal app list shows it as {plan.APP_NAME}"

    def spawn(self, function, args, gpu, timeout_s):
        deployed = modal.Function.from_name(plan.APP_NAME, function)
        options = {key: value for key, value in (("gpu", gpu), ("timeout", timeout_s)) if value}
        if options:
            deployed = deployed.with_options(**options)
        return deployed.spawn(*args).object_id

    def write_record(self, path, record):
        _put_text(path, json.dumps(record, indent=1, sort_keys=True))

    def remove_record(self, path):
        runs_volume.remove_file(path)


# --- commands on this machine ------------------------------------------------------------------------------


def deploy(force: bool = False):
    """Deploy the app (only when its code changed, unless --force)."""
    _ensure_deployed(force)


def fetch_data():
    """Fill ncm-tinystories from Hugging Face where files are missing; verify all sizes (CPU job)."""
    print("CPU job (2 cores), at most 30 minutes: a few cents at most.")
    plan.launch(ModalOps(), print, "fetch_data_job", [], gpu=None, timeout_s=None, max_hours=None, target=None,
                details={})


def train(stage: str, config: str, gpu: str = "", max_hours: float = 0.0, yes: bool = False,
          overrides: str = "", machine: str = ""):
    """Train one stage on one GPU; resumes when the run directory holds a checkpoint. Spawns the job and
    returns: follow it with status / logs, stop it with cancel. Refused while a training launch of the run
    may still be running (before its deadline and not seen to end)."""
    try:
        plan.start_training(ModalOps(), print, stage=stage, config=config, gpu=gpu, max_hours=max_hours, yes=yes,
                            overrides=overrides, machine=machine)
    except plan.GuardError as error:
        _refuse(error)


def evaluate(config: str, gpu: str = "T4", max_hours: float = 0.0, yes: bool = False, step: int = -1,
             overrides: str = "", machine: str = ""):
    """Score one saved checkpoint of a run on ncm-runs (the newest unless --step) with the config's eval
    settings; the eval record is appended to the run's evals.jsonl (a training job of the run may be
    running and writing metrics.jsonl). A step that already has an eval record in either file is refused
    (one per step), and so is a second evaluation while one of the run may be running."""
    ops = ModalOps()
    try:
        if gpu not in plan.GPU_USD_PER_HOUR:
            raise plan.GuardError(f"--gpu must be one of {', '.join(plan.GPU_USD_PER_HOUR)}")
        config = plan.config_path(config)
        items = plan.parse_overrides(overrides)
        chosen = plan.machine_arg(machine)
        machine_name = plan.GPU_MACHINE[gpu] if chosen == "" else chosen
        loaded = _load_locally(config, items, machine_name)
        run_dir = plan.volume_path(loaded.run_dir, "runs", "run_dir")
        steps = plan.checkpoint_steps(ops.checkpoint_files(run_dir))
        calls, now = ops.calls(run_dir), time.time()
        plan.refuse_if_running(run_dir, calls, now, functions=("evaluate_job",))
        training = any(record.get("function") == "train_job" and plan.is_busy(record, state, now)
                       for record, state in calls)
        evaluated = plan.evaluated_files({name: _volume_text(f"{run_dir}/{name}")
                                          for name in ("metrics.jsonl", plan.EVAL_LOG)})
        chosen_step = plan.pick_evaluation_step(steps, None if step < 0 else step, evaluated,
                                                int(loaded.checkpoint.every_steps) if training else 0)
        if training:
            print(f"A training job of the run is running: scoring the milestone checkpoint of update {chosen_step}.")
        est = plan.estimate_evaluation(gpu, loaded.stage, chosen_step, int(loaded.eval.max_windows),
                                       max_hours if max_hours > 0 else plan.MAX_JOB_HOURS,
                                       weight_ema=plan.weight_ema_enabled(loaded))
        print("\n" + plan.format_evaluation_estimate(est, max_hours_given=max_hours > 0) + "\n")
        hours = plan.check_go(max_hours, yes)
    except plan.GuardError as error:
        _refuse(error)
    timeout_s = plan.timeout_seconds(hours)
    try:
        plan.launch(ops, print, "evaluate_job", [config, items, machine_name, chosen_step, run_dir], gpu=gpu,
                    timeout_s=timeout_s, max_hours=hours, target=run_dir,
                    details={"config": config, "overrides": items, "step": chosen_step})
    except plan.GuardError as error:
        _refuse(error)
    print(f"When it has finished, the eval record is in ncm-runs:{run_dir}/{plan.EVAL_LOG}")


def export(out: str, tokenizer_run: str = "", generator_run: str = "", overwrite_tokenizer: bool = False,
           weights: str = ""):
    """`ncm-train export` on the volume: runs/... -> artifacts/... (CPU job). `--weights raw|ema` chooses the
    weights of a generator run trained with train.ema.enabled (default: the EMA when the checkpoint holds
    one); export twice, into two directories, to have both."""
    try:
        out = plan.volume_path(out, "artifacts", "--out")
        tokenizer_run = plan.volume_path(tokenizer_run, "runs", "--tokenizer-run") if tokenizer_run else ""
        generator_run = plan.volume_path(generator_run, "runs", "--generator-run") if generator_run else ""
        if not (tokenizer_run or generator_run):
            raise plan.GuardError("Give --tokenizer-run, --generator-run or both")
        # the command the job will run: a wrong --weights is refused here, before anything is deployed or spawned
        plan.export_command("python", out, tokenizer_run, generator_run, overwrite_tokenizer, weights)
    except plan.GuardError as error:
        _refuse(error)
    cpu_rate = plan.JOB_CPU_CORES * plan.CPU_USD_PER_CORE_HOUR + plan.JOB_MEMORY_GIB * plan.MEMORY_USD_PER_GIB_HOUR
    print(f"CPU job ({plan.JOB_CPU_CORES} cores, {plan.JOB_MEMORY_GIB} GiB), at most 15 minutes: "
          f"at most ${cpu_rate / 4:.2f}.")
    plan.launch(ModalOps(), print, "export_job", [out, tokenizer_run, generator_run, overwrite_tokenizer, weights],
                gpu=None, timeout_s=None, max_hours=None, target=None, details={})
    print(f"When it has finished (status shows exit code 0), the export is in ncm-runs:{out}")


def check(checkpoint_dir: str, config: str, gpu: str = "T4", max_hours: float = 0.0, yes: bool = False,
          max_windows: int = 0, generator_windows: int = 2048, batch_size: int = 16, precision: str = "fp32"):
    """`ncm-train check` on an export in ncm-runs; the numbers go to <checkpoint-dir>/check.json."""
    try:
        checkpoint_dir = plan.volume_path(checkpoint_dir, "artifacts", "--checkpoint-dir")
        config = plan.config_path(config)
        rate = plan.hourly_rate(gpu)
        print(f"\nGPU: {gpu}; rate assumed ${rate:.2f}/h (estimate, check modal.com/pricing); "
              f"maximum {max_hours:g} h = ${max_hours * rate:.2f}\n")
        hours = plan.check_go(max_hours, yes)
    except plan.GuardError as error:
        _refuse(error)
    arguments = ["--config", config, "--max-windows", str(max_windows), "--generator-windows", str(generator_windows),
                 "--batch-size", str(batch_size), "--precision", precision]
    plan.launch(ModalOps(), print, "check_job", [arguments, checkpoint_dir], gpu=gpu,
                timeout_s=plan.timeout_seconds(hours), max_hours=hours, target=None, details={})
    print(f"When it has finished, the numbers are in ncm-runs:{checkpoint_dir}/check.json")


def _record_of(call_id: str, run_dir: str) -> tuple[str, dict] | None:
    """Where a call's record is and what it holds: its own record, else the pending record that holds its
    call id (read tolerantly: a broken file counts as missing)."""
    if not run_dir:
        return None
    record = _json_record(plan.record_path(run_dir, call_id))
    if record is not None:
        return plan.record_path(run_dir, call_id), record
    names = _paths(_volume_files(f"{run_dir}/{plan.CALLS_DIR}"))
    for name in plan.pending_ids(names):
        record = _json_record(plan.pending_path(run_dir, name))
        if record is not None and record.get("call_id") == call_id:
            return plan.pending_path(run_dir, name), record
    return None


def status(run_dir: str = "", call_id: str = ""):
    """The state of a run's recorded calls (newest first) and its newest checkpoint, or of one call."""
    try:
        run_dir = plan.volume_path(run_dir, "runs", "--run-dir") if run_dir else ""
        call_id = plan.check_call_id(call_id) if call_id else ""
        if not (run_dir or call_id):
            raise plan.GuardError("Give --run-dir, --call-id or both")
    except plan.GuardError as error:
        _refuse(error)
    if run_dir:
        calls = _calls(run_dir)
        if call_id:
            calls = [item for item in calls if item[1] == call_id] or [(None, call_id, _poll(call_id))]
        print(plan.status_report(run_dir, calls, _newest_step(run_dir), time.time()))
    else:
        print(plan.status_report(None, [(None, call_id, _poll(call_id))], None, time.time()))


def _newest_call_id(run_dir: str, function: str | None = None) -> str | None:
    """The newest recorded call of a run (pending launches left out): of `function` when given and the run
    has one, else of any function. None if none."""
    calls = [item for item in _calls(run_dir) if plan.check_call_id_quietly(item[1])]
    if function:
        calls = [item for item in calls if item[0].get("function") == function] or calls
    return calls[0][1] if calls else None


def logs(call_id: str = "", run_dir: str = "", follow: bool = False, lines: int = 40, from_volume: bool = False):
    """The last --lines lines of a job's output from Modal (--follow: all of it, followed until the job
    ends), or with --from-volume the training log on ncm-runs (committed with every checkpoint: up to 5
    minutes behind). With --run-dir and no --call-id: the run's newest training call."""
    try:
        if lines < 1:
            raise plan.GuardError(f"--lines must be 1 or more, got {lines}")
        run_dir = plan.volume_path(run_dir, "runs", "--run-dir") if run_dir else ""
        if call_id:
            call_id = plan.check_call_id(call_id)
        elif run_dir:
            call_id = _newest_call_id(run_dir, function="train_job") or ""
        if not call_id and not (run_dir and from_volume):
            raise plan.GuardError(f"No recorded call for ncm-runs:{run_dir}" if run_dir else
                                  "Give --call-id or --run-dir")
        if from_volume and not run_dir:
            raise plan.GuardError("--from-volume needs --run-dir (the log lies in the run directory)")
    except plan.GuardError as error:
        _refuse(error)
    if not from_volume:
        call = modal.FunctionCall.from_id(call_id)
        try:
            if follow:  # Modal's stream starts at the beginning of the call's output
                print(f"--- {call_id} from its start, followed until it ends (Ctrl-C stops following; the job "
                      f"keeps running) ---", flush=True)
                for entry in call.logs.stream():
                    sys.stdout.write(entry.message)  # output chunks, written as they are
                    sys.stdout.flush()
                print(f"\n--- {call_id} has ended ---")
                return
            text = plan.last_lines([entry.message for entry in call.logs.tail(entries=plan.tail_entries(lines))],
                                   lines)
            if text:
                sys.stdout.write(text)
                return
            print(f"Modal has no output of {call_id}{' yet' if not run_dir else ''}.")
        except KeyboardInterrupt:
            print("\nStopped following; the job keeps running.")
            return
        except Exception as error:  # Modal's log is kept for a limited time: fall back to the run's log file
            print(f"Modal's log of {call_id} is not available ({type(error).__name__}: {error}).")
        if not run_dir:
            return
    names = _paths(_volume_files(f"{run_dir}/logs"))
    path = (plan.log_of_call(names, call_id) if call_id else None) or plan.newest_train_log(names)
    if path is None:
        print(f"No training log in ncm-runs:{run_dir}/logs (a job writes it when it commits).")
        return
    text = plan.last_lines([_volume_text(path)], lines)
    print(f"ncm-runs:{path} (as committed with the last checkpoint), last {text.count(chr(10))} lines:")
    sys.stdout.write(text)


def cancel(call_id: str = "", run_dir: str = ""):
    """Cancel a call (the running call of --run-dir when no --call-id): its container is stopped at once,
    and the run's newest committed checkpoint is what remains. With --run-dir the call's record notes the
    cancel, so status reports it as cancelled."""
    try:
        run_dir = plan.volume_path(run_dir, "runs", "--run-dir") if run_dir else ""
        if call_id:
            call_id = plan.check_call_id(call_id)
        elif run_dir:
            call_id = plan.pick_call_to_cancel(run_dir, _calls(run_dir), time.time())
        else:
            raise plan.GuardError("Give --call-id or --run-dir")
    except plan.GuardError as error:
        _refuse(error)
    found = _record_of(call_id, run_dir)
    path, record = found if found else (None, None)
    state = _poll(call_id, record is not None and "cancelled_unix" in record)
    if state.ended:
        print(f"{call_id} is not running ({state.state}: {state.detail}); nothing to cancel.")
        return
    if state.state == plan.UNKNOWN:
        print(f"{call_id}: {state.detail}. Sending the cancel anyway.")
    modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    print(f"Cancelled {call_id}; its container is being stopped.")
    if record is not None:
        record["cancelled_unix"] = round(time.time(), 3)
        _put_text(path, json.dumps(record, indent=1, sort_keys=True))
    elif run_dir:
        print(f"WARNING: no record of {call_id} in ncm-runs:{run_dir}/{plan.CALLS_DIR}; the cancel is not noted.")
    if run_dir:
        step = _newest_step(run_dir)
        print(f"Newest checkpoint on ncm-runs:{run_dir}: "
              f"{'update ' + str(step) if step is not None else 'none'} (each save is committed at once).")
        if record and record.get("continue_command"):
            print("Continue the run from it later with:\n  " + record["continue_command"])
    print("Check that nothing is running: modal app list")


def _download_files(volume, jobs: list[tuple[str, str, bool]], local_root: Path, overwrite: bool) -> int:
    """Copy files from `volume` for each (source, local target, skip checkpoints) job. Nothing is copied
    when a local file would be replaced and `overwrite` is not set. Returns the number of files."""
    from modal.volume import FileEntryType

    pairs, sizes = [], {}
    for source, target, skip_checkpoints in jobs:
        entries = [e for e in _volume_files(source, volume) if e.type == FileEntryType.FILE]
        sizes.update({e.path: e.size for e in entries})
        found = plan.download_plan([e.path for e in entries], source, target, skip_checkpoints)
        if not found:
            print(f"ncm-runs:{source} holds no files")
        pairs += found
    plan.refuse_existing([local for _, local in pairs if (local_root / local).exists()], overwrite)
    for remote, local in pairs:
        path = local_root / local
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with open(partial, "wb") as stream:
            for chunk in volume.read_file(remote):
                stream.write(chunk)
        os.replace(partial, path)
        print(f"{remote} -> {local} ({sizes[remote]:,} bytes)")
    return len(pairs)


def download(run: str = "", export: str = "", dest: str = "", overwrite: bool = False):
    """Copy a run's metrics and logs (not its checkpoints) and/or an export from ncm-runs to this machine,
    under runs/modal/ and artifacts/modal/ (both git-ignored) unless --dest says otherwise. Local files
    are not replaced unless --overwrite is given."""
    jobs = []
    try:
        if run:
            run = plan.volume_path(run, "runs", "--run")
            jobs.append((run, dest or f"runs/modal/{run.removeprefix('runs/')}", True))
        if export:
            export = plan.volume_path(export, "artifacts", "--export")
            jobs.append((export, dest or f"artifacts/modal/{export.removeprefix('artifacts/')}", False))
        if not jobs:
            raise plan.GuardError("Give --run, --export or both")
        if dest and len(jobs) > 1:
            raise plan.GuardError("--dest works with one of --run / --export at a time")
        for _, target, _ in jobs:
            plan.volume_path(target, ("runs", "artifacts"), "--dest")
        _download_files(runs_volume, jobs, LOCAL_REPO, overwrite)
    except plan.GuardError as error:
        _refuse(error)
    print("Done. Check that nothing is running: modal app list")


# --- the command line ----------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=plan.CLI, description=(
        "Jobs on Modal: deployed once, started with spawn, followed with status / logs, stopped with cancel."))
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name, function, **arguments):
        sub = commands.add_parser(name, help=(function.__doc__ or "").strip().splitlines()[0],
                                  description=function.__doc__)
        for flag, options in arguments.items():
            sub.add_argument("--" + flag.replace("_", "-"), dest=flag, **options)
        sub.set_defaults(function=function)

    text, yes, number = {"default": ""}, {"action": "store_true"}, {"type": float, "default": 0.0}
    command("deploy", deploy, force=yes)
    command("fetch_data", fetch_data)
    command("train", train, stage={"required": True}, config={"required": True}, gpu=text, max_hours=number,
            yes=yes, overrides=text, machine=text)
    command("status", status, run_dir=text, call_id=text)
    command("logs", logs, call_id=text, run_dir=text, follow=yes, lines={"type": int, "default": 40},
            from_volume=yes)
    command("cancel", cancel, call_id=text, run_dir=text)
    command("evaluate", evaluate, config={"required": True}, gpu={"default": "T4"}, max_hours=number, yes=yes,
            step={"type": int, "default": -1}, overrides=text, machine=text)
    command("export", export, out={"required": True}, tokenizer_run=text, generator_run=text,
            overwrite_tokenizer=yes, weights={"default": "", "choices": ["raw", "ema"]})
    command("check", check, checkpoint_dir={"required": True}, config={"required": True}, gpu={"default": "T4"},
            max_hours=number, yes=yes, max_windows={"type": int, "default": 0},
            generator_windows={"type": int, "default": 2048}, batch_size={"type": int, "default": 16},
            precision={"default": "fp32"})
    command("download", download, run=text, export=text, dest=text, overwrite=yes)
    return parser


COMMANDS = ("deploy", "fetch_data", "train", "status", "logs", "cancel", "evaluate", "export", "check", "download")


def main(argv: list[str] | None = None) -> None:
    arguments = vars(_parser().parse_args(argv))
    function = arguments.pop("function")
    arguments.pop("command")
    function(**arguments)


if __name__ == "__main__":
    main()
