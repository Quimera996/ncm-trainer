"""Kaggle T4 x2: one training session of a tokenizer or generator run on both GPUs, resumable across sessions.

Push:

    bash scripts/kaggle/pack_code.sh /tmp/ncm-trainer-code
    kaggle datasets version -p /tmp/ncm-trainer-code -m "..."   # wait until `kaggle datasets status` says ready
    kaggle kernels push -p scripts/kaggle/train

For the next session: add this kernel's output to its inputs (`kernel_sources` in kernel-metadata.json),
set REQUIRE_PREVIOUS = True and push again. Each session:

1. unpacks the code (dataset <your-kaggle-user>/ncm-trainer-code) into /tmp and links the TinyStories files
   (dataset <your-kaggle-user>/ncm-tinystories), as the benchmark kernel does;
2. looks in /kaggle/input for an earlier session's run directory `runs/<RUN_NAME>` (the output of an
   earlier version of this kernel, attached as input) and copies the one with the newest checkpoint to
   /kaggle/working/runs/<RUN_NAME>;
3. trains with `torchrun --standalone --nproc_per_node=<GPUs> -m ncm_train.cli <STAGE> --resume`, which
   continues from that checkpoint (or starts fresh when there is none), with `train.deadline_unix` at the
   session's start + SESSION_HOURS - MARGIN_MINUTES (wall clock, so the set-up counts): training stops
   after the update that passes it, with a checkpoint, and the evaluation due on that update still runs;
4. writes /kaggle/working/session.json (the command, its exit code, the steps before and after).

Everything under /kaggle/working is the kernel's output: the run directory with its checkpoints and
metrics. The next session continues from it once it is attached as input. The kernel exits normally
even when training fails, so the checkpoints written before the failure are kept as output; the exit
code is in session.json and in the log.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

STARTED_UNIX = time.time()

# --- settings ---------------------------------------------------------------------------------------------
STAGE = "tokenizer"                               # tokenizer | generator
CONFIG = "configs/tinystories/tokenizer.yaml"     # inside the code archive
RUN_NAME = "tinystories-tokenizer"                # runs/<RUN_NAME> in the output; the same name every session
MACHINE = "t4"                                    # --machine: batch per GPU and FP16
OVERRIDES = []                                    # extra config overrides, e.g. ["train.lean_quantizer=true"]
TOKENIZER = "official"                            # generator: "official", or the path of an exported tokenizer.pt
REQUIRE_PREVIOUS = False                          # True from the second session on: stop (rather than start
                                                  # fresh) when no earlier run is attached
SESSION_HOURS = 12.0                              # Kaggle's limit for a GPU session
MARGIN_MINUTES = 45                               # stop training this long before the limit (last update,
                                                  # checkpoint, evaluation, saving the output)
NCCL_P2P = False                                  # False sets NCCL_P2P_DISABLE=1

W = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO = Path("/tmp/ncm-trainer")                   # not under /kaggle/working: the code is no output
UP = REPO / "vendor" / "ncm"
OFFICIAL_TOKENIZER = "artifacts/official-tinystories/tokenizer.pt"
_STEP = re.compile(r"^step_(\d+)\.pt$")


def newest_step(run_dir: Path) -> int | None:
    """The update of the newest checkpoint in `run_dir`, None when it has none."""
    steps = [int(m.group(1)) for p in (Path(run_dir) / "checkpoints").glob("step_*.pt") if (m := _STEP.match(p.name))]
    return max(steps) if steps else None


def find_previous_run(input_root: Path, run_name: str) -> Path | None:
    """The run directory `.../runs/<run_name>` under `input_root` whose newest checkpoint is the newest of
    all (several earlier outputs may be attached); None when there is none."""
    found = []
    for path in glob.glob(f"{input_root}/**/runs/{run_name}", recursive=True):
        step = newest_step(Path(path))
        if step is not None:
            found.append((step, path))
    return Path(max(found)[1]) if found else None


def session_deadline(started_unix: float, session_hours: float, margin_minutes: float) -> float:
    """Seconds since 1970 after which training stops: the session's end less the margin."""
    return started_unix + session_hours * 3600.0 - margin_minutes * 60.0


def train_command(python: str, gpus: int, stage: str, config: str, machine: str, run_dir: Path,
                  overrides: list[str], deadline_unix: float) -> list[str]:
    """The torchrun command line of the session: one process per GPU, resuming from `run_dir`, stopping
    after the update that passes `deadline_unix` (seconds since 1970)."""
    return [python, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
            "-m", "ncm_train.cli", stage, "--config", config, "--machine", machine, "--resume",
            *overrides, f"run_dir={run_dir}", f"train.deadline_unix={deadline_unix:.0f}"]


def find(name):
    hits = glob.glob(f"{INPUT}/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"missing input file {name}")
    return hits[0]


def stamp(text):
    print(f"\n=== [{(time.time() - STARTED_UNIX) / 60:5.1f} min] {text}", flush=True)


def set_up():
    """Unpack the code and link the data, as the benchmark kernel does."""
    UP.mkdir(parents=True, exist_ok=True)
    tarfile.open(find("ncm-trainer.tgz")).extractall(REPO)
    tarfile.open(find("ncm-upstream.tgz")).extractall(UP)
    subprocess.run(f"{sys.executable} -m pip install -q omegaconf hydra-core regex", shell=True, check=True)
    subprocess.run(f"{sys.executable} -m pip install -q --no-deps -e {REPO}", shell=True, check=True)
    data = REPO / "data" / "tinystories"
    data.mkdir(parents=True, exist_ok=True)
    for name in ["train_bpe_8192.bin", "valid_bpe_8192.bin", "train_bpe_8192_offsets.npy", "bpe_vocab_8192.pickle",
                 "bpe_merges_8192.pickle"]:
        os.symlink(find(name), data / name)
    (REPO / OFFICIAL_TOKENIZER).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(find("official_tokenizer.pt"), REPO / OFFICIAL_TOKENIZER)
    os.environ["NCM_UPSTREAM"] = str(UP)
    os.environ["PYTHONUTF8"] = "1"
    if not NCCL_P2P:
        os.environ["NCCL_P2P_DISABLE"] = "1"


def main():
    set_up()
    gpus = int(subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                              capture_output=True, text=True, check=True).stdout.strip())
    if gpus < 1:
        sys.exit("no GPU in this session")
    stamp(f"set up: {gpus} GPU(s)")

    run_dir = W / "runs" / RUN_NAME
    previous = find_previous_run(INPUT, RUN_NAME)
    if previous is not None:
        shutil.copytree(previous, run_dir)
        stamp(f"continuing {previous} (newest checkpoint: update {newest_step(run_dir)})")
    elif REQUIRE_PREVIOUS:
        sys.exit(f"no earlier run {RUN_NAME} (runs/{RUN_NAME}/checkpoints/step_*.pt) under {INPUT}: attach the "
                 f"previous session's output, or set REQUIRE_PREVIOUS = False for a fresh start")
    else:
        stamp(f"no earlier run {RUN_NAME} attached: a fresh start")
    before = newest_step(run_dir)

    overrides = list(OVERRIDES)
    if STAGE == "generator":
        overrides.insert(0, f"tokenizer.path={OFFICIAL_TOKENIZER if TOKENIZER == 'official' else TOKENIZER}")
    deadline = session_deadline(STARTED_UNIX, SESSION_HOURS, MARGIN_MINUTES)
    if deadline - time.time() < 15 * 60:
        sys.exit("less than 15 minutes of the session left for training")
    command = train_command(sys.executable, gpus, STAGE, CONFIG, MACHINE, run_dir, overrides, deadline)
    stamp(f"training until {time.strftime('%H:%M UTC', time.gmtime(deadline))}: {' '.join(command)}")
    returncode = subprocess.run(command, cwd=REPO).returncode

    after = newest_step(run_dir)
    session = {"command": command, "returncode": returncode, "gpus": gpus, "previous_run": str(previous),
               "steps_before": before, "steps_after": after, "minutes": (time.time() - STARTED_UNIX) / 60}
    (W / "session.json").write_text(json.dumps(session, indent=2) + "\n")
    stamp(f"{'training finished or stopped at the deadline' if returncode == 0 else 'TRAINING FAILED'} "
          f"(exit code {returncode}); newest checkpoint: update {after}")


if __name__ == "__main__":
    main()
