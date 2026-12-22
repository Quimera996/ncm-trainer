"""cloud/modal_plan.py: the cost guard, estimates, time limits and commands of the Modal jobs (no Modal needed)."""

import importlib.util
import json
import math
import shlex
import types

import pytest
from omegaconf import OmegaConf

import modal_plan as plan
from ncm_train.upstream import REPO_ROOT


def test_rates_add_the_reserved_cpu_and_memory_to_the_gpu():
    extra = plan.JOB_CPU_CORES * plan.CPU_USD_PER_CORE_HOUR + plan.JOB_MEMORY_GIB * plan.MEMORY_USD_PER_GIB_HOUR
    for gpu, price in plan.GPU_USD_PER_HOUR.items():
        assert plan.hourly_rate(gpu) == pytest.approx(price + extra)
    assert plan.hourly_rate("H100") == pytest.approx(4.29 + 0.1888 + 0.128)
    with pytest.raises(plan.GuardError, match="Unknown GPU 'V100'"):
        plan.hourly_rate("V100")


def test_estimate_of_the_full_tokenizer_recipe_on_h100():
    est = plan.estimate("H100", "tokenizer", 0, 30000, 4096, max_hours=10.5, eval_every=1000, eval_windows=2048)
    train_s = 30000 * 4096 / 3677
    eval_s = 30 * 2048 / (3 * 3677)
    assert est.total_hours == pytest.approx((train_s + eval_s) / 3600 + 5 / 60)
    assert 9.3 < est.total_hours < 9.5 and est.jobs == 1
    assert est.job_hours == est.total_hours
    assert est.expected_cost == pytest.approx(est.total_hours * plan.hourly_rate("H100"))
    assert est.max_cost == pytest.approx(10.5 * plan.hourly_rate("H100"))
    assert est.remaining == 30000


def test_estimate_counts_only_the_remaining_updates_and_their_evaluations():
    fresh = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=8, eval_every=1000, eval_windows=2048)
    resumed = plan.estimate("H100", "generator", 6000, 10000, 1024, max_hours=8, eval_every=1000, eval_windows=2048)
    assert resumed.remaining == 4000
    assert resumed.total_hours - 5 / 60 == pytest.approx((fresh.total_hours - 5 / 60) * 0.4)
    # an end that is no multiple of eval_every still evaluates at its last update
    odd = plan.estimate("T4", "generator", 0, 20, 32, max_hours=0.25, eval_every=1000, eval_windows=256)
    assert odd.total_hours == pytest.approx((20 * 32 / 19 + 256 / (3 * 19)) / 3600 + 5 / 60)
    none = plan.estimate("T4", "generator", 20, 20, 32, max_hours=0.25)
    assert none.remaining == 0 and none.total_hours == pytest.approx(5 / 60)
    assert odd.jobs == 1 and none.jobs == 1  # a 15-minute job holds 20 small updates


def test_every_job_of_a_long_run_pays_its_own_start_up():
    est = plan.estimate("H100", "generator", 0, 50000, 2048, max_hours=24, eval_every=1000, eval_windows=2048)
    work = (50000 * 2048 / 433 + 50 * 2048 / (3 * 433)) / 3600
    usable = (24 * 60 - plan.margin_minutes(86400, 2048 / 433) - 5) / 60
    assert est.jobs == math.ceil(work / usable) == 3
    assert est.total_hours == pytest.approx(work + 3 * 5 / 60)
    assert est.job_hours == 24


def test_a_run_longer_than_one_job_is_split_and_the_job_costs_at_most_max_hours():
    est = plan.estimate("T4", "tokenizer", 0, 30000, 4096, max_hours=24)
    assert est.total_hours > 140 and est.jobs == 6
    assert est.job_hours == 24 and est.expected_cost == pytest.approx(est.max_cost)
    text = plan.format_estimate(est, 64, False)
    assert "about 6 jobs of 24 h" in text and "prints the command that continues it" in text


def test_the_printed_estimate_names_gpu_rate_duration_and_both_costs():
    est = plan.estimate("A100-80GB", "generator", 0, 10000, 1024, max_hours=20)
    text = plan.format_estimate(est, 64, True)
    assert "GPU:               A100-80GB" in text
    assert "GUESS, not measured" in text and "check modal.com/pricing" in text
    assert f"${est.expected_cost:.2f}" in text and f"${est.max_cost:.2f}" in text
    assert "note: this run uses batch 64 with compile" in text  # the guess is for batch 32 without
    unset = plan.format_estimate(plan.estimate("H100", "generator", 0, 10, 64, max_hours=24), max_hours_given=False)
    assert "not set: --max-hours is missing" in unset
    measured = plan.format_estimate(plan.estimate("H100", "generator", 0, 10, 64, max_hours=1), 64, True)
    assert "measured: Modal H100, 2026-12-13" in measured and "note:" not in measured
    only_compile = plan.format_estimate(plan.estimate("H100", "generator", 0, 10, 64, max_hours=1), 64, False)
    assert "note: this run uses batch 64 without compile; the speed may differ" in only_compile


@pytest.mark.parametrize("max_hours, yes, message", [
    (None, True, "pass --max-hours"),
    (0, True, "pass --max-hours"),
    (-1, True, "pass --max-hours"),
    (24.5, True, "above Modal's per-job maximum of 24 h"),
    (1, False, "run the same command with --yes"),
    (None, False, "pass --max-hours"),
])
def test_the_guard_refuses_without_max_hours_and_yes(max_hours, yes, message):
    with pytest.raises(plan.GuardError, match=message):
        plan.check_go(max_hours, yes)


def test_the_guard_lets_a_job_go_with_both():
    assert plan.check_go(0.25, True) == 0.25
    assert plan.timeout_seconds(0.25) == 900 and plan.timeout_seconds(24) == 86400
    assert plan.timeout_seconds(30) == 86400


def test_the_margin_covers_the_last_update_the_save_and_the_commit():
    assert plan.margin_minutes(3600, 0) == 10                    # short job: 10 minutes
    assert plan.margin_minutes(8 * 3600, 0) == pytest.approx(24)  # 5 %
    assert plan.margin_minutes(86400, 0) == 30                   # at most 30 minutes ...
    assert plan.margin_minutes(86400, 120) == 32                 # ... plus one update


def test_the_deadline_is_the_job_start_plus_the_timeout_less_the_margin():
    start = 1_800_000_000.0
    # the deadline is absolute: start-up time spent before training (now > start) does not move it
    assert plan.deadline_unix(start, 3600, 0, now_unix=start) == start + 3600 - 600
    assert plan.deadline_unix(start, 3600, 0, now_unix=start + 900) == start + 3000
    assert plan.deadline_unix(start, 86400, 120, now_unix=start) == start + 86400 - 32 * 60
    # an earlier deadline the user set is kept, a later one is not
    assert plan.deadline_unix(start, 3600, 0, start, user_deadline=start + 60 * 20) == start + 1200
    assert plan.deadline_unix(start, 3600, 0, start, user_deadline=start + 9999) == start + 3000


def test_a_job_must_have_room_for_start_up_and_one_update_before_its_deadline():
    start = 1_800_000_000.0
    # 0.26 h = 936 s; less the 10-minute margin and a 2-second update: 334 s >= 300 s start-up + 2 s
    assert plan.deadline_unix(start, 936, 2, start) == math.floor(start + 936 - 602)
    with pytest.raises(plan.GuardError, match=r"start-up and one update need 5.0\. Use --max-hours 0.26 or more"):
        plan.deadline_unix(start, 900, 2, start)                 # 0.25 h: 298 s left
    with pytest.raises(plan.GuardError, match="Too little time"):
        plan.deadline_unix(start, 3600, 0, start + 2750)         # start-up already ate the job
    assert plan.minimum_max_hours(2) == 0.26
    assert plan.minimum_max_hours(108) == pytest.approx(0.31)    # a T4 update at the paper's batch of 2048
    for update_s in (0, 2, 108, 600):
        hours = plan.minimum_max_hours(update_s)
        plan.deadline_unix(0, plan.timeout_seconds(hours), update_s, 0)
        with pytest.raises(plan.GuardError):
            plan.deadline_unix(0, plan.timeout_seconds(round(hours - 0.01, 2)), update_s, 0)


def test_the_job_checks_a_user_deadline_against_its_own_start():
    start = 1_800_000_000.0
    user = start + 500
    plan.check_user_deadline(user, start - 200, 3600, 0)  # 11.7 minutes ahead when the command was given
    with pytest.raises(plan.GuardError, match="only 8.3 minutes ahead"):
        plan.deadline_unix(start, 3600, 0, start, user_deadline=user)  # inside the job: 8.3 < the 10 min margin
    with pytest.raises(plan.GuardError, match="in the past"):
        plan.deadline_unix(start, 3600, 0, start, user_deadline=start - 60)


def test_null_spellings_of_the_time_limits_load_as_none(tmp_path):
    """The job reads the user's deadline from the loaded config, never from the raw override text."""
    from ncm_train.config import load_config

    config = REPO_ROOT / "configs/tinystories/generator.yaml"
    for spelling in ("~", "null", "Null", "NULL"):
        loaded = load_config(config, [f"train.deadline_unix={spelling}", f"train.time_limit_minutes={spelling}"])
        assert loaded.train.deadline_unix is None and loaded.train.time_limit_minutes is None
        assert plan.deadline_unix(0, 3600, 0, 0, loaded.train.deadline_unix) == 3000
    # what is not null in YAML is refused while loading, i.e. on this machine before any job starts
    with pytest.raises(ValueError, match="train.time_limit_minutes must be a number, got 'None'"):
        load_config(config, ["train.time_limit_minutes=None"])
    assert load_config(config, ["train.deadline_unix=1800000000"]).train.deadline_unix == 1800000000


def test_the_training_command_resumes_when_there_is_a_checkpoint():
    overrides = ["train.max_steps=20", "train.deadline_unix=~", "train.time_limit_minutes=5", "eval.max_windows=256"]
    fresh = plan.train_command("py", "generator", "configs/g.yaml", overrides, "t4", False, 1800000000.4)
    assert fresh == ["py", "-m", "ncm_train.cli", "generator", "--config", "configs/g.yaml", "--machine", "t4",
                     "train.max_steps=20", "train.time_limit_minutes=5", "eval.max_windows=256",
                     "eval.every_steps=0", "checkpoint.every_minutes=5", "checkpoint.keep_milestones=true",
                     "train.deadline_unix=1800000000"]
    resumed = plan.train_command("py", "generator", "configs/g.yaml", overrides, None, True, 1800000000)
    assert resumed[:7] == ["py", "-m", "ncm_train.cli", "generator", "--config", "configs/g.yaml", "--resume"]
    assert resumed[-1] == "train.deadline_unix=1800000000" and "--machine" not in resumed


@pytest.mark.parametrize("overrides", [
    [],
    ["train.max_steps=20", "run_dir=runs/x"],
    ["tokenizer.path=data/a b.pt", "run_dir=runs/it's"],
    ['note=say "hi"', "a=$HOME", "b=`x`", "c=;d"],
])
def test_the_continue_command_gives_back_the_same_arguments(overrides):
    text, dropped = plan.continue_command(plan.CLI, "generator",
                                          "configs/tinystories/generator.yaml", "T4", 0.25, "t4", overrides)
    assert not dropped
    parts = shlex.split(text)
    # the new launch path: the local command that spawns on the deployed app, never `modal run --detach`
    assert parts[:7] == ["uv", "run", "--group", "cloud", "python", "cloud/modal_app.py", "train"]
    assert "--detach" not in parts and "modal" not in parts and parts[-1] == "--yes"
    assert parts[parts.index("--max-hours") + 1] == "0.25" and parts[parts.index("--machine") + 1] == "t4"
    if overrides:  # what `train` parses from the printed --overrides is what this job had
        assert plan.parse_overrides(parts[parts.index("--overrides") + 1]) == overrides
    else:
        assert "--overrides" not in parts


def test_the_continue_command_leaves_a_deadline_out():
    text, dropped = plan.continue_command(plan.CLI, "tokenizer", "configs/t.yaml", "H100", 10, "",
                                          ["train.deadline_unix=1800000000", "train.max_steps=9"])
    assert dropped and "deadline" not in text
    parts = shlex.split(text)
    assert plan.parse_overrides(parts[parts.index("--overrides") + 1]) == ["train.max_steps=9"]
    assert "--machine" not in parts


def test_a_user_deadline_in_the_past_or_inside_the_margin_is_refused():
    now = 1_800_000_000.0
    plan.check_user_deadline(None, now, 3600, 0)
    plan.check_user_deadline(now + 601, now, 3600, 0)              # more than the 10-minute margin ahead
    with pytest.raises(plan.GuardError, match="5 minutes in the past"):
        plan.check_user_deadline(now - 300, now, 3600, 0)
    with pytest.raises(plan.GuardError, match="only 9.0 minutes ahead; it must be at least the margin of 10.0"):
        plan.check_user_deadline(now + 540, now, 3600, 0)


def test_override_items_that_look_like_options_are_refused():
    for text in ("--config=configs/other.yaml", "train.max_steps=5 --resume", "-x=1"):
        with pytest.raises(plan.GuardError, match="not options"):
            plan.parse_overrides(text)


def test_overrides_with_backslashes_are_refused():
    with pytest.raises(plan.GuardError, match="must not contain backslashes; write paths with forward slashes"):
        plan.parse_overrides("tokenizer.path=data\\tinystories\\x.pt")


@pytest.mark.parametrize("given, expected", [
    ("", ""), ("none", None), ("h100", "h100"), ("rtx4070-12gb", "rtx4070-12gb"), ("h100.yaml", "h100"),
    ("configs/machines/box.yaml", "configs/machines/box.yaml"),
])
def test_machine_arguments_that_exist_in_the_container(given, expected):
    assert plan.machine_arg(given) == expected


@pytest.mark.parametrize("given", ["/Users/me/box.yaml", "./box.yaml", "configs/tinystories/generator.yaml",
                                   "../configs/machines/box.yaml", "configs/machines/sub/box.yaml", "h100 --yes"])
def test_machine_arguments_outside_configs_machines_are_refused(given):
    with pytest.raises(plan.GuardError, match="machine name or a YAML file under configs/machines/"):
        plan.machine_arg(given)


def test_the_download_plan_maps_files_and_leaves_checkpoints_out():
    files = ["runs/x/metrics.jsonl", "runs/x/logs/train-1.log", "runs/x/checkpoints/step_00000020.pt",
             "/runs/x/metrics.jsonl.1"]
    assert plan.download_plan(files, "runs/x", "runs/modal/x", True) == [
        ("runs/x/metrics.jsonl", "runs/modal/x/metrics.jsonl"),
        ("runs/x/logs/train-1.log", "runs/modal/x/logs/train-1.log"),
        ("/runs/x/metrics.jsonl.1", "runs/modal/x/metrics.jsonl.1"),
    ]
    assert len(plan.download_plan(files, "runs/x", "runs/modal/x", False)) == 4


def test_a_download_does_not_replace_local_files_unless_asked():
    plan.refuse_existing([], overwrite=False)
    plan.refuse_existing(["runs/a/metrics.jsonl"], overwrite=True)
    with pytest.raises(plan.GuardError, match=r"Refusing to overwrite 5 local file\(s\): a, b, c and 2 more"):
        plan.refuse_existing(["a", "b", "c", "d", "e"], overwrite=False)


def test_the_newest_checkpoint_step_is_read_from_file_names():
    names = ["runs/x/checkpoints/step_00000020.pt", "runs/x/checkpoints/step_00000100.pt",
             "runs/x/checkpoints/step_00000200.pt.tmp", "runs/x/metrics.jsonl"]
    assert plan.latest_step(names) == 100
    assert plan.latest_step([]) is None and plan.latest_step(["notes.txt"]) is None


@pytest.mark.parametrize("start, summary, code, word", [
    (0, {"step": 20, "finished": True, "stopped_by_time_limit": False}, 0, "finished"),
    (20, {"step": 20, "finished": True, "stopped_by_time_limit": False}, 0, "already finished"),
    (0, {"step": 7, "finished": False, "stopped_by_time_limit": True}, 0, "stopped on time"),
    (0, None, 0, "failed"),
    (0, {"step": 7, "finished": False}, 1, "failed"),
])
def test_outcomes(start, summary, code, word):
    assert plan.outcome(start, summary, code) == word


def test_the_summary_is_the_last_json_line():
    lines = ["[generator] step 20/20 | loss 7.1", '{"stage": "generator", "step": 20, "finished": true}', ""]
    assert plan.last_summary(lines) == {"stage": "generator", "step": 20, "finished": True}
    assert plan.last_summary(["Traceback ...", "ValueError: x"]) is None


def test_paths_must_stay_on_the_runs_volume():
    assert plan.volume_path("runs/tinystories/generator", "runs", "run_dir") == "runs/tinystories/generator"
    assert plan.volume_path("./artifacts/x/", "artifacts", "--out") == "artifacts/x"
    for bad in ("/tmp/x", "runs/../data/x", "../runs/x", "data/x", "runs", "artifacts/x"):
        with pytest.raises(plan.GuardError, match="relative path under runs/"):
            plan.volume_path(bad, "runs", "run_dir")
    assert plan.volume_path("artifacts/x", ("runs", "artifacts"), "--dest") == "artifacts/x"
    assert plan.config_path("configs/tinystories/generator.yaml") == "configs/tinystories/generator.yaml"
    for bad in ("/Users/x/configs/a.yaml", "a.yaml", "configs/a.txt"):
        with pytest.raises(plan.GuardError, match="--config must be a YAML file under configs/"):
            plan.config_path(bad)


def test_overrides_are_parsed():
    items = plan.parse_overrides("train.max_steps=20 'tokenizer.path=data/a b.pt' train.max_steps=30")
    assert items == ["train.max_steps=20", "tokenizer.path=data/a b.pt", "train.max_steps=30"]
    assert plan.parse_overrides("") == []
    with pytest.raises(plan.GuardError, match="key=value"):
        plan.parse_overrides("train.max_steps 20")


def test_files_to_fetch_are_the_missing_and_the_wrong_sized():
    complete = {name: size for name, (*_, size) in plan.TINYSTORIES_FILES.items()}
    assert plan.files_to_fetch(complete) == []
    assert plan.files_to_fetch({**complete, "valid_bpe_8192.bin": 5}) == ["valid_bpe_8192.bin"]
    assert len(plan.files_to_fetch({})) == 6


def test_speeds_and_machine_files_agree():
    """The speed table is for the machine settings modal_app.py applies per GPU."""
    for (gpu, stage), speed in plan.SPEEDS.items():
        machine = OmegaConf.load(REPO_ROOT / "configs" / "machines" / f"{plan.GPU_MACHINE[gpu]}.yaml")
        train = machine[stage]["train"]
        assert train["batch_size"] == speed.batch_size, (gpu, stage)
        assert bool(train.get("compile", False)) == speed.compile, (gpu, stage)
    assert set(plan.GPU_MACHINE) == set(plan.GPU_USD_PER_HOUR)


def test_the_package_never_imports_modal():
    for path in (REPO_ROOT / "src" / "ncm_train").glob("*.py"):
        text = path.read_text()
        assert "import modal" not in text and "from modal" not in text, path.name


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_the_modal_app_defines_the_commands_and_five_jobs_and_nothing_costs_while_idle():
    import modal

    import modal_app

    assert modal_app.app.name == plan.APP_NAME == "ncm-jobs"
    assert modal_app.COMMANDS == ("deploy", "fetch_data", "train", "status", "logs", "cancel", "evaluate", "export",
                                  "check", "download")
    for name in modal_app.COMMANDS:
        assert callable(getattr(modal_app, name)), name
    for name in ("fetch_data_job", "train_job", "evaluate_job", "export_job", "check_job"):
        assert isinstance(getattr(modal_app, name), modal.Function), name
    assert modal_app.JOB["retries"] == 0 and "min_containers" not in modal_app.JOB
    assert not {"schedule", "min_containers", "buffer_containers", "keep_warm"} & set(modal_app.JOB)
    assert modal_app.JOB["cpu"] == plan.JOB_CPU_CORES and modal_app.JOB["memory"] == plan.JOB_MEMORY_GIB * 1024
    source = (REPO_ROOT / "cloud" / "modal_app.py").read_text()
    for word in ("schedule=", "min_containers=", "buffer_containers=", "keep_warm", "modal.Cron", "modal.Period",
                 "local_entrypoint", ".remote("):
        assert word not in source, word
    parser = modal_app._parser()
    arguments = vars(parser.parse_args(["train", "--stage", "generator", "--config", "configs/g.yaml", "--gpu", "T4",
                                        "--max-hours", "0.26", "--overrides", "a=1 b=2", "--yes"]))
    assert arguments["function"] is modal_app.train and arguments["max_hours"] == 0.26 and arguments["yes"]
    assert arguments["overrides"] == "a=1 b=2" and arguments["machine"] == ""


class FakeVolume:
    """listdir / read_file of a Modal volume, from a dict of path -> bytes."""

    def __init__(self, files):
        self.files = files

    def listdir(self, path, recursive=True):
        from modal.volume import FileEntry, FileEntryType

        return [FileEntry(name, FileEntryType.FILE, 0, len(data)) for name, data in self.files.items()
                if name.startswith(path + "/")]

    def read_file(self, path):
        yield self.files[path]


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_download_refuses_to_replace_local_files_without_overwrite(tmp_path):
    import modal_app

    volume = FakeVolume({"runs/x/metrics.jsonl": b"new", "runs/x/checkpoints/step_00000001.pt": b"weights",
                         "runs/x/logs/a.log": b"log"})
    jobs = [("runs/x", "runs/modal/x", True)]
    assert modal_app._download_files(volume, jobs, tmp_path, overwrite=False) == 2
    assert (tmp_path / "runs/modal/x/metrics.jsonl").read_bytes() == b"new"
    assert not (tmp_path / "runs/modal/x/checkpoints").exists()

    (tmp_path / "runs/modal/x/metrics.jsonl").write_bytes(b"local")
    (tmp_path / "runs/modal/x/logs/a.log").unlink()
    with pytest.raises(plan.GuardError, match="Refusing to overwrite 1 local file"):
        modal_app._download_files(volume, jobs, tmp_path, overwrite=False)
    assert (tmp_path / "runs/modal/x/metrics.jsonl").read_bytes() == b"local"  # nothing was copied
    assert not (tmp_path / "runs/modal/x/logs/a.log").exists()
    assert modal_app._download_files(volume, jobs, tmp_path, overwrite=True) == 2
    assert (tmp_path / "runs/modal/x/metrics.jsonl").read_bytes() == b"new"


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_a_machine_path_is_read_relative_to_the_repo_like_the_config(tmp_path, monkeypatch):
    import modal_app

    monkeypatch.chdir(tmp_path)  # not the repo
    loaded = modal_app._load_locally("configs/tinystories/generator.yaml", [], "configs/machines/h100.yaml")
    assert (loaded.train.batch_size, loaded.train.compile) == (64, True)
    assert modal_app._load_locally("configs/tinystories/generator.yaml", [], "t4").train.batch_size == 16


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_a_runs_metrics_are_read_from_the_volume_for_the_duplicate_rule():
    from modal.exception import NotFoundError

    import modal_app

    class Volume:
        def read_file(self, path):
            if path != "runs/x/metrics.jsonl":
                raise NotFoundError("not found")
            yield b'{"event": "train", "step": 20}\n{"event": "eval", "step": 20, "valid_accuracy": 0.5}\n'

    assert modal_app._volume_text("runs/y/metrics.jsonl", Volume()) == ""
    evaluated = plan.evaluated_steps(modal_app._volume_text("runs/x/metrics.jsonl", Volume()))
    assert evaluated == {20}
    with pytest.raises(plan.GuardError, match="already has an eval record"):
        plan.pick_evaluation_step([10, 20], None, evaluated)


def test_modal_training_jobs_do_not_evaluate():
    plan.check_train_overrides(["train.max_steps=20", "eval.max_windows=256"])
    for item in ("eval.every_steps=1000", " eval.every_steps =0"):
        with pytest.raises(plan.GuardError, match="do not evaluate during training.*evaluate command"):
            plan.check_train_overrides(["train.max_steps=20", item])
    command = plan.train_command("py", "tokenizer", "configs/t.yaml", ["train.max_steps=5"], None, False, 1.0)
    assert command[-4:] == ["eval.every_steps=0", "checkpoint.every_minutes=5", "checkpoint.keep_milestones=true",
                            "train.deadline_unix=1"]


def test_the_evaluation_command_and_its_price():
    assert plan.evaluate_command("py", "configs/g.yaml", ["eval.max_windows=256"], "t4", 20) == [
        "py", "-m", "ncm_train.cli", "evaluate", "--config", "configs/g.yaml", "--eval-log", "evals.jsonl",
        "--machine", "t4", "--step", "20", "eval.max_windows=256"]
    assert plan.evaluate_command("py", "configs/g.yaml", [], None, None) == [
        "py", "-m", "ncm_train.cli", "evaluate", "--config", "configs/g.yaml", "--eval-log", "evals.jsonl"]
    est = plan.estimate_evaluation("H100", "generator", 10000, 2048, max_hours=0.5)
    assert est.hours == pytest.approx(2048 / (3 * 433) / 3600 + 5 / 60)
    assert est.expected_cost == pytest.approx(est.hours * plan.hourly_rate("H100"))
    assert est.max_cost == pytest.approx(0.5 * plan.hourly_rate("H100"))
    text = plan.format_evaluation_estimate(est)
    assert "checkpoint of update 10000, 2,048 windows" in text and f"${est.max_cost:.2f}" in text
    everything = plan.estimate_evaluation("T4", "tokenizer", 5, 0, max_hours=0.05)
    assert everything.windows == plan.ALL_VALIDATION_WINDOWS
    assert "assumed" in plan.format_evaluation_estimate(everything)
    assert everything.hours > 0.05
    assert everything.expected_cost == pytest.approx(0.05 * plan.hourly_rate("T4"))  # capped at max hours
    assert "not set: --max-hours is missing" in plan.format_evaluation_estimate(est, max_hours_given=False)


def test_which_checkpoint_an_evaluation_scores_and_the_duplicate_rule():
    names = ["runs/x/checkpoints/step_00000020.pt", "runs/x/checkpoints/step_00000010.pt", "runs/x/metrics.jsonl"]
    steps = plan.checkpoint_steps(names)
    assert steps == [10, 20]
    assert plan.pick_evaluation_step(steps, None, set()) == 20
    assert plan.pick_evaluation_step(steps, 10, {20}) == 10
    with pytest.raises(plan.GuardError, match="No checkpoint of update 15; there are: 10, 20"):
        plan.pick_evaluation_step(steps, 15, set())
    with pytest.raises(plan.GuardError, match="Update 20 already has an eval record"):
        plan.pick_evaluation_step(steps, None, {20})
    with pytest.raises(plan.GuardError, match="no checkpoint"):
        plan.pick_evaluation_step([], None, set())
    text = "\n".join(['{"event": "eval", "step": 10}', '{"event": "train", "step": 20}', "torn {",
                      '{"event": "eval", "step": 30, "seconds": 1.5}'])
    assert plan.evaluated_steps(text) == {10, 30}


# --- checkpoints every 5 minutes on Modal ----------------------------------------------------------------


def test_modal_training_jobs_save_every_five_minutes_and_the_estimate_pays_for_it():
    assert plan.CHECKPOINT_EVERY_MINUTES == 5 and plan.SAVE_SECONDS == 7
    command = plan.train_command("py", "generator", "configs/g.yaml", [], "h100", False, 1.0)
    assert "checkpoint.every_minutes=5" in command
    with pytest.raises(plan.GuardError, match="every 5 minutes.*drop that override"):
        plan.check_train_overrides(["checkpoint.every_minutes=30"])
    plan.check_train_overrides(["checkpoint.keep=3", "checkpoint.every_steps=500"])  # these stay the config's

    plain = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=8)
    saving = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=8, checkpoint_minutes=5)
    train_s = 10000 * 1024 / 433
    saves = int(train_s // 300) + 1
    assert saving.save_hours == pytest.approx(saves * 7 / 3600)
    assert saving.total_hours == pytest.approx(plain.total_hours + saves * 7 / 3600)
    assert 0.02 < saving.save_hours / (train_s / 3600) < 0.025       # about 2 % of the run time
    assert saving.expected_cost > plain.expected_cost and plain.save_hours == 0
    text = plan.format_estimate(saving, 64, True)
    assert "Checkpoints:       every 5 min" in text and f"{saving.save_hours * 60:.1f} min" in text
    assert "loses at most 5 min" in text and "Checkpoints:" not in plan.format_estimate(plain, 64, True)
    assert text.index("Expected:") < text.index("Checkpoints:") < text.index("This job:")
    assert plan.checkpoint_saves(0, 5) == 0 and plan.checkpoint_saves(299, 5) == 1
    assert plan.checkpoint_saves(600, 5) == 3
    assert plan.checkpoint_saves(1000, 0) == 0


# --- call states, records, the status report --------------------------------------------------------------


TRAIN_RESULT = {"outcome": "finished", "step": 10, "max_steps": 10, "start_step": 0, "exit_code": 0}


@pytest.mark.parametrize("poll, value, kwargs, state", [
    (plan.POLL_PENDING, None, {}, plan.RUNNING),
    (plan.POLL_PENDING, None, {"cancel_requested": True}, plan.RUNNING),
    (plan.POLL_RETURNED, TRAIN_RESULT, {}, plan.FINISHED),
    (plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "stopped on time", "step": 7}, {}, plan.STOPPED),
    (plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "stopped", "step": 7}, {}, plan.STOPPED),
    (plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "already finished"}, {}, plan.FINISHED),
    (plan.POLL_NO_ANSWER, None, {"message": "ServiceError: unavailable"}, plan.UNKNOWN),
    (plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "failed", "exit_code": 1}, {}, plan.FAILED),
    (plan.POLL_RETURNED, {"exit_code": 0, "result": {"step": 20}}, {}, plan.FINISHED),
    (plan.POLL_RETURNED, {"exit_code": 0, "result": None}, {}, plan.FAILED),
    (plan.POLL_RETURNED, 0, {}, plan.FINISHED),
    (plan.POLL_RETURNED, 2, {}, plan.FAILED),
    (plan.POLL_RETURNED, "fetched: nothing (all present); all sizes as expected\n...", {}, plan.FINISHED),
    (plan.POLL_TIMEOUT, None, {}, plan.TIMED_OUT),
    (plan.POLL_EXPIRED, None, {}, plan.UNKNOWN),
    (plan.POLL_ERROR, None, {"message": "RemoteError: boom"}, plan.FAILED),
    (plan.POLL_ERROR, None, {"message": "RemoteError: x", "graph_status": "TERMINATED"}, plan.CANCELLED),
    (plan.POLL_ERROR, None, {"message": "InputCancellation: Input was cancelled by user"}, plan.CANCELLED),
    (plan.POLL_ERROR, None, {"message": "RemoteError: x", "cancel_requested": True}, plan.CANCELLED),
])
def test_call_states(poll, value, kwargs, state):
    found = plan.classify_call(poll, value, **kwargs)
    assert found.state == state
    assert found.running == (state == plan.RUNNING or poll == plan.POLL_NO_ANSWER)
    assert found.ended == (poll not in (plan.POLL_PENDING, plan.POLL_NO_ANSWER))  # expired: UNKNOWN but ended


def test_a_call_state_names_the_outcome_or_the_error():
    assert plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT).detail == \
        "finished at update 10 of 10 (this job started at 0)"
    assert plan.classify_call(plan.POLL_RETURNED, {"exit_code": 0, "result": {"step": 20}}).detail == \
        "evaluated update 20"
    assert plan.classify_call(plan.POLL_ERROR, message="GuardError: Too little time\nmore").detail == \
        "error: GuardError: Too little time"
    assert "cancel requested" in plan.classify_call(plan.POLL_PENDING, cancel_requested=True).detail
    with pytest.raises(ValueError):
        plan.classify_call("nonsense")


def test_records_results_and_logs_are_found_by_call_id():
    names = ["runs/x/modal-calls/fc-AAA.json", "runs/x/modal-calls/fc-AAA.result.json",
             "runs/x/modal-calls/fc-BBB.json", "runs/x/modal-calls/notes.txt", "runs/x/modal-calls/fc-CCC.json.part"]
    assert plan.record_call_ids(names) == ["fc-AAA", "fc-BBB"]
    assert plan.record_path("runs/x", "fc-A") == "runs/x/modal-calls/fc-A.json"
    assert plan.result_path("runs/x", "fc-A") == "runs/x/modal-calls/fc-A.result.json"
    log = plan.train_log_path("runs/x", 1_800_000_000, "fc-A")
    assert log == "runs/x/logs/train-20270115-080000-fc-A.log"
    assert plan.train_log_path("runs/x", 1_800_000_000, None) == "runs/x/logs/train-20270115-080000.log"
    assert plan.log_of_call(["runs/x/logs/train-1.log", log], "fc-A") == log
    assert plan.log_of_call(["runs/x/logs/train-1.log"], "fc-A") is None
    assert plan.check_call_id("fc-01ABCxyz") == "fc-01ABCxyz"
    for bad in ("", "ap-123", "fc-../x", "fc-1 --yes"):
        with pytest.raises(plan.GuardError, match="--call-id must look like fc-"):
            plan.check_call_id(bad)


def _record(call_id="fc-A", started=1_800_000_000.0, **details):
    return plan.call_record(call_id, "train_job", "runs/x", started, "T4", 0.26, 936, **details)


def test_the_record_holds_what_finds_and_continues_a_run():
    record = _record(stage="generator", continue_command="uv run ... train --yes")
    assert record["call_id"] == "fc-A" and record["app"] == "ncm-jobs" and record["target"] == "runs/x"
    assert record["started_unix"] == 1_800_000_000.0 and record["started_utc"] == "2027-01-15 08:00:00 UTC"
    assert (record["gpu"], record["max_hours"], record["timeout_s"]) == ("T4", 0.26, 936)
    assert record["deadline_unix"] == 1_800_000_000.0 + 6 * 3600 + 936 + 15 * 60  # spawn, queue, timeout, slack
    assert record["continue_command"] == "uv run ... train --yes"
    assert [r["call_id"] for r in plan.newest_first([_record("fc-old", 1.0), _record("fc-new", 2.0)])] == \
        ["fc-new", "fc-old"]


def test_no_second_job_while_a_call_of_the_run_is_running():
    now = 1_800_000_000.0 + 600
    ended = (_record("fc-old"), plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT))
    plan.refuse_if_running("runs/x", [ended], now)
    running = (_record("fc-new"), plan.classify_call(plan.POLL_PENDING))
    with pytest.raises(plan.GuardError, match=r"fc-new \(train_job.*on ncm-runs:runs/x: running") as error:
        plan.refuse_if_running("runs/x", [ended, running], now)
    assert "counts as running until 2027-01-15 14:30:36 UTC (6.3 h from now)" in str(error.value)
    assert "status --run-dir runs/x" in str(error.value) and "cancel --call-id fc-new" in str(error.value)
    plan.refuse_if_running("runs/x", [running], now, functions=("evaluate_job",))  # only these functions


def test_the_status_report():
    now = 1_800_000_000.0 + 600
    running = plan.classify_call(plan.POLL_PENDING)
    text = plan.status_report("runs/x", [(_record(), "fc-A", running)], 40, now)
    assert text.splitlines()[0] == "ncm-runs:runs/x: newest checkpoint at update 40"
    assert "fc-A  train_job  T4, max 0.26 h, started 2027-01-15 08:00:00 UTC: RUNNING" in text
    assert "for 10.0 min, counts as running until 2027-01-15 14:30:36 UTC at the latest" in text
    assert "logs --call-id fc-A --follow" in text and "cancel --call-id fc-A" in text

    command = "uv run --group cloud python cloud/modal_app.py train --stage generator --yes"
    stopped = plan.classify_call(plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "stopped on time", "step": 7})
    text = plan.status_report("runs/x", [(_record(continue_command=command), "fc-A", stopped)], 7, now)
    assert "STOPPED, stopped on time at update 7 of 10" in text and text.endswith("\n  " + command)
    for state in (plan.classify_call(plan.POLL_TIMEOUT), plan.classify_call(plan.POLL_ERROR, cancel_requested=True)):
        assert plan.status_report("runs/x", [(_record(continue_command=command), "fc-A", state)], 7, now) \
            .endswith(command)
    done = plan.status_report("runs/x", [(_record(continue_command=command), "fc-A",
                                          plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT))], 10, now)
    assert "FINISHED, finished at update 10 of 10" in done and "Nothing is left running" in done
    assert command not in done
    assert "No recorded call" in plan.status_report("runs/x", [], None, now)
    assert "no checkpoint yet" in plan.status_report("runs/x", [], None, now)
    alone = plan.status_report(None, [(None, "fc-B", plan.classify_call(plan.POLL_RETURNED, 0))], None, now)
    assert alone == "fc-B: FINISHED, exit code 0"


def test_the_deployment_is_tagged_with_a_fingerprint_of_its_code():
    files = {"src/a.py": b"x = 1\n", "configs/b.yaml": b"a: 1\n"}
    tag = plan.code_tag(files)
    assert tag.startswith("code-") and len(tag) == 17
    assert plan.code_tag(dict(reversed(list(files.items())))) == tag            # order does not matter
    assert plan.code_tag({**files, "src/a.py": b"x = 2\n"}) != tag             # content does
    assert plan.code_tag({"src/a.py": b"x = 1\n", "configs/b.yaml2": b"a: 1\n"}) != tag
    rows = [{"Version": "v2", "Tag": "code-new"}, {"Version": "v10", "Tag": "code-newest"},
            {"Version": "v1", "Tag": None}]
    assert plan.newest_tag(rows) == "code-newest"
    assert plan.newest_tag([{"Version": "v1"}]) is None and plan.newest_tag([]) is None
    # what `modal app history --json` prints (client 1.7.0)
    history = [{"version": "v1", "time_deployed": "2026-12-13 15:08:30+01:00", "client": "1.7.0", "tag": "code-a"},
               {"version": "v2", "tag": "code-b"}]
    assert plan.newest_tag(history) == "code-b"


# --- the launch: guard first, then deploy, spawn, record ---------------------------------------------------


class FakeOps:
    """The Modal side of `start_training`, recorded. `calls` is what every look at the run's calls gives,
    or a list of such answers, one per look (the last one repeats)."""

    def __init__(self, checkpoints=(), calls=(), max_steps=10, stage="generator", write_fails=False,
                 deadline=None, looks=None, spawn_fails=False, pending_write_fails=False):
        self.events = []
        self.checkpoints = list(checkpoints)
        self.looks = [list(look) for look in looks] if looks else [list(calls)]
        self.write_fails = write_fails
        self.pending_write_fails = pending_write_fails
        self.spawn_fails = spawn_fails
        self.removed = []
        self.loaded = OmegaConf.create({
            "stage": stage, "run_dir": "runs/spawn-test/generator",
            "train": {"max_steps": max_steps, "global_batch_size": 32, "batch_size": 16, "compile": False,
                      "deadline_unix": deadline},
            "checkpoint": {"every_steps": 5, "keep": 2}})
        self.records = {}

    def load(self, config, overrides, machine):
        self.events.append(("load", config, tuple(overrides), machine))
        return self.loaded

    def checkpoint_files(self, run_dir):
        self.events.append(("checkpoints", run_dir))
        return self.checkpoints

    def calls(self, target):
        self.events.append(("calls", target))
        return self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]

    def ensure_deployed(self):
        self.events.append(("deploy",))

    def app_url(self):
        self.events.append(("app_url",))
        return "https://modal.com/id/ap-TEST"

    def spawn(self, function, args, gpu, timeout_s):
        self.events.append(("spawn", function, gpu, timeout_s))
        if self.spawn_fails:
            raise RuntimeError("spawn failed")
        self.spawned = args
        return "fc-NEW"

    def write_record(self, path, record):
        pending = "/pending-" in path
        self.events.append(("pending" if pending and not record.get("call_id") else
                            "fill" if pending else "record", path))
        if (self.pending_write_fails and pending) or (self.write_fails and not pending):
            raise OSError("network down")
        self.records[path] = dict(record)

    def remove_record(self, path):
        self.events.append(("remove", path))
        self.removed.append(path)
        self.records.pop(path, None)

    @property
    def call_records(self):
        return {path: record for path, record in self.records.items() if "/pending-" not in path}


TRAIN_ARGS = {"stage": "generator", "config": "configs/tinystories/generator.yaml", "gpu": "T4", "max_hours": 0.26,
              "yes": True, "overrides": "train.max_steps=10 run_dir=runs/spawn-test/generator", "machine": ""}


def _start(ops, **changes):
    said = []
    changes = {"host": "mac.local", "pid": 4242, **changes}
    result = plan.start_training(ops, said.append, clock=lambda: 1_800_000_000.0, **{**TRAIN_ARGS, **changes})
    return result, "\n".join(said)


def test_the_launch_checks_and_guards_before_it_deploys_spawns_and_records():
    ops = FakeOps()
    launched, said = _start(ops)
    kinds = [event[0] for event in ops.events]
    assert kinds == ["load", "checkpoints", "calls", "pending", "deploy", "calls", "spawn", "fill", "record",
                     "app_url"]
    pending = "runs/spawn-test/generator/modal-calls/pending-mac.local-4242-1800000000000.json"
    assert ops.events[3][1] == pending and not ops.removed            # the pending record stays, with the id
    assert ops.records[pending]["call_id"] == "fc-NEW"
    assert ops.records[pending]["deadline_unix"] == 1_800_000_000.0 + 60 * 60 + 6 * 3600 + 936 + 15 * 60
    assert ops.events[0] == ("load", "configs/tinystories/generator.yaml",
                             ("train.max_steps=10", "run_dir=runs/spawn-test/generator"), "t4")
    assert ops.events[6] == ("spawn", "train_job", "T4", 936)
    stage, config, items, machine, gpu, timeout_s, command = ops.spawned
    assert (stage, config, machine, gpu, timeout_s) == ("generator", "configs/tinystories/generator.yaml", "t4",
                                                        "T4", 936)
    assert items == ["train.max_steps=10", "run_dir=runs/spawn-test/generator"]
    assert command.startswith(plan.CLI + " train --stage generator") and command.endswith("--yes")
    path = "runs/spawn-test/generator/modal-calls/fc-NEW.json"
    record = ops.records[path]
    assert launched.call_id == "fc-NEW" and launched.record == record
    assert (record["call_id"], record["function"], record["gpu"], record["max_hours"], record["timeout_s"]) == \
        ("fc-NEW", "train_job", "T4", 0.26, 936)
    assert record["started_unix"] == 1_800_000_000.0 and record["continue_command"] == command
    assert record["target"] == "runs/spawn-test/generator" and record["machine"] == ""
    assert "Started train_job as call fc-NEW" in said and "https://modal.com/id/fc-NEW" in said
    assert "app:  https://modal.com/id/ap-TEST" in said
    assert "Checkpoints:       every 5 min" in said
    assert "status --run-dir runs/spawn-test/generator" in said and "logs --call-id fc-NEW --follow" in said
    assert "cancel --call-id fc-NEW --run-dir runs/spawn-test/generator" in said
    assert "can now close the terminal" in said


@pytest.mark.parametrize("changes, message", [
    ({"yes": False}, "run the same command with --yes"),
    ({"max_hours": 0.0}, "pass --max-hours"),
    ({"max_hours": 0.25}, "Too little time"),
    ({"gpu": "V100"}, "--gpu must be one of"),
    ({"stage": "tokenizer"}, "is a generator config, not a tokenizer config"),
    ({"overrides": "checkpoint.every_minutes=30"}, "every 5 minutes"),
])
def test_nothing_is_deployed_or_spawned_when_the_guard_refuses(changes, message):
    ops = FakeOps()
    with pytest.raises(plan.GuardError, match=message):
        _start(ops, **changes)
    assert not {"pending", "deploy", "spawn", "record"} & {event[0] for event in ops.events}


def test_without_yes_the_estimate_is_printed_and_nothing_starts():
    ops = FakeOps()
    said = []
    with pytest.raises(plan.GuardError):
        plan.start_training(ops, said.append, clock=lambda: 0.0, **{**TRAIN_ARGS, "yes": False})
    assert "GPU:               T4" in "\n".join(said) and "Maximum:           0.26 h" in "\n".join(said)


def test_the_launch_is_refused_while_a_call_of_the_run_is_running():
    running = (_record("fc-RUN"), plan.classify_call(plan.POLL_PENDING))
    ops = FakeOps(calls=[running])
    with pytest.raises(plan.GuardError, match="fc-RUN .*counts as running until"):
        _start(ops)
    assert [event[0] for event in ops.events] == ["load", "checkpoints", "calls"]
    ended = (_record("fc-OLD"), plan.classify_call(plan.POLL_ERROR, cancel_requested=True))
    launched, _ = _start(FakeOps(calls=[ended]))
    assert launched.call_id == "fc-NEW"


def test_a_finished_run_starts_nothing():
    ops = FakeOps(checkpoints=["runs/spawn-test/generator/checkpoints/step_00000010.pt"])
    launched, said = _start(ops)
    assert launched is None and "Already finished" in said
    assert not {"deploy", "spawn"} & {event[0] for event in ops.events}


def test_a_resumed_run_is_estimated_from_its_checkpoint():
    ops = FakeOps(checkpoints=["runs/spawn-test/generator/checkpoints/step_00000004.pt"])
    _, said = _start(ops)
    assert "newest checkpoint at update 4" in said and "updates 4 -> 10 (6 remaining)" in said


def test_a_record_that_cannot_be_written_does_not_lose_the_job():
    ops = FakeOps(write_fails=True)
    launched, said = _start(ops)
    assert launched.call_id == "fc-NEW" and "WARNING: the record could not be written (network down)" in said
    assert "Keep the call id fc-NEW" in said


def test_a_dropped_user_deadline_is_noted_in_the_record():
    ops = FakeOps(deadline=1_800_000_000 + 3600)
    _start(ops, max_hours=2, overrides="train.deadline_unix=1800003600 run_dir=runs/spawn-test/generator")
    record = next(iter(ops.call_records.values()))
    assert record["deadline_dropped"] and "deadline" not in record["continue_command"]


def test_other_jobs_deploy_and_spawn_through_the_same_launch():
    ops = FakeOps()
    said = []
    launched = plan.launch(ops, said.append, "export_job", ["artifacts/x", "", "runs/x", False], gpu=None,
                           timeout_s=None, max_hours=None, target=None, details={})
    assert [event[0] for event in ops.events] == ["deploy", "spawn", "app_url"] and launched.record is None
    assert "status --call-id fc-NEW" in "\n".join(said)


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_the_deployed_code_is_every_file_of_the_image():
    import modal_app

    files = modal_app._code_files()
    for name in ("cloud/modal_app.py", "cloud/modal_plan.py", "scripts/setup.sh", "uv.lock", "pyproject.toml",
                 "src/ncm_train/trainer.py", "configs/tinystories/generator.yaml", "configs/machines/t4.yaml"):
        assert name in files, name
    assert not [name for name in files if "__pycache__" in name or name.endswith(".DS_Store")]
    assert not [name for name in files if name.startswith(("tests/", "runs/", "data/", "vendor/"))]


@pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed (uv sync --group cloud)")
def test_a_record_is_uploaded_to_its_path_on_the_volume():
    import modal_app

    class Volume:
        uploaded = {}

        def batch_upload(self, force=False):
            volume = self

            class Batch:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def put_file(self, data, path):
                    volume.uploaded[path] = (data.read(), force)

            return Batch()

    volume = Volume()
    modal_app._put_text("runs/x/modal-calls/fc-A.json", '{"a": 1}', volume)
    assert volume.uploaded == {"/runs/x/modal-calls/fc-A.json": (b'{"a": 1}', True)}


# --- review round 1 -----------------------------------------------------------------------------------------

needs_modal = pytest.mark.skipif(importlib.util.find_spec("modal") is None,
                                 reason="modal is not installed (uv sync --group cloud)")


class FakeCall:
    """modal.FunctionCall.from_id(...) of one call: `get` gives `outcome` (raised when an exception)."""

    def __init__(self, outcome=None, tail=(), stream=()):
        self.outcome, self.cancelled = outcome, None
        self.object_id = "fc-A"
        self.logs = types.SimpleNamespace(tail=lambda entries: [types.SimpleNamespace(message=m) for m in tail],
                                          stream=lambda: [types.SimpleNamespace(message=m) for m in stream])
        self.tail_entries = None

    def get(self, timeout=None):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def get_call_graph(self):
        return []

    def cancel(self, terminate_containers=False):
        self.cancelled = terminate_containers


def _with_call(monkeypatch, call):
    import modal

    monkeypatch.setattr(modal.FunctionCall, "from_id", staticmethod(lambda call_id: call))
    return call


def _remote(error):
    error.__line_cache__ = {}  # what the client puts on an exception rebuilt from the job's pickle
    return error


def test_3_the_continue_hint_follows_the_newest_training_call():
    now = 1_800_000_000.0 + 600
    command = "uv run --group cloud python cloud/modal_app.py train --stage generator --yes"
    train = _record("fc-T", 1_800_000_000.0, continue_command=command)
    evaluation = {**_record("fc-E", 1_800_000_100.0), "function": "evaluate_job"}
    stopped = plan.classify_call(plan.POLL_RETURNED, {**TRAIN_RESULT, "outcome": "stopped on time", "step": 7})
    evaluated = plan.classify_call(plan.POLL_RETURNED, {"exit_code": 0, "result": {"step": 7}})
    text = plan.status_report("runs/x", [(evaluation, "fc-E", evaluated), (train, "fc-T", stopped)], 7, now)
    assert text.endswith("\n  " + command)
    running = plan.classify_call(plan.POLL_PENDING)
    finished = plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT)
    text = plan.status_report("runs/x", [(evaluation, "fc-E", running), (train, "fc-T", finished)], 10, now)
    assert "logs --call-id fc-E --follow" in text and "cancel --call-id fc-E --run-dir runs/x" in text
    assert "Nothing is left running" not in text and command not in text
    no_answer = plan.classify_call(plan.POLL_NO_ANSWER, message="ServiceError: down")
    text = plan.status_report("runs/x", [(train, "fc-T", no_answer)], 10, now)
    assert "UNKNOWN, Modal gave no answer" in text and "cancel --call-id fc-T" in text and command not in text
    over = plan.state_of_launch({**train, "job_started_unix": 1_800_000_000.0}, now + 3 * 3600)
    assert over.state == plan.OVER
    assert plan.status_report("runs/x", [(train, "fc-T", over)], 7, now + 3 * 3600).endswith(command)


def test_4_a_stopped_job_is_not_reported_finished():
    for outcome in ("stopped on time", "stopped"):
        state = plan.describe_result({**TRAIN_RESULT, "outcome": outcome, "step": 7})
        assert state.state == plan.STOPPED and state.detail.startswith(outcome)


@needs_modal
def test_5_and_11_the_end_of_a_job_writes_the_continue_command_and_survives_a_failed_result_write(tmp_path, capsys):
    import modal_app

    run_dir = str(tmp_path / "runs" / "x")
    log = tmp_path / "runs" / "x" / "logs" / "train-1-fc-A.log"
    log.parent.mkdir(parents=True)
    log.write_text("[generator] step 7/10\n")
    result = {**TRAIN_RESULT, "outcome": "stopped on time", "step": 7, "log": str(log)}
    returned = modal_app._finish_job(result, run_dir, "fc-A", "uv run ... train --yes")
    assert returned is result and "ended_unix" in result
    assert log.read_text().endswith("continue the run with:\n  uv run ... train --yes\n")
    assert json.loads((tmp_path / "runs/x/modal-calls/fc-A.result.json").read_text())["outcome"] == "stopped on time"
    assert "continue the run with" in capsys.readouterr().out

    (tmp_path / "runs/x/modal-calls/fc-A.result.json").unlink()
    (tmp_path / "runs/x/modal-calls").rmdir()
    (tmp_path / "runs/x/modal-calls").write_text("a file where the directory should be")
    returned = modal_app._finish_job({**TRAIN_RESULT}, run_dir, "fc-A", "")
    assert returned["outcome"] == "finished"
    assert "warning:" in capsys.readouterr().out


def test_6_log_tails_are_cut_by_lines_not_entries():
    chunks = ["a\nb", "c\n", "d\ne\n"]
    assert plan.last_lines(chunks, 2) == "d\ne\n"
    assert plan.last_lines(chunks, 3) == "bc\nd\ne\n"
    assert plan.last_lines(["x"], 5) == "x\n" and plan.last_lines([], 5) == ""
    assert plan.tail_entries(40) == 200 and plan.tail_entries(1000) == 5000


@needs_modal
def test_6_logs_write_chunks_as_they_are(monkeypatch, capsys):
    import modal_app

    call = _with_call(monkeypatch, FakeCall(tail=["one\ntw", "o\n", "three\n"], stream=["x", "y\n"]))
    modal_app.logs(call_id="fc-A", lines=2)
    assert capsys.readouterr().out == "two\nthree\n"
    modal_app.logs(call_id="fc-A", follow=True)
    assert "\nxy\n" in capsys.readouterr().out
    assert call.cancelled is None


def test_7_one_final_save_per_job_is_counted():
    assert plan.checkpoint_saves(600, 5, jobs=0) == 2 and plan.checkpoint_saves(600, 5, jobs=3) == 5
    est = plan.estimate("T4", "tokenizer", 0, 30000, 4096, max_hours=24, checkpoint_minutes=5)
    train_s = 30000 * 4096 / 243
    assert est.jobs == 7  # the timed saves (3 h of them) add a seventh job of 24 h
    assert est.save_hours == pytest.approx((int(train_s // 300) + est.jobs) * 7 / 3600)
    one = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=8, checkpoint_minutes=5)
    assert one.jobs == 1 and one.save_hours == pytest.approx((int(10000 * 1024 / 433 // 300) + 1) * 7 / 3600)


def _volume(monkeypatch, modal_app, files):
    monkeypatch.setattr(modal_app, "_volume_files", lambda path, volume=None: [
        types.SimpleNamespace(path=name) for name in files if name.startswith(path + "/")])
    monkeypatch.setattr(modal_app, "_volume_text", lambda path, volume=None: files[path])


@needs_modal
def test_8_the_volume_log_of_a_run_is_its_newest_training_call(monkeypatch, capsys):
    import modal_app

    train = _record("fc-T", 1.0)
    evaluation = {**_record("fc-E", 2.0), "function": "evaluate_job"}
    finished = plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT)
    monkeypatch.setattr(modal_app, "_calls", lambda target, now=None: [(evaluation, "fc-E", finished),
                                                                       (train, "fc-T", finished)])
    _volume(monkeypatch, modal_app, {"runs/x/logs/train-20261213-140000-fc-T.log": "t1\nt2\n",
                                     "runs/x/logs/train-20261213-150000-fc-Z.log": "z\n"})
    modal_app.logs(run_dir="runs/x", from_volume=True, lines=5)
    out = capsys.readouterr().out
    assert "train-20261213-140000-fc-T.log" in out and out.endswith("t1\nt2\n")
    monkeypatch.setattr(modal_app, "_calls", lambda target, now=None: [])  # no record: the newest train log
    modal_app.logs(run_dir="runs/x", from_volume=True, lines=5)
    assert capsys.readouterr().out.endswith("z\n")
    assert plan.newest_train_log(["l/train-20261213-140000.log", "l/train-20261213-150000-fc-A.log", "l/x.log"]) \
        == "l/train-20261213-150000-fc-A.log"


@needs_modal
def test_9_an_empty_modal_log_falls_back_to_the_volume(monkeypatch, capsys):
    import modal_app

    _with_call(monkeypatch, FakeCall(tail=[]))
    _volume(monkeypatch, modal_app, {"runs/x/logs/train-20261213-140000-fc-A.log": "line\n"})
    modal_app.logs(call_id="fc-A", run_dir="runs/x")
    out = capsys.readouterr().out
    assert "Modal has no output of fc-A" in out and out.endswith("line\n")
    modal_app.logs(call_id="fc-A")
    assert capsys.readouterr().out == "Modal has no output of fc-A yet.\n"


@needs_modal
def test_10_lines_must_be_at_least_one():
    import modal_app

    for lines in (0, -3):
        with pytest.raises(SystemExit, match="--lines must be 1 or more"):
            modal_app.logs(call_id="fc-A", lines=lines)


# --- review round 2: THE RULE (busy until the deadline unless seen to end) ------------------------------------


def test_r2_1_the_call_id_is_written_into_the_pending_record_before_anything_else():
    ops = FakeOps()
    said = []

    def say(text):
        ops.events.append(("say",))
        said.append(text)

    plan.start_training(ops, say, clock=lambda: 1_800_000_000.0, host="mac.local", pid=4242, **TRAIN_ARGS)
    kinds = [event[0] for event in ops.events]
    spawn = kinds.index("spawn")
    assert kinds[spawn + 1] == "fill" and kinds.index("app_url") > spawn + 1
    assert kinds.index("say", spawn) > spawn + 1                     # nothing printed between spawn and fill


def test_r2_1_an_interrupted_or_failed_spawn_keeps_the_pending_record():
    for error in (KeyboardInterrupt(), RuntimeError("spawn failed")):
        class Interrupted(FakeOps):
            def spawn(self, function, args, gpu, timeout_s, error=error):
                self.events.append(("spawn",))
                raise error

        ops = Interrupted()
        with pytest.raises(type(error)):
            _start(ops)
        assert not ops.removed and len(ops.records) == 1           # it stays: the request may have reached Modal
        record = next(iter(ops.records.values()))
        assert record["call_id"] is None and record["host"] == "mac.local" and record["pid"] == 4242


def test_r2_1_the_pending_record_is_deleted_only_before_the_spawn_request():
    class Broken(FakeOps):
        def ensure_deployed(self):
            raise RuntimeError("deploy failed")

    for ops, error in ((Broken(), RuntimeError), (FakeOps(looks=[[], [(_record("fc-RUN"),
                                                                       plan.classify_call(plan.POLL_PENDING))]]),
                                                  plan.GuardError)):
        with pytest.raises(error):
            _start(ops)
        assert len(ops.removed) == 1 and not ops.records and "spawn" not in [e[0] for e in ops.events]
    unwritable = FakeOps(pending_write_fails=True)
    with pytest.raises(plan.GuardError, match="pending record could not be written.*nothing was deployed"):
        _start(unwritable)
    assert not {"deploy", "spawn"} & {event[0] for event in unwritable.events}


def test_r2_2_a_launch_is_busy_until_its_deadline_unless_seen_to_end():
    started = 1_800_000_000.0
    record = _record("fc-A", started)
    running = plan.classify_call(plan.POLL_PENDING)
    no_answer = plan.classify_call(plan.POLL_NO_ANSWER, message="x")
    deadline = plan.launch_deadline(record)
    for state in (running, no_answer):
        found = plan.state_of_launch(record, deadline - 60, poll=lambda call_id, cancelled, state=state: state)
        assert plan.is_busy(record, found, deadline - 60)
        with pytest.raises(plan.GuardError, match=r"(?s)fc-A .*counts as running until .*cancel --call-id fc-A"):
            plan.refuse_if_running("runs/x", [(record, found)], deadline - 60)
    for ended in (plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT), plan.classify_call(plan.POLL_ERROR),
                  plan.classify_call(plan.POLL_TIMEOUT), plan.classify_call(plan.POLL_EXPIRED)):
        assert not plan.is_busy(record, ended, started + 60)
        plan.refuse_if_running("runs/x", [(record, ended)], started + 60)


def test_r3_2_the_deadline_counts_from_the_job_start_once_it_is_known():
    spawned = 1_800_000_000.0
    record = _record("fc-A", spawned)                       # timeout 936 s
    assert plan.launch_deadline(record) == spawned + 6 * 3600 + 936 + 15 * 60
    queued = {**record, "job_started_unix": spawned + 5 * 3600}  # waited 5 h for its GPU
    assert plan.launch_deadline(queued) == spawned + 5 * 3600 + 936 + 15 * 60
    state = plan.state_of_launch(queued, spawned + 5 * 3600 + 600,
                                 poll=lambda call_id, cancelled: plan.classify_call(plan.POLL_PENDING))
    assert plan.is_busy(queued, state, spawned + 5 * 3600 + 600)   # the round-2 rule called this over


def test_r2_2_a_pending_launch_without_a_call_id_is_busy_until_its_deadline():
    started = 1_800_000_000.0
    pending = plan.pending_record("pending-other-1-1", "train_job", "runs/x", started, "other", 1, 936)
    assert pending["deadline_unix"] == started + 60 * 60 + 6 * 3600 + 936 + 15 * 60  # deploy, queue, timeout, slack
    state = plan.state_of_launch(pending, started + 7000)
    assert state.state == plan.STARTING and not state.ended
    with pytest.raises(plan.GuardError, match="(?s)pending-other-1-1 .*It has no call id yet.*modal app list"):
        plan.refuse_if_running("runs/x", [(pending, state)], started + 7000)
    over = plan.state_of_launch(pending, pending["deadline_unix"])
    assert over.state == plan.OVER and over.ended
    plan.refuse_if_running("runs/x", [(pending, over)], pending["deadline_unix"])


def test_r2_2_of_two_launches_at_once_the_earlier_goes_on():
    now = 1_800_000_000.0

    def other(started):
        record = plan.pending_record("pending-other-1-1", "train_job", "runs/spawn-test/generator", started,
                                     "other", 1, 936)
        return record, plan.state_of_launch(record, now)

    ops = FakeOps(looks=[[], [other(now - 30)]])
    with pytest.raises(plan.GuardError, match="pending-other-1-1"):
        _start(ops)
    assert "spawn" not in [event[0] for event in ops.events] and ops.removed
    launched, _ = _start(FakeOps(looks=[[], [other(now + 1)]]))
    assert launched.call_id == "fc-NEW"
    with pytest.raises(plan.GuardError, match="pending-other-1-1"):  # seen before this one writes its own
        _start(FakeOps(calls=[other(now + 1)]))


def test_r2_3_launches_past_their_deadline_are_not_polled():
    record = _record("fc-A")

    def poll(call_id, cancelled):
        raise AssertionError("polled")

    started = {**record, "job_started_unix": 1_800_000_000.0 + 60}
    past = plan.launch_deadline(started) + 1
    assert plan.state_of_launch(started, past, poll=poll).state == plan.OVER
    assert plan.state_of_launch(record, plan.launch_deadline(record) + 1, TRAIN_RESULT, poll).state == plan.FINISHED
    asked = []
    plan.state_of_launch({**record, "cancelled_unix": 1.0}, plan.launch_deadline(record) - 1,
                         poll=lambda call_id, cancelled: asked.append((call_id, cancelled)) or
                         plan.classify_call(plan.POLL_PENDING))
    assert asked == [("fc-A", True)]


def test_r3_2_a_call_never_seen_to_start_is_asked_past_its_queue_allowance():
    record = _record("fc-A")
    past = plan.launch_deadline(record) + 60

    def answer(state):
        return lambda call_id, cancelled: state

    still_waiting = plan.state_of_launch(record, past, poll=answer(plan.classify_call(plan.POLL_PENDING)))
    assert not still_waiting.ended and "still waiting for its GPU after 6 h" in still_waiting.detail
    with pytest.raises(plan.GuardError, match="counts as running while Modal says it is waiting"):
        plan.refuse_if_running("runs/x", [(record, still_waiting)], past)
    no_answer = plan.state_of_launch(record, past, poll=answer(plan.classify_call(plan.POLL_NO_ANSWER)))
    assert no_answer.state == plan.OVER and no_answer.ended
    ended = plan.state_of_launch(record, past, poll=answer(plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT)))
    assert ended.state == plan.FINISHED


@needs_modal
def test_r2_3_the_run_polls_only_launches_before_their_deadline(monkeypatch):
    import modal_app

    now = 1_800_000_000.0
    files = {
        "runs/x/modal-calls/fc-OLD.json": _record("fc-OLD", now - 8 * 3600),     # never started, past 6 h
        "runs/x/modal-calls/fc-RAN.json": _record("fc-RAN", now - 3 * 3600),
        "runs/x/modal-calls/fc-RAN.started.json": {"call_id": "fc-RAN", "started_unix": now - 3 * 3600 + 60},
        "runs/x/modal-calls/fc-NEW.json": _record("fc-NEW", now - 60),
        "runs/x/modal-calls/fc-DONE.json": _record("fc-DONE", now - 120),
        "runs/x/modal-calls/fc-DONE.result.json": TRAIN_RESULT,
        "runs/x/modal-calls/pending-a-1-1.json": plan.pending_record("pending-a-1-1", "train_job", "runs/x",
                                                                     now - 30, "a", 1, 936),
        "runs/x/modal-calls/pending-c-1-1.json": {**plan.pending_record("pending-c-1-1", "train_job", "runs/x",
                                                                        now - 20, "c", 1, 936), "call_id": "fc-C"},
        "runs/x/modal-calls/fc-BROKEN.json": "{not json",
    }
    monkeypatch.setattr(modal_app, "_volume_files", lambda path, volume=None: [
        types.SimpleNamespace(path=name) for name in files if name.startswith(path + "/")])
    monkeypatch.setattr(modal_app, "_volume_text", lambda path, volume=None: files[path] if isinstance(
        files[path], str) else json.dumps(files[path]))
    polled = []
    monkeypatch.setattr(modal_app, "_poll", lambda call_id, cancelled=False: polled.append(call_id) or
                        plan.classify_call(plan.POLL_NO_ANSWER, message="NotFoundError: x"))
    found = {call_id: state.state for _, call_id, state in modal_app._calls("runs/x", now)}
    assert found == {"fc-OLD": plan.OVER, "fc-RAN": plan.OVER, "fc-NEW": plan.UNKNOWN, "fc-DONE": plan.FINISHED,
                     "fc-C": plan.UNKNOWN, "pending-a-1-1": plan.STARTING, "fc-BROKEN": plan.OVER}
    assert sorted(polled) == ["fc-BROKEN", "fc-C", "fc-NEW", "fc-OLD"]   # fc-RAN started 3 h ago: its timeout is over


@needs_modal
def test_r2_4_what_an_exception_from_get_says(monkeypatch):
    from grpclib.exceptions import StreamTerminatedError
    from modal import exception as errors
    from modal._utils.grpc_utils import RetryTimeoutError

    import modal_app

    job_timeout = TimeoutError()
    job_timeout.__line_cache__ = {}
    cases = [
        (TimeoutError(), plan.POLL_PENDING),                 # the client's own "not ready yet"
        (_remote(TimeoutError("the job's own")), plan.POLL_ERROR),  # a job's TimeoutError, rebuilt from its pickle
        (job_timeout, plan.POLL_ERROR),
        (TimeoutError("a timeout of this client"), plan.POLL_NO_ANSWER),
        (errors.FunctionTimeoutError("t"), plan.POLL_TIMEOUT), (errors.OutputExpiredError("e"), plan.POLL_EXPIRED),
        (errors.ServiceError("unavailable"), plan.POLL_NO_ANSWER), (errors.NotFoundError("no fc"), plan.POLL_NO_ANSWER),
        (errors.AuthError("token"), plan.POLL_NO_ANSWER), (errors.ConnectionError("x"), plan.POLL_NO_ANSWER),
        (OSError("network down"), plan.POLL_NO_ANSWER), (_remote(OSError("disk full")), plan.POLL_ERROR),
        (errors.RemoteError("boom"), plan.POLL_ERROR), (errors.InternalFailure("x"), plan.POLL_ERROR),
        (errors.ExecutionError("cannot rebuild"), plan.POLL_ERROR),
        (_remote(ValueError("bad config")), plan.POLL_ERROR), (ValueError("local"), plan.POLL_NO_ANSWER),
        (StreamTerminatedError("closed"), plan.POLL_NO_ANSWER),
        (AttributeError("'NoneType' object has no attribute 'send'"), plan.POLL_NO_ANSWER),
        (RetryTimeoutError("retries"), plan.POLL_NO_ANSWER), (errors.DeserializationError("x"), plan.POLL_NO_ANSWER),
        (errors.InputCancellation("cancelled"), plan.POLL_ERROR),
    ]
    for error, kind in cases:
        assert modal_app._poll_kind(error) == kind, error
    for error, state in ((errors.InputCancellation("c"), plan.CANCELLED), (_remote(ValueError("x")), plan.FAILED),
                         (StreamTerminatedError("closed"), plan.UNKNOWN),
                         (TimeoutError(), plan.RUNNING), (errors.NotFoundError("x"), plan.UNKNOWN)):
        _with_call(monkeypatch, FakeCall(error))
        assert modal_app._poll("fc-A").state == state, error
    _with_call(monkeypatch, FakeCall(errors.RemoteError("x")))
    assert modal_app._poll("fc-A", cancel_requested=True).state == plan.CANCELLED


def test_r2_5_evaluations_write_their_own_log_and_may_run_beside_training():
    command = plan.evaluate_command("py", "configs/g.yaml", [], None, None)
    assert command[command.index("--eval-log") + 1] == plan.EVAL_LOG == "evals.jsonl"
    training = (_record("fc-T"), plan.classify_call(plan.POLL_PENDING))
    plan.refuse_if_running("runs/x", [training], 1_800_000_000.0 + 60, functions=("evaluate_job",))
    evaluation = ({**_record("fc-E"), "function": "evaluate_job"}, plan.classify_call(plan.POLL_PENDING))
    with pytest.raises(plan.GuardError, match="fc-E"):
        plan.refuse_if_running("runs/x", [training, evaluation], 1_800_000_000.0 + 60, functions=("evaluate_job",))


@needs_modal
def test_r2_5_an_evaluation_job_leaves_its_result(tmp_path):
    import modal_app

    run_dir = str(tmp_path / "runs" / "x")
    modal_app._write_result(run_dir, "fc-E", {"exit_code": 0, "result": {"step": 20}})
    stored = json.loads((tmp_path / "runs/x/modal-calls/fc-E.result.json").read_text())
    assert plan.describe_result(stored).state == plan.FINISHED
    source = (REPO_ROOT / "cloud" / "modal_app.py").read_text()
    body = source[source.index("def evaluate_job("):source.index("def _json_or_none(")]
    assert "_write_result(run_dir, modal.current_function_call_id()" in body


def test_r2_6_modal_training_keeps_its_milestone_checkpoints():
    command = plan.train_command("py", "generator", "configs/g.yaml", [], None, False, 1.0)
    assert "checkpoint.keep_milestones=true" in command
    assert not [item for item in command if item.startswith(("checkpoint.every_steps", "checkpoint.keep="))]
    with pytest.raises(plan.GuardError, match="keep every milestone checkpoint"):
        plan.check_train_overrides(["checkpoint.keep_milestones=false"])


@needs_modal
def test_r2_7_cancel_notes_the_cancel_in_the_pending_record_when_the_call_record_is_broken(monkeypatch, capsys):
    import modal_app

    pending = {**plan.pending_record("pending-a-1-1", "train_job", "runs/x", 1.0, "a", 1, 936), "call_id": "fc-A"}
    files = {"runs/x/modal-calls/fc-A.json": "{broken", "runs/x/modal-calls/pending-a-1-1.json": json.dumps(pending)}
    _volume(monkeypatch, modal_app, files)
    written = {}
    monkeypatch.setattr(modal_app, "_put_text", lambda path, text, volume=None: written.update({path: text}))
    monkeypatch.setattr(modal_app, "_poll", lambda call_id, cancelled=False: plan.classify_call(plan.POLL_PENDING))
    monkeypatch.setattr(modal_app, "_newest_step", lambda run_dir: 5)
    call = _with_call(monkeypatch, FakeCall())
    modal_app.cancel(call_id="fc-A", run_dir="runs/x")
    assert call.cancelled is True
    saved = json.loads(written["runs/x/modal-calls/pending-a-1-1.json"])
    assert saved["call_id"] == "fc-A" and "cancelled_unix" in saved
    monkeypatch.setattr(modal_app, "_poll", lambda call_id, cancelled=False: plan.classify_call(
        plan.POLL_NO_ANSWER, message="ServiceError: down"))
    call.cancelled = None
    modal_app.cancel(call_id="fc-A")
    assert call.cancelled is True and "Sending the cancel anyway" in capsys.readouterr().out
    monkeypatch.setattr(modal_app, "_poll", lambda call_id, cancelled=False: plan.classify_call(
        plan.POLL_RETURNED, TRAIN_RESULT))
    call.cancelled = None
    modal_app.cancel(call_id="fc-A")
    assert call.cancelled is None and "nothing to cancel" in capsys.readouterr().out


@needs_modal
def test_r2_8_the_override_flag_and_the_staleness_rule_are_gone():
    import modal_app

    with pytest.raises(SystemExit):
        modal_app._parser().parse_args(["train", "--stage", "generator", "--config", "c.yaml",
                                        "--assume-not-running"])
    for path in ("cloud/modal_app.py", "cloud/modal_plan.py", "README.md", "docs/dev-notes.md"):
        text = (REPO_ROOT / path).read_text()
        for word in ("assume-not-running", "assume_not_running", "STALE", "PENDING_STALE", "doubtful",
                     "POLL_UNREADABLE"):
            assert word not in text, (path, word)


# --- review round 3 -------------------------------------------------------------------------------------------


@needs_modal
def test_r3_2_a_job_records_its_container_start_and_commits_it_first(tmp_path, monkeypatch):
    import modal_app

    commits = []
    monkeypatch.setattr(modal_app, "_commit", lambda reason: commits.append(reason))
    run_dir = str(tmp_path / "runs" / "x")
    modal_app._mark_started(run_dir, "fc-A", 1_800_000_123.5)
    stored = json.loads((tmp_path / "runs/x/modal-calls/fc-A.started.json").read_text())
    assert stored == {"call_id": "fc-A", "started_unix": 1_800_000_123.5} and commits == ["job started"]
    assert plan.started_path("runs/x", "fc-A") == "runs/x/modal-calls/fc-A.started.json"
    assert plan.record_call_ids(["runs/x/modal-calls/fc-A.started.json"]) == []
    source = (REPO_ROOT / "cloud" / "modal_app.py").read_text()
    for job in ("def train_job(", "def evaluate_job("):
        body = source[source.index(job):]
        assert body.index("_mark_started(") < body.index("_run(")   # before the work starts


def test_r3_4_an_evaluation_beside_training_scores_a_milestone():
    steps = [1000, 2000, 2350, 2400]
    assert plan.pick_evaluation_step(steps, None, set(), milestone_every=1000) == 2000
    assert plan.pick_evaluation_step(steps, 1000, set(), milestone_every=1000) == 1000
    with pytest.raises(plan.GuardError, match="Update 2400 is a timed checkpoint.*milestone.*1000, 2000"):
        plan.pick_evaluation_step(steps, 2400, set(), milestone_every=1000)
    with pytest.raises(plan.GuardError, match="no milestone checkpoint"):
        plan.pick_evaluation_step([350, 400], None, set(), milestone_every=1000)
    assert plan.pick_evaluation_step(steps, None, set()) == 2400          # no training running: the newest


def test_r3_6_the_estimate_shows_the_storage_the_milestones_take():
    est = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=8, checkpoint_minutes=5,
                        milestone_every=1000, checkpoint_keep=2)
    assert est.milestones == 10 and est.storage_gb == pytest.approx(12 * 1.07)
    text = plan.format_estimate(est, 64, True)
    assert "Storage:           10 new milestone checkpoint(s) (every 1000 updates, all kept) plus the newest 2" in text
    assert "about 12.8 GB on ncm-runs, about $1.08 a month until removed" in text
    resumed = plan.estimate("H100", "tokenizer", 6500, 30000, 4096, max_hours=24, milestone_every=1000)
    assert resumed.milestones == 24
    source = (REPO_ROOT / "cloud" / "modal_plan.py").read_text()
    assert "storage stays bounded" not in source


def test_r3_7_a_duplicate_names_the_file_that_has_it():
    evaluated = plan.evaluated_files({"metrics.jsonl": '{"event": "eval", "step": 10}',
                                      "evals.jsonl": '{"event": "eval", "step": 20}\n{"event": "eval", "step": 10}'})
    assert evaluated == {10: "metrics.jsonl", 20: "evals.jsonl"}
    with pytest.raises(plan.GuardError, match="Update 20 already has an eval record in the run's evals.jsonl"):
        plan.pick_evaluation_step([10, 20], 20, evaluated)
    with pytest.raises(plan.GuardError, match="in the run's metrics.jsonl"):
        plan.pick_evaluation_step([10, 20], 10, evaluated)


def test_r3_8_cancel_by_run_prefers_the_training_call_and_refuses_when_unclear():
    now = 1_800_000_000.0 + 60
    busy = plan.classify_call(plan.POLL_PENDING)
    ended = plan.classify_call(plan.POLL_RETURNED, TRAIN_RESULT)
    train = _record("fc-T")
    evaluation = {**_record("fc-E", 1_800_000_030.0), "function": "evaluate_job"}
    assert plan.pick_call_to_cancel("runs/x", [(evaluation, "fc-E", busy), (train, "fc-T", busy)], now) == "fc-T"
    assert plan.pick_call_to_cancel("runs/x", [(evaluation, "fc-E", busy), (train, "fc-T", ended)], now) == "fc-E"
    second = {**_record("fc-E2", 1_800_000_040.0), "function": "evaluate_job"}
    with pytest.raises(plan.GuardError, match="(?s)More than one call.*fc-E .*fc-E2"):
        plan.pick_call_to_cancel("runs/x", [(evaluation, "fc-E", busy), (second, "fc-E2", busy)], now)
    with pytest.raises(plan.GuardError, match="(?s)More than one.*fc-T2.*fc-T"):
        plan.pick_call_to_cancel("runs/x", [(_record("fc-T2", 1_800_000_050.0), "fc-T2", busy), (train, "fc-T", busy)],
                                 now)
    with pytest.raises(plan.GuardError, match="No running recorded call"):
        plan.pick_call_to_cancel("runs/x", [(train, "fc-T", ended)], now)


def test_r3_9_a_failed_training_call_still_gets_the_continue_command():
    command = "uv run --group cloud python cloud/modal_app.py train --stage generator --yes"
    failed = plan.classify_call(plan.POLL_ERROR, message="RemoteError: stopped from the dashboard")
    text = plan.status_report("runs/x", [(_record(continue_command=command), "fc-A", failed)], 40,
                              1_800_000_000.0 + 600)
    assert "The training call failed; read its log first" in text and text.endswith("\n  " + command)


def test_r3_5_the_dev_notes_say_launches_come_from_one_checkout():
    assert "one checkout at a time" in " ".join((REPO_ROOT / "docs" / "dev-notes.md").read_text().split())


# --- generator weight EMA (train.ema) ---------------------------------------------------------------------


def test_the_export_command_passes_the_weights_choice_on():
    assert plan.export_command("py", "artifacts/x", "", "runs/g", False) == [
        "py", "-m", "ncm_train.cli", "export", "--out", "artifacts/x", "--generator-run", "runs/g"]
    assert plan.export_command("py", "artifacts/x", "runs/t", "runs/g", True, "raw") == [
        "py", "-m", "ncm_train.cli", "export", "--out", "artifacts/x", "--tokenizer-run", "runs/t",
        "--generator-run", "runs/g", "--weights", "raw", "--overwrite-tokenizer"]
    assert plan.export_command("py", "artifacts/x", generator_run="runs/g", weights="ema")[-2:] == ["--weights", "ema"]
    assert "--weights" not in plan.export_command("py", "artifacts/x", "runs/t", "", False, "")
    with pytest.raises(plan.GuardError, match="--weights must be raw or ema, got 'best'"):
        plan.export_command("py", "artifacts/x", "", "runs/g", False, "best")
    with pytest.raises(plan.GuardError, match="--weights chooses the weights of a generator run"):
        plan.export_command("py", "artifacts/x", "runs/t", "", False, "raw")


def test_the_export_command_is_one_ncm_train_export_accepts(tmp_path):
    """Every option the job's command uses exists in `ncm-train export`, --weights with both values."""
    from ncm_train.cli import build_parser

    for weights in ("raw", "ema", ""):
        command = plan.export_command("py", "artifacts/x", "runs/t", "runs/g", True, weights)
        parsed = build_parser().parse_args(command[3:])
        assert parsed.command == "export" and parsed.weights == (weights or None)
        assert (parsed.out, parsed.tokenizer_run, parsed.generator_run, parsed.overwrite_tokenizer) == \
            ("artifacts/x", "runs/t", "runs/g", True)


def test_a_config_with_a_weight_ema_is_recognised():
    on = OmegaConf.create({"train": {"ema": {"enabled": True, "decay": 0.999}}})
    off = OmegaConf.create({"train": {"ema": {"enabled": False}}})
    assert plan.weight_ema_enabled(on) is True and plan.weight_ema_enabled(off) is False
    # a tokenizer config, or one from before the option: no block, no EMA
    assert plan.weight_ema_enabled(OmegaConf.create({"train": {"max_steps": 5}})) is False
    assert plan.weight_ema_enabled(OmegaConf.create({"stage": "tokenizer"})) is False
    assert plan.weight_ema_enabled(FakeOps().loaded) is False
    for name, expected in (("generator.yaml", False), ("generator_ablation.yaml", False)):
        shipped = OmegaConf.load(REPO_ROOT / "configs" / "tinystories" / name)
        assert plan.weight_ema_enabled(shipped) is expected
        shipped.train.ema.enabled = True
        assert plan.weight_ema_enabled(shipped) is True


def test_an_evaluation_of_a_run_with_a_weight_ema_is_priced_as_two_passes():
    plain = plan.estimate_evaluation("H100", "generator", 10000, 2048, max_hours=0.5)
    both = plan.estimate_evaluation("H100", "generator", 10000, 2048, max_hours=0.5, weight_ema=True)
    one_pass = 2048 / (3 * 433) / 3600
    assert (plain.passes, both.passes) == (1, 2) and plan.EMA_EVALUATION_PASSES == 2
    assert plain.hours == pytest.approx(one_pass + 5 / 60)
    assert both.hours == pytest.approx(2 * one_pass + 5 / 60)  # the start-up once, the windows twice
    assert both.expected_cost == pytest.approx(both.hours * plan.hourly_rate("H100"))
    assert both.expected_cost > plain.expected_cost
    text = plan.format_evaluation_estimate(both)
    assert "2,048 windows, 2 passes (train.ema.enabled: the raw and the averaged weights" in text
    assert f"expected {both.hours:.2f} h" in text
    # priced as one pass, the job still follows the checkpoint: the two-pass figure stands next to it
    plain_text = plan.format_evaluation_estimate(plain)
    assert "passes" not in plain_text and f"expected {plain.hours:.2f} h" in plain_text
    assert (f"With a weight EMA: a checkpoint that holds one is scored twice (raw and EMA weights), whatever the "
            f"config says: expected {both.hours:.2f} h, ${both.expected_cost:.2f}; set --max-hours for that") \
        in plain_text
    lines = plain_text.splitlines()
    assert lines[-2].startswith("With a weight EMA:") and lines[-1].startswith("Maximum:")
    assert lines[-3].startswith("This job:")
    assert "With a weight EMA" not in text, "already priced as two passes"
    # the figure is capped at the max hours like the job's own; a tokenizer has no weight EMA: no such line
    long_one = plan.estimate_evaluation("T4", "generator", 5, 0, max_hours=0.05)
    assert f"${0.05 * plan.hourly_rate('T4'):.2f}; set --max-hours" in plan.format_evaluation_estimate(long_one)
    tokenizer = plan.estimate_evaluation("H100", "tokenizer", 30000, 2048, max_hours=0.5)
    assert "With a weight EMA" not in plan.format_evaluation_estimate(tokenizer)
    assert "With a weight EMA" in plan.format_evaluation_estimate(plain, max_hours_given=False)
    everything = plan.estimate_evaluation("T4", "generator", 5, 0, max_hours=24, weight_ema=True)
    assert everything.hours == pytest.approx(2 * plan.ALL_VALIDATION_WINDOWS / (3 * 19) / 3600 + 5 / 60)
    # training with evaluations (not what Modal jobs do, but the estimate knows it): each one twice
    once = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=24, eval_every=1000, eval_windows=2048)
    twice = plan.estimate("H100", "generator", 0, 10000, 1024, max_hours=24, eval_every=1000, eval_windows=2048,
                          weight_ema=True)
    assert twice.total_hours - once.total_hours == pytest.approx(10 * one_pass)


def test_a_run_with_a_weight_ema_is_estimated_with_its_larger_checkpoints():
    assert plan.CHECKPOINT_GB["generator"] == 1.07 and plan.CHECKPOINT_GB_WITH_EMA["generator"] == 1.42
    assert plan.checkpoint_gb("generator") == 1.07 and plan.checkpoint_gb("generator", True) == 1.42
    assert plan.checkpoint_gb("tokenizer", True) == plan.checkpoint_gb("tokenizer") == 0.36  # it has no weight EMA
    assert plan.save_seconds("generator") == 7 and plan.save_seconds("tokenizer", True) == 7
    assert plan.save_seconds("generator", True) == pytest.approx(7 * 1.42 / 1.07)

    options = {"max_hours": 8, "checkpoint_minutes": 5, "milestone_every": 1000, "checkpoint_keep": 2}
    plain = plan.estimate("H100", "generator", 0, 10000, 1024, **options)
    averaged = plan.estimate("H100", "generator", 0, 10000, 1024, **options, weight_ema=True)
    assert plain.weight_ema is False and averaged.weight_ema is True
    assert plain.storage_gb == pytest.approx(12 * 1.07) and averaged.storage_gb == pytest.approx(12 * 1.42)
    saves = int(10000 * 1024 / 433 // 300) + 1
    assert plain.save_hours == pytest.approx(saves * 7 / 3600)
    assert averaged.save_hours == pytest.approx(saves * 7 * 1.42 / 1.07 / 3600)
    assert averaged.total_hours - plain.total_hours == pytest.approx(averaged.save_hours - plain.save_hours)
    assert averaged.expected_cost > plain.expected_cost
    text, plain_text = plan.format_estimate(averaged, 64, True), plan.format_estimate(plain, 64, True)
    assert "~9.29 s each with the volume commit" in text and "~7 s each with the volume commit" in plain_text
    assert "about 17.0 GB on ncm-runs" in text and "about 12.8 GB on ncm-runs" in plain_text
    assert "Weight EMA:        train.ema.enabled: 1.42 GB per checkpoint instead of 1.07" in text
    assert "not measured" in text and "Weight EMA" not in plain_text
    assert text.index("Storage:") < text.index("Weight EMA:") < text.index("This job:")


def test_the_training_launch_reads_the_weight_ema_from_the_loaded_config():
    plain_ops, ema_ops = FakeOps(), FakeOps()
    ema_ops.loaded.train.ema = {"enabled": True, "decay": 0.999, "warmup": True, "device": "cpu"}
    (_, plain), (launched, averaged) = _start(plain_ops), _start(ema_ops)
    assert launched.call_id == "fc-NEW"
    assert "Weight EMA:        train.ema.enabled: 1.42 GB per checkpoint" in averaged and "Weight EMA" not in plain
    assert "about 5.7 GB on ncm-runs" in averaged and "about 4.3 GB on ncm-runs" in plain  # 2 milestones + keep 2
    assert "~9.29 s each" in averaged and "~7 s each" in plain
    off_ops = FakeOps()
    off_ops.loaded.train.ema = {"enabled": False, "decay": 0.999, "warmup": True, "device": "cpu"}
    assert "Weight EMA" not in _start(off_ops)[1]


@needs_modal
def test_the_modal_export_takes_weights_and_refuses_a_wrong_choice_before_anything_starts(monkeypatch, capsys):
    import modal_app

    launched = []
    monkeypatch.setattr(plan, "launch", lambda ops, say, function, args, **options: launched.append(
        (function, args, options)))
    parser = modal_app._parser()
    given = vars(parser.parse_args(["export", "--out", "artifacts/x", "--generator-run", "runs/g", "--weights",
                                    "raw"]))
    assert given["weights"] == "raw" and given["function"] is modal_app.export
    assert vars(parser.parse_args(["export", "--out", "artifacts/x", "--generator-run", "runs/g"]))["weights"] == ""
    with pytest.raises(SystemExit):
        parser.parse_args(["export", "--out", "artifacts/x", "--generator-run", "runs/g", "--weights", "best"])

    modal_app.main(["export", "--out", "artifacts/x", "--generator-run", "runs/g", "--weights", "raw"])
    modal_app.export(out="artifacts/y", generator_run="runs/g", weights="ema")
    modal_app.export(out="artifacts/z", tokenizer_run="runs/t", generator_run="runs/g")
    assert [(function, args) for function, args, _ in launched] == [
        ("export_job", ["artifacts/x", "", "runs/g", False, "raw"]),
        ("export_job", ["artifacts/y", "", "runs/g", False, "ema"]),
        ("export_job", ["artifacts/z", "runs/t", "runs/g", False, ""])]
    assert all(options["gpu"] is None and options["max_hours"] is None for _, _, options in launched)
    # the arguments a job receives make the command it runs
    assert plan.export_command("py", *launched[0][1])[-2:] == ["--weights", "raw"]
    assert "--weights" not in plan.export_command("py", *launched[2][1])
    del launched[:]
    with pytest.raises(SystemExit, match="--weights chooses the weights of a generator run"):
        modal_app.export(out="artifacts/x", tokenizer_run="runs/t", weights="raw")
    with pytest.raises(SystemExit, match="--weights must be raw or ema"):
        modal_app.export(out="artifacts/x", generator_run="runs/g", weights="best")
    assert launched == [], "refused before the launch: nothing deployed, nothing spawned"
    # the job builds its command with plan.export_command from the same five arguments, weights last and optional
    source = (REPO_ROOT / "cloud" / "modal_app.py").read_text()
    job = source[source.index("def export_job("):source.index("def evaluate_job(")]
    assert job.startswith("def export_job(out: str, tokenizer_run: str, generator_run: str, "
                          "overwrite_tokenizer: bool,\n               weights: str = \"\") -> int:")
    assert "plan.export_command(sys.executable, out, tokenizer_run, generator_run, overwrite_tokenizer, weights)" \
        in job


@needs_modal
def test_the_modal_evaluation_is_priced_from_the_configs_weight_ema(monkeypatch, capsys):
    import modal_app

    launched = []
    monkeypatch.setattr(plan, "launch", lambda ops, say, function, args, **options: launched.append(
        (function, args, options)))
    monkeypatch.setattr(modal_app, "_volume_files", lambda path, volume=None: [
        types.SimpleNamespace(path="runs/tinystories/generator/checkpoints/step_00010000.pt")])
    monkeypatch.setattr(modal_app, "_volume_text", lambda path, volume=None: "")
    monkeypatch.setattr(modal_app, "_calls", lambda target, now=None: [])
    arguments = {"config": "configs/tinystories/generator.yaml", "gpu": "H100", "max_hours": 0.25, "yes": True}
    modal_app.evaluate(**arguments)
    plain = capsys.readouterr().out
    modal_app.evaluate(**arguments, overrides="train.ema.enabled=true")
    averaged = capsys.readouterr().out
    one_pass = 2048 / (3 * 433) / 3600
    assert "2,048 windows\n" in plain and f"expected {one_pass + 5 / 60:.2f} h" in plain
    assert f"scored twice (raw and EMA weights), whatever the config says: expected {2 * one_pass + 5 / 60:.2f} h" \
        in plain and "With a weight EMA" not in averaged
    assert "2,048 windows, 2 passes (train.ema.enabled" in averaged
    rate = plan.hourly_rate("H100")
    assert f"${(one_pass + 5 / 60) * rate:.2f}" in plain and f"${(2 * one_pass + 5 / 60) * rate:.2f}" in averaged
    assert [(function, args[1], args[3]) for function, args, _ in launched] == [
        ("evaluate_job", [], 10000), ("evaluate_job", ["train.ema.enabled=true"], 10000)]
