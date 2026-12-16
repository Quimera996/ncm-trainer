import os
import shutil
import subprocess
import sys

import pytest
from omegaconf import OmegaConf

import ncm_train.upstream as upstream
from conftest import generator_config, tokenizer_config
from ncm_train.config import finalize_config
from ncm_train.tokenizer_trainer import TokenizerTrainer

DRIVER = """
import sys
from pathlib import Path
import ncm_train.upstream as upstream
import os
work = Path(sys.argv[1])
upstream.PACKAGE_DEFAULT = work / "no-such-checkout"  # neither default location holds a checkout:
os.chdir(work)                                         # only upstream.path in the config points to one
from ncm_train.cli import main
main(["tokenizer", "--config", str(work / "tokenizer.yaml")])
main(["export", "--out", str(work / "export"), "--tokenizer-run", str(work / "tok")])
main(["generator", "--config", str(work / "generator.yaml")])
main(["generator", "--config", str(work / "generator.yaml"), "--resume"])
main(["export", "--out", str(work / "export"), "--generator-run", str(work / "gen")])
main(["check", "--checkpoint-dir", str(work / "export"), "--config", str(work / "tokenizer.yaml"),
      "--device", "cpu", "--max-windows", "16", "--generator-windows", "16"])
import models.quant
print("UPSTREAM_USED", models.quant.__file__)
"""


@pytest.fixture(scope="module")
def other_checkout(upstream_root, tmp_path_factory):
    """A second copy of the upstream sources, somewhere that is neither vendor/ncm nor $NCM_UPSTREAM."""
    target = tmp_path_factory.mktemp("elsewhere") / "vendor" / "ncm"
    shutil.copytree(upstream_root, target, ignore=shutil.ignore_patterns(
        ".git", ".venv", "artifacts", "assets", "__pycache__"))
    return target


@pytest.fixture()
def nowhere(monkeypatch, tmp_path):
    """No env var, and neither default location holds a checkout."""
    monkeypatch.delenv(upstream.ENV_VAR, raising=False)
    monkeypatch.setattr(upstream, "PACKAGE_DEFAULT", tmp_path / "package" / "vendor" / "ncm")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_call_without_a_path_returns_the_active_checkout(upstream_root, other_checkout, nowhere):
    assert upstream.use_upstream() == upstream_root        # not resolved again, so no fallback
    assert upstream.use_upstream(None) == upstream_root
    assert upstream.use_upstream(str(upstream_root)) == upstream_root
    with pytest.raises(RuntimeError, match="cannot switch"):
        upstream.use_upstream(str(other_checkout))


def test_default_locations_are_beside_the_package_and_in_the_working_directory(other_checkout, nowhere, monkeypatch):
    with pytest.raises(FileNotFoundError) as error:
        upstream.resolve_upstream()
    assert str(nowhere / "package" / "vendor" / "ncm") in str(error.value), "beside the package"
    assert str(nowhere.resolve() / "vendor" / "ncm") in str(error.value), "in the working directory"
    assert "scripts/setup.sh" in str(error.value)
    monkeypatch.chdir(other_checkout.parent.parent)  # a working directory that holds vendor/ncm
    assert upstream.resolve_upstream() == other_checkout.resolve()


def test_a_relative_upstream_path_is_taken_from_the_working_directory(other_checkout, nowhere, monkeypatch):
    monkeypatch.chdir(other_checkout.parent)
    assert upstream.resolve_upstream("ncm") == other_checkout.resolve()
    with pytest.raises(FileNotFoundError, match="from upstream.path"):
        upstream.resolve_upstream("not-here")


def test_env_var_and_config_path_must_not_disagree(upstream_root, other_checkout, nowhere, monkeypatch):
    monkeypatch.setenv(upstream.ENV_VAR, str(other_checkout))
    assert upstream.resolve_upstream() == other_checkout.resolve()
    assert upstream.resolve_upstream(str(other_checkout)) == other_checkout.resolve()
    with pytest.raises(ValueError, match=r"\$NCM_UPSTREAM .* and upstream.path .* point to different checkouts"):
        upstream.resolve_upstream(str(upstream_root))
    with pytest.raises(ValueError, match="different checkouts"):
        TokenizerTrainer(tokenizer_config_with_upstream(nowhere, str(upstream_root)))


def tokenizer_config_with_upstream(run_dir, path):
    config = finalize_config({
        "stage": "tokenizer", "task": "tiny", "run_dir": str(run_dir / "run"), "upstream": {"path": path},
        "data": {"train_bin": "x.bin", "valid_bin": "y.bin", "eos_token_id": 0, "pad_token_id": 1},
        "pre_tokenizer": {}, "vqvae": {},
        "train": {"max_steps": 1, "global_batch_size": 1, "batch_size": 1,
                  "lr": {"peak": 1e-3, "floor": 1e-4, "warmup_steps": 1}, "optimizer": {"weight_decay": 0.0}},
    })
    return config  # the trainer stops at the upstream check, before any data file is opened


def git(*arguments, cwd):
    return subprocess.run(["git", *arguments], cwd=cwd, capture_output=True, text=True, timeout=120)


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@needs_git
def test_commit_is_reported_only_for_the_top_of_a_checkout(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    assert git("init", "--quiet", cwd=repo).returncode == 0
    commit = git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "--quiet", "--allow-empty",
                 "-m", "x", cwd=repo)
    assert commit.returncode == 0, commit.stderr
    head = git("rev-parse", "HEAD", cwd=repo).stdout.strip()
    assert upstream.commit_of(repo) == head
    inner = repo / "third_party" / "ncm"  # a plain copy inside another repository
    inner.mkdir(parents=True)
    assert upstream.commit_of(inner) is None, "the enclosing repository's commit says nothing about the copy"
    assert upstream.commit_of(tmp_path / "missing") is None


@needs_git
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
def test_setup_script_checks_the_working_tree_not_only_the_commit(upstream_root, tmp_path):
    if git("cat-file", "-e", upstream.PINNED_COMMIT + "^{commit}", cwd=upstream_root).returncode != 0 or \
            upstream.commit_of(upstream_root) is None:
        pytest.skip("the upstream checkout in use is not a git checkout holding the pinned commit")
    target = tmp_path / "vendor" / "ncm"
    environment = {**os.environ, "NCM_UPSTREAM_SOURCE": str(upstream_root), "NCM_UPSTREAM_TARGET": str(target)}

    def setup():
        return subprocess.run(["bash", str(upstream.REPO_ROOT / "scripts" / "setup.sh")], env=environment,
                              capture_output=True, text=True, timeout=300)

    first = setup()
    assert first.returncode == 0, first.stderr
    assert (target / "models" / "quant.py").is_file() and upstream.commit_of(target) == upstream.PINNED_COMMIT
    assert "already at" in setup().stdout
    shutil.rmtree(target / "models")  # HEAD still is the pinned commit, the files are gone
    repaired = setup()
    assert repaired.returncode == 0, repaired.stderr
    assert "files are missing" in repaired.stdout and (target / "models" / "quant.py").is_file()


def test_upstream_path_from_the_config_serves_training_export_and_check(dataset, other_checkout, tmp_path):
    """`upstream.path` in the config is the only pointer to upstream: no env var, no vendor/ncm."""
    tokenizer = tokenizer_config(dataset, tmp_path / "tok")
    tokenizer.upstream.path = str(other_checkout)
    OmegaConf.save(tokenizer, tmp_path / "tokenizer.yaml")
    generator = generator_config(dataset, tmp_path / "gen", tmp_path / "export" / "tokenizer.pt")
    generator.upstream.path = str(other_checkout)
    OmegaConf.save(generator, tmp_path / "generator.yaml")
    environment = {k: v for k, v in os.environ.items() if k != upstream.ENV_VAR}
    result = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path)], env=environment,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    used = [line.split(" ", 1)[1] for line in result.stdout.splitlines() if line.startswith("UPSTREAM_USED")]
    assert used == [str(other_checkout.resolve() / "models" / "quant.py")]
    assert "GENERATOR (16 windows" in result.stdout
    assert (tmp_path / "export" / "generator.pt").is_file()


def test_export_finds_upstream_the_normal_way_and_falls_back_to_the_recorded_checkout(
        upstream_root, nowhere, monkeypatch, capsys):
    from ncm_train.export import _activate_upstream

    monkeypatch.setattr(upstream, "_active_root", None)  # as in a fresh `ncm-train export` process
    recorded = {"root": str(upstream_root), "commit": upstream.commit_of(upstream_root)}
    with pytest.raises(FileNotFoundError, match="scripts/setup.sh"):
        _activate_upstream({"config": {}}, "the run")
    _activate_upstream({"config": {}, "upstream": recorded}, "the run")  # nothing else points to upstream
    assert upstream._active_root == upstream_root
    assert "[upstream] warning" not in capsys.readouterr().out
    if recorded["commit"] is not None:
        _activate_upstream({"config": {}, "upstream": {"root": "/gone", "commit": "0" * 40}}, "the tokenizer run x")
        assert "the tokenizer run x was trained with upstream at " + "0" * 40 in capsys.readouterr().out


@needs_git
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
def test_setup_script_recovers_from_a_first_source_without_the_pinned_commit(upstream_root, tmp_path):
    if git("cat-file", "-e", upstream.PINNED_COMMIT + "^{commit}", cwd=upstream_root).returncode != 0 or \
            upstream.commit_of(upstream_root) is None:
        pytest.skip("the upstream checkout in use is not a git checkout holding the pinned commit")
    wrong = tmp_path / "wrong_source"
    wrong.mkdir()
    assert git("init", "--quiet", cwd=wrong).returncode == 0
    assert git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "--quiet", "--allow-empty",
               "-m", "another project", cwd=wrong).returncode == 0
    target = tmp_path / "vendor" / "ncm"

    def setup(source):
        environment = {**os.environ, "NCM_UPSTREAM_SOURCE": str(source), "NCM_UPSTREAM_TARGET": str(target)}
        return subprocess.run(["bash", str(upstream.REPO_ROOT / "scripts" / "setup.sh")], env=environment,
                              capture_output=True, text=True, timeout=300)

    first = setup(wrong)
    assert first.returncode == 1 and "does not hold the pinned commit" in first.stderr
    assert "delete" in first.stderr and (target / ".git").is_dir(), "the failed clone is still there"
    again = setup(wrong)
    assert again.returncode == 1 and "does not hold the pinned commit" in again.stderr
    recovered = setup(upstream_root)  # the right source now: fetched into the existing clone
    assert recovered.returncode == 0, recovered.stderr
    assert (target / "models" / "quant.py").is_file() and upstream.commit_of(target) == upstream.PINNED_COMMIT
