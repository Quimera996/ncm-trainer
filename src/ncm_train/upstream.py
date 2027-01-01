"""Locate the upstream NCM checkout and build its models.

The upstream repo (HazyResearch/ncm) is not a package: its modules are the top-level names `models`,
`utils` and `tokenization`. We put the checkout on `sys.path` and import from it, and never edit it.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import warnings
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

PINNED_COMMIT = "d1acbf2acbac25a790b6c178a9aad1a7e32580a4"
ENV_VAR = "NCM_UPSTREAM"
REPO_ROOT = Path(__file__).resolve().parents[2]
# Where `scripts/setup.sh` puts the checkout, seen from the package: right for a checkout of this repo
# installed in editable mode. The working directory is searched as well, see `default_locations`.
PACKAGE_DEFAULT = REPO_ROOT / "vendor" / "ncm"

_active_root: Path | None = None


def default_locations() -> list[Path]:
    """Places searched when neither $NCM_UPSTREAM nor `upstream.path` is given: `vendor/ncm` beside
    the package, then `vendor/ncm` in the working directory."""
    locations = [PACKAGE_DEFAULT, Path.cwd() / "vendor" / "ncm"]
    return list(dict.fromkeys(location.resolve() for location in locations))


def _is_checkout(path: Path) -> bool:
    return (path / "models" / "quant.py").is_file()


def _named_path(value: str | os.PathLike) -> Path:
    """A path given by the user; relative ones are taken from the working directory, like data paths."""
    return Path(value).expanduser().resolve()


def resolve_upstream(config_path: str | os.PathLike | None = None) -> Path:
    """Return the upstream checkout: $NCM_UPSTREAM or the config's `upstream.path`, else the default
    locations. The two named sources must not disagree."""
    from_env, from_config = os.environ.get(ENV_VAR), config_path
    if from_env and from_config and _named_path(from_env) != _named_path(from_config):
        raise ValueError(
            f"${ENV_VAR} ({_named_path(from_env)}) and upstream.path ({_named_path(from_config)}) point to "
            f"different checkouts. Unset one of them."
        )
    named = from_env or from_config
    if named:
        chosen = _named_path(named)
        if not _is_checkout(chosen):
            source = f"${ENV_VAR}" if from_env else "upstream.path"
            raise FileNotFoundError(f"No upstream NCM checkout at {chosen} (from {source})")
        return chosen
    for location in default_locations():
        if _is_checkout(location):
            return location
    searched = " or ".join(str(location) for location in default_locations())
    raise FileNotFoundError(
        f"No upstream NCM checkout at {searched}. Run `bash scripts/setup.sh`, set {ENV_VAR}, or set "
        f"upstream.path in the config to an existing checkout of HazyResearch/ncm."
    )


def commit_of(root: Path) -> str | None:
    """The commit `root` is checked out at; None when `root` is not the top of a git checkout
    (a plain copy inside some other repository must not report that repository's commit)."""
    def git(*arguments: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != Path(root).resolve():
        return None
    return git("rev-parse", "HEAD")


def use_upstream(config_path: str | os.PathLike | None = None) -> Path:
    """Put the upstream checkout on `sys.path` (once per process) and return its root.

    The first call decides which checkout the process uses. Later calls that name no path get that
    checkout back, wherever it came from; a later call that names a different one is an error.
    """
    global _active_root
    if _active_root is not None and not config_path:
        return _active_root
    root = resolve_upstream(config_path)
    if _active_root is not None:
        if root != _active_root:
            raise RuntimeError(f"Upstream already loaded from {_active_root}, cannot switch to {root}")
        return root
    commit = commit_of(root)
    if commit is not None and commit != PINNED_COMMIT:
        warnings.warn(
            f"Upstream checkout {root} is at {commit}, the code was written against {PINNED_COMMIT}",
            stacklevel=2,
        )
    sys.path.insert(0, str(root))
    _active_root = root
    return root


def upstream_record() -> dict:
    """What a checkpoint records about the upstream code it was trained with."""
    root = use_upstream()
    return {"root": str(root), "commit": commit_of(root)}


def warn_if_other_commit(recorded: dict | None, what: str) -> None:
    """Warn when the active checkout is at another commit than the one a run recorded. The path is
    not compared: it may differ on another machine."""
    current = upstream_record()
    then, now = (recorded or {}).get("commit"), current["commit"]
    if then and now and then != now:
        print(
            f"[upstream] warning: {what} was trained with upstream at {then}, "
            f"the checkout in use ({current['root']}) is at {now}",
            flush=True,
        )


@contextlib.contextmanager
def _quiet():
    """Upstream constructors print parameter counts; keep them out of our logs."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _as_config(config) -> DictConfig:
    return config if isinstance(config, DictConfig) else OmegaConf.create(config)


def build_vqvae(vqvae_config) -> torch.nn.Module:
    """Build upstream `VQVAE` from its config block (the `tokenizer.vqvae` block of an upstream config)."""
    use_upstream()
    from models.vqvae import VQVAE

    with _quiet():
        return VQVAE(**_as_config(vqvae_config))


def build_generator(vqvae: torch.nn.Module, model_config) -> torch.nn.Module:
    """Build upstream `NextConceptTransformer` on a tokenizer whose weights are already loaded.

    Heads tied to the codebooks copy them at construction (as buffers that move with the generator),
    so the tokenizer must be loaded first. The constructor makes its own weights on the CPU; with
    `ctx_encoder.init_from_vqvae` it multiplies them with the tokenizer's, so the tokenizer must then
    be on the CPU (NcmRepoModel does this).
    """
    use_upstream()
    from models.next_concept import NextConceptTransformer

    with _quiet():
        return NextConceptTransformer(vqvae_local=vqvae, config=_as_config(model_config))


def level_lengths(vqvae: torch.nn.Module) -> list[int]:
    return [int(n) for n in vqvae.vq.levels]


def codebook_sizes(vqvae: torch.nn.Module) -> list[int]:
    return [int(n) for n in vqvae.vq.vqvae_vocab_sizes]


# The quantizer compares every latent of a level with every codebook entry: a float32 matrix of
# [windows x level_length, codebook size] per level, plus temporaries of the same size. At 2,048
# windows of 128 tokens and 4,096 codes that is 4.3 GB per matrix. Encoding in chunks keeps one
# matrix under this budget whatever the batch size.
DISTANCE_MATRIX_BYTES = 128 * 1024 * 1024


def encode_chunk_size(vqvae: torch.nn.Module, budget_bytes: int = DISTANCE_MATRIX_BYTES) -> int:
    """How many windows the tokenizer can encode at once within the distance-matrix budget."""
    per_window = max(level_lengths(vqvae)) * max(codebook_sizes(vqvae)) * 4
    return max(1, budget_bytes // per_window)


@torch.no_grad()
def encode_codes(vqvae: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """`vqvae.encode` on a batch of any size, run in memory-bounded chunks."""
    chunk = encode_chunk_size(vqvae)
    if tokens.shape[0] <= chunk:
        return vqvae.encode(tokens)
    return torch.cat([vqvae.encode(part) for part in tokens.split(chunk)], dim=0)
