"""Write an untrained compressor export (tokenizer.pt) of a compressor config's architecture.

The first GPU test measures speed and memory: the compressor's weights do not change either, so an untrained export
of the 32k architecture stands in for the trained one (docs/m3-gpu-test.md). The weights are the constructor's (the
config's `train.init`) from a fixed seed, so the same config gives the same file. It loads wherever a trained export
loads (`generator_trainer.load_frozen_tokenizer`: the generator, the bench, the runtime). No BPE files are written:
nothing in the test decodes text. Never use it for anything but speed.

    uv run python scripts/m3_gpu_test/make_untrained_compressor.py --config configs/m3/compressor_m3.yaml \\
        --out exports/compressor-untrained
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.checkpoint import atomic_save, state_fingerprint
from ncm_train.initialization import init_tokenizer
from ncm_train.upstream import build_vqvae

TOKENIZER_FILE = "tokenizer.pt"


def write_untrained_compressor(config_path: str | Path, out_dir: str | Path, seed: int = 0) -> Path:
    """tokenizer.pt in `out_dir` (the export layout: {"model", "inference": {"config"}}), plus untrained.json saying
    what it is. Returns the tokenizer.pt path."""
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if "vqvae" not in config or "pre_tokenizer" not in config:
        raise ValueError(f"{config_path} is not a compressor (tokenizer stage) config: no vqvae / pre_tokenizer block")
    vqvae_config = copy.deepcopy(config["vqvae"])
    vqvae_config["checkpoint_path"] = TOKENIZER_FILE
    torch.manual_seed(seed)
    model = build_vqvae(vqvae_config)
    init_tokenizer(model, str((config.get("train") or {}).get("init", "upstream")))
    state = {name: tensor.detach().cpu().float() if tensor.is_floating_point() else tensor.detach().cpu()
             for name, tensor in model.state_dict().items()}
    pre_tokenizer = copy.deepcopy(config["pre_tokenizer"])
    for key in ("vocab_file_path", "merges_file_path"):
        if key in pre_tokenizer:
            pre_tokenizer[key] = Path(pre_tokenizer[key]).name
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / TOKENIZER_FILE
    atomic_save({"model": state, "inference": {"config": {"pre_tokenizer": pre_tokenizer, "vqvae": vqvae_config}}},
                path)
    parameters = sum(t.numel() for t in model.parameters())
    (out_dir / "untrained.json").write_text(json.dumps({
        "what": "UNTRAINED compressor, for speed tests only", "config": str(config_path), "seed": seed,
        "parameters": parameters, "in_vocab_size": vqvae_config.get("in_vocab_size"),
        "fingerprint": state_fingerprint(state)}, indent=2) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="a compressor config (e.g. configs/m3/compressor_m3.yaml)")
    parser.add_argument("--out", required=True, help="the export directory to write")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        path = write_untrained_compressor(args.config, args.out, args.seed)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"make_untrained_compressor: {error}") from error
    info = json.loads((path.parent / "untrained.json").read_text())
    print(f"[untrained compressor] {path}: {info['parameters'] / 1e6:.2f}M parameters, vocab "
          f"{info['in_vocab_size']} (untrained: speed tests only)", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
