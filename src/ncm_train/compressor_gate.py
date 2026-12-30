"""The compressor gate: reconstruction of whole held-out files, comparable across tokenizers.

Token accuracy cannot compare an 8k compressor with a 32k one (a token is a different amount of text), so the gate
works on text. Each file is encoded with the export's own BPE and cut into windows the way that compressor's training
saw them (`LAYOUTS`), every window is reconstructed (encode, quantize, decode, argmax), and the predicted tokens are
decoded back to text.

Layouts:
* `file-pad` (M2, configs/ruby/compressor.yaml): every file on its own, its tokens then EOS, cut into consecutive
  windows from its first token, the last window padded with <|pad|>;
* `packed` (M3, configs/m3/compressor_m3.yaml): the files grouped by repo (in order of first appearance; a file
  without a repo is its own group), each group laid out by the packer's own code (`m3data.packer.rerank` and
  `layout_repo`: EOS, then per file the path header (path + newline; `--no-headers` leaves it out), its tokens, EOS),
  the groups back to back (so EOS EOS between repos), and that stream cut into consecutive windows (the last one
  filled with EOS). Windows start anywhere in a file, as in training at random offsets.

Only the file's own tokens are scored (not the header, EOS or pad). Per file, window by window (a window's tokens
decode to whole bytes, so the original and the reconstruction split at the same token positions):

* byte accuracy       1 - Levenshtein distance of the bytes / bytes of the original;
* character accuracy  the same on characters; windows are merged where a boundary would split a UTF-8 character
                      (in the original or the reconstruction), reconstructions decode with U+FFFD for bad bytes;
* exact file          the reconstruction is the original, byte for byte;
* parse               Prism (Ruby's parser, `ruby_eval.syntax.PrismParser`) finds no error, for the original and the
                      reconstruction; the gate reads the reconstruction's rate against M2's on the same files.

Overall rates are sums over all files (bytes, characters, tokens), so long files weigh more; `mean_file_*` are the
per-file means; the parse rate is per file, and also weighted by bytes. A table by file size (`SIZE_BUCKETS`) is
reported, not gated on. Also: token accuracy (own tokens), accuracy when only levels 1..k are decoded, codebook use
per level, and token accuracy by how often a token occurs in this file set.

The gate (`gate_verdict`; M3 against M2 on the same files):
* binding mark: M3's reconstructed parse rate >= M2's minus 1 point (`PARSE_MARGIN`). Parsing whole files is what
  the generator's output needs, and it is the mark that decides;
* also required: M3's character error rate <= 1.15 x M2's (`CHAR_ERROR_RATIO`, relative);
* with a paired bootstrap over the files (95 % intervals of the parse-rate difference and of the char error ratio)
  and McNemar's exact test on the files whose parse result differs.
A verdict is refused unless both runs pin the same comparison: the same files (`files_sha256`: ids, repos, paths,
texts), the same Ruby and Prism versions, the same parse result on every original file, and the layouts M2 and M3
trained with (baseline `file-pad`, candidate `packed` with path headers)."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ncm_train.m3data.bpe import SPECIAL_TEXT, PathEncoder
from ncm_train.m3data.packer import RepoFile, layout_repo, rerank

LAYOUTS = ("file-pad", "packed")
# The gate's marks: the reconstructed parse rate may drop 1 point (binding); the character error rate may grow 15 %.
PARSE_MARGIN = 0.01
CHAR_ERROR_RATIO = 1.15
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0
# file size buckets of the report, by the original's bytes: [low, high) in KiB
SIZE_BUCKETS = ((0, 1), (1, 4), (4, 16), (16, None))
FREQUENCY_BUCKETS = ((1, 10), (10, 100), (100, 1000), (1000, None))
LOGIT_BYTES = 256 << 20  # the decoder's logits computed at a time (windows x window x vocab floats)


@dataclass
class GateFile:
    id: str
    path: str
    text: str
    repo: str | None = None  # files of one repo are laid out together in the packed layout


def read_files(path: str | Path) -> list[GateFile]:
    """The held-out files: JSON lines with `text` and `path` (an `id`, else the line number; a `repo_id`, else the
    file is its own group)."""
    files = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("text"), str):
                raise ValueError(f"{path} line {number + 1}: no text")
            repo = row.get("repo_id")
            files.append(GateFile(str(row.get("id", number)), str(row.get("path", "")), row["text"],
                                  None if repo is None else str(repo)))
    if not files:
        raise ValueError(f"{path}: no files")
    return files


def files_sha256(files: list[GateFile]) -> str:
    """Identifies the file set: ids, repos, paths and texts, in order."""
    digest = hashlib.sha256()
    for f in files:
        text = hashlib.sha256(f.text.encode("utf-8")).hexdigest()
        digest.update(json.dumps([f.id, f.repo, f.path, text]).encode() + b"\n")
    return digest.hexdigest()


# --- edit distance ---------------------------------------------------------------------------------
def levenshtein(a: np.ndarray, b: np.ndarray) -> int:
    """Levenshtein distance of two 1-D integer arrays (unit costs), one row at a time; the insertions of a row are a
    running minimum: d[j] = min_k (d0[k] + j - k)."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return int(len(a))
    columns = np.arange(len(b) + 1, dtype=np.int64)
    row = columns.copy()
    for i, x in enumerate(a, 1):
        new = np.empty_like(row)
        new[0] = i
        np.minimum(row[:-1] + (b != x), row[1:] + 1, out=new[1:])
        row = np.minimum.accumulate(new - columns) + columns
    return int(row[-1])


def _bytes_array(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.uint8)


def _chars_array(data: bytes) -> np.ndarray:
    return np.frombuffer(data.decode("utf-8", errors="replace").encode("utf-32-le"), dtype=np.uint32)


def _starts_char(data: bytes, position: int) -> bool:
    """`position` is the start of a UTF-8 character (or the end): the byte there is no continuation byte."""
    return position >= len(data) or not 0x80 <= data[position] <= 0xBF


# --- the export -------------------------------------------------------------------------------------
class ExportCompressor:
    """A compressor export (`tokenizer.pt` + the BPE files named in its config, beside it), frozen, with the BPE."""

    def __init__(self, export_dir: str | Path, device: torch.device) -> None:
        from ncm_train.generator_trainer import load_frozen_tokenizer

        export_dir = Path(export_dir)
        self.vqvae, config, self.fingerprint = load_frozen_tokenizer(export_dir / "tokenizer.pt", device)
        self.device = device
        pre = config["pre_tokenizer"]
        vocab = pickle.loads((export_dir / Path(pre["vocab_file_path"]).name).read_bytes())
        merges = pickle.loads((export_dir / Path(pre["merges_file_path"]).name).read_bytes())
        self.vocab_size = int(config["vqvae"]["in_vocab_size"])
        if len(vocab) != self.vocab_size:
            raise ValueError(f"{export_dir}: the BPE has {len(vocab)} tokens, the compressor {self.vocab_size}")
        self.encoder = PathEncoder(vocab, merges)
        special = pre.get("special_tokens") or {}
        ids = {bytes(v): k for k, v in vocab.items()}
        try:
            self.eos = int(ids[special.get("eos_token", "<|endoftext|>").encode()])
            self.pad = int(ids[special.get("pad_token", "<|pad|>").encode()])
        except KeyError as error:
            raise ValueError(f"{export_dir}: the BPE has no special token {error}") from None
        self.window = int(self.vqvae.context_length)
        # text of every id; special tokens decode to nothing (they are not text)
        self.pieces = [bytes(vocab[i]) for i in range(self.vocab_size)]
        for i in (self.eos, self.pad):
            self.pieces[i] = b""

    def encode(self, text: str, what: str) -> np.ndarray:
        try:
            return np.asarray(self.encoder.encode(text), dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"{what}: the BPE has no token for the bytes {error}") from None

    def decode(self, ids) -> bytes:
        pieces = self.pieces
        return b"".join(pieces[int(i)] for i in ids)


# --- layouts ----------------------------------------------------------------------------------------
@dataclass
class Layout:
    stream: np.ndarray  # int64, a whole number of windows
    spans: list[tuple[int, int]]  # per file: its own tokens in the stream
    content: np.ndarray = field(default=None)  # bool per stream position: a file's own token

    def windows(self, window: int) -> np.ndarray:
        return self.stream.reshape(-1, window)


def build_layout(token_lists: list[np.ndarray], layout: str, window: int, eos: int, pad: int,
                 headers: list[np.ndarray | None] | None = None, groups: list[str | None] | None = None,
                 paths: list[str] | None = None) -> Layout:
    """The windows of a file set. `packed`: `groups` (repo per file, None = its own group), `paths` (for the packer's
    order inside a repo) and `headers` (ids per file, None = no header)."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    n_files = len(token_lists)
    parts, spans, position = [], [(0, 0)] * n_files, 0
    if layout == "file-pad":
        for i, tokens in enumerate(token_lists):
            tokens = np.asarray(tokens, dtype=np.int64)
            n = len(tokens) + 1
            block = np.full(-(-n // window) * window, pad, dtype=np.int64)
            block[: len(tokens)] = tokens
            block[len(tokens)] = eos
            spans[i] = (position, position + len(tokens))
            parts.append(block)
            position += len(block)
    else:
        headers = headers or [None] * n_files
        groups = groups or [None] * n_files
        paths = paths or [""] * n_files
        order: dict[object, list[int]] = {}
        for i, group in enumerate(groups):
            order.setdefault(("repo", group) if group is not None else ("file", i), []).append(i)
        for members in order.values():
            files = rerank([RepoFile("ruby", 0, i, paths[i], "", np.asarray(token_lists[i], dtype=np.uint16))
                            for i in members])
            laid = layout_repo(files, eos, lambda f: None if headers[f.stream_index] is None
                               else np.asarray(headers[f.stream_index], dtype=np.uint16))
            for f, cut in zip(files, laid.cuts, strict=True):
                h = headers[f.stream_index]
                start = position + int(cut) + (0 if h is None else len(h))
                spans[f.stream_index] = (start, start + len(f.tokens))
            parts.append(laid.tokens.astype(np.int64))
            position += len(laid.tokens)
    stream = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    if len(stream) % window:
        stream = np.concatenate([stream, np.full(window - len(stream) % window, eos, dtype=np.int64)])
    content = np.zeros(len(stream), dtype=bool)
    for start, end in spans:
        content[start:end] = True
    return Layout(stream, spans, content)


# --- reconstruction ---------------------------------------------------------------------------------
@torch.no_grad()
def reconstruct(vqvae: torch.nn.Module, windows: np.ndarray, content: np.ndarray, batch_size: int = 16,
                per_level: bool = True) -> dict:
    """Predicted tokens of every window (full hierarchy), and on the content positions: correct tokens per decoded
    level prefix, and the codes chosen per level."""
    from ncm_train.upstream import codebook_sizes, level_lengths

    device = next(vqvae.parameters()).device
    lengths, sizes = level_lengths(vqvae), codebook_sizes(vqvae)
    used = [torch.zeros(size, dtype=torch.bool) for size in sizes]
    correct = np.zeros(len(lengths), dtype=np.int64)
    predicted = np.empty_like(windows)
    # the decoder's logits are windows x window x vocab floats: at most LOGIT_BYTES of them at a time
    logit_rows = max(1, LOGIT_BYTES // (windows.shape[1] * int(vqvae.in_vocab_size) * 4))
    vqvae.eval()
    for start in range(0, len(windows), batch_size):
        tokens = torch.from_numpy(windows[start : start + batch_size]).to(device)
        mask = torch.from_numpy(content[start : start + batch_size]).to(device)
        z = vqvae.encode_z(tokens)
        codes, z_hats = vqvae.vq.z_to_idx(z, return_zhats=True)
        last = len(lengths) - 1
        for level in (range(len(lengths)) if per_level else [last]):
            guess = torch.cat([vqvae.decoder(part).argmax(dim=-1) for part in z_hats[level].split(logit_rows)])
            correct[level] += int(((guess == tokens) & mask).sum())
            if level == last:
                predicted[start : start + batch_size] = guess.cpu().numpy()
        offset = 0
        for level, length in enumerate(lengths):
            used[level][codes[:, offset : offset + length].reshape(-1).cpu()] = True
            offset += length
    return {"predicted": predicted, "correct_by_level": correct,
            "utilization_by_level": [float(u.double().mean()) for u in used]}


# --- scoring ----------------------------------------------------------------------------------------
def score_file(original: np.ndarray, predicted: np.ndarray, start: int, window: int, decode) -> dict:
    """Window-by-window comparison of one file. `original` / `predicted`: its tokens and the reconstruction's at
    the same stream positions; `start`: the stream position of its first token (window boundaries fall at multiples
    of `window`)."""
    n = len(original)
    cuts = [0, *range(-start % window or window, n, window), n] if n else [0, 0]
    cuts = sorted(set(c for c in cuts if 0 <= c <= n))
    pieces = []
    byte_edits = 0
    for a, b in zip(cuts, cuts[1:], strict=False):
        o, p = original[a:b], predicted[a:b]
        ob, pb = decode(o), decode(p)
        same = bool(np.array_equal(o, p)) or ob == pb
        if not same:
            byte_edits += levenshtein(_bytes_array(ob), _bytes_array(pb))
        pieces.append((ob, pb, same))
    original_bytes = b"".join(p[0] for p in pieces)
    reconstructed = b"".join(p[1] for p in pieces)
    # characters: merge pieces until a boundary starts a character in both texts
    char_edits = 0
    seg_o, seg_p, seg_same = [], [], True
    pos_o = pos_p = 0
    for k, (ob, pb, same) in enumerate(pieces):
        seg_o.append(ob)
        seg_p.append(pb)
        seg_same &= same
        pos_o += len(ob)
        pos_p += len(pb)
        last = k == len(pieces) - 1
        if last or (_starts_char(original_bytes, pos_o) and _starts_char(reconstructed, pos_p)):
            if not seg_same:
                char_edits += levenshtein(_chars_array(b"".join(seg_o)), _chars_array(b"".join(seg_p)))
            seg_o, seg_p, seg_same = [], [], True
    chars = len(original_bytes.decode("utf-8", errors="replace"))
    return {
        "tokens": n,
        "token_errors": int((original != predicted).sum()),
        "bytes": len(original_bytes),
        "byte_edits": byte_edits,
        "chars": chars,
        "char_edits": char_edits,
        "exact": reconstructed == original_bytes,
        "reconstructed": reconstructed,
    }


def _accuracy(errors: int, total: int) -> float:
    return 1.0 - errors / total if total else float("nan")


def frequency_buckets(stream: np.ndarray, content: np.ndarray, predicted: np.ndarray) -> list[dict]:
    """Token accuracy by how often the token occurs among the scored tokens of this file set."""
    tokens = stream[content]
    counts = np.bincount(tokens)
    occurrences = counts[tokens]
    right = predicted[content] == tokens
    out = []
    for low, high in FREQUENCY_BUCKETS:
        inside = (occurrences >= low) & (occurrences < high if high is not None else True)
        out.append({"occurrences": f"{low}-{high - 1}" if high else f"{low}+", "tokens": int(inside.sum()),
                    "distinct": int(np.unique(tokens[inside]).size),
                    "accuracy": float(right[inside].mean()) if inside.any() else None})
    return out


def run_gate(export_dir: str | Path, files: list[GateFile], layout: str, *, headers: bool = True,
             device: str = "auto", batch_size: int = 16, per_level: bool = True, parse: bool = True,
             ruby: str = "ruby", log=print) -> tuple[dict, list[dict]]:
    """The gate numbers of one export on `files` (summary, per-file records)."""
    from ncm_train.runtime import pick_device
    from ncm_train.upstream import level_lengths, use_upstream

    use_upstream()
    torch_device = pick_device(device)
    model = ExportCompressor(export_dir, torch_device)
    token_lists, header_lists = [], []
    for f in files:
        if any(special in f.text for special in SPECIAL_TEXT):
            raise ValueError(f"file {f.id} holds special-token text; leave such files out of the gate set")
        token_lists.append(model.encode(f.text, f"file {f.id}"))
        path_header = f"{f.path}\n"
        # as the packer: no header for a path with special-token text
        use = headers and layout == "packed" and f.path and not any(s in path_header for s in SPECIAL_TEXT)
        header_lists.append(model.encode(path_header, f"file {f.id}'s path header") if use else None)
    built = build_layout(token_lists, layout, model.window, model.eos, model.pad, header_lists,
                         groups=[f.repo for f in files], paths=[f.path for f in files])
    windows = built.windows(model.window)
    content = built.content.reshape(-1, model.window)
    log(f"[gate] {len(files):,} files, {int(built.content.sum()):,} tokens, {len(windows):,} windows of "
        f"{model.window} ({layout}), vocab {model.vocab_size:,}")
    # on CPU, NNPACK's convolution (the quantizer's quant_resi) is ~10x slower than the plain one here
    with torch.backends.nnpack.flags(enabled=False):
        result = reconstruct(model.vqvae, windows, content, batch_size=batch_size, per_level=per_level)
    predicted = result["predicted"].reshape(-1)
    records, reconstructions = [], []
    for f, (start, end) in zip(files, built.spans, strict=True):
        scored = score_file(built.stream[start:end], predicted[start:end], start, model.window, model.decode)
        if scored["bytes"] != len(f.text.encode("utf-8")):
            raise ValueError(f"file {f.id}: its tokens decode to {scored['bytes']} bytes, the text has "
                             f"{len(f.text.encode('utf-8'))}: the BPE does not round-trip it")
        reconstructions.append(scored.pop("reconstructed").decode("utf-8", errors="replace"))
        records.append({"id": f.id, "path": f.path, **scored})
    versions = None
    if parse:
        from ncm_train.ruby_eval.syntax import PrismParser

        versions = ruby_versions(ruby)
        with PrismParser(ruby) as parser:
            original_parse = parser.parse([f.text for f in files])
            recon_parse = parser.parse(reconstructions)
        for record, o, r in zip(records, original_parse, recon_parse, strict=True):
            record["original_parses"] = not o["errors"]
            record["reconstructed_parses"] = not r["errors"]
    summary = summarize(records, parse)
    content_tokens = int(built.content.sum())
    if versions is not None:
        summary.update(versions)
    summary.update({
        "export": Path(export_dir).name,  # the folder's name only: summaries may be shared
        "tokenizer_fingerprint": model.fingerprint,
        "vocab_size": model.vocab_size,
        "layout": layout,
        "headers": bool(headers and layout == "packed"),
        "window": model.window,
        "windows": int(len(windows)),
        "files_sha256": files_sha256(files),
        "level_lengths": level_lengths(model.vqvae),
        "utilization_by_level": result["utilization_by_level"],
        "token_accuracy_by_frequency": frequency_buckets(built.stream, built.content, predicted),
        "device": str(torch_device),
        "per_file": per_file_vectors(records, parse),
    })
    if per_level:
        summary["token_accuracy_by_level"] = (result["correct_by_level"] / max(content_tokens, 1)).tolist()
    return summary, records


def ruby_versions(ruby: str = "ruby") -> dict:
    """RUBY_VERSION and Prism::VERSION of the Ruby that parses (a verdict needs the same on both sides)."""
    binary = shutil.which(ruby)
    if binary is None:
        raise ValueError(f"{ruby!r} not found (Ruby >= 3.4 with Prism is needed)")
    out = subprocess.run([binary, "-e", 'require "prism"; print RUBY_VERSION, " ", Prism::VERSION'],
                         capture_output=True, text=True, check=True).stdout.split()
    return {"ruby_version": out[0], "prism_version": out[1]}


def parse_vector_sha256(parses) -> str:
    return hashlib.sha256("".join("1" if p else "0" for p in parses).encode()).hexdigest()


def per_file_vectors(records: list[dict], parse: bool = True) -> dict:
    """The per-file numbers the verdict's paired statistics need, in file order (no text, no paths)."""
    keys = ["bytes", "byte_edits", "chars", "char_edits", "exact"]
    if parse:
        keys += ["original_parses", "reconstructed_parses"]
    return {k: [int(r[k]) for r in records] for k in keys}


def size_bucket_name(low: int, high: int | None) -> str:
    return f">= {low} KiB" if high is None else f"{low}-{high} KiB" if low else f"< {high} KiB"


def size_buckets(records: list[dict], parse: bool = True) -> list[dict]:
    """The report by the original's size (`SIZE_BUCKETS`, KiB = 1,024 bytes): a report, not a gate."""
    out = []
    for low, high in SIZE_BUCKETS:
        inside = [r for r in records if r["bytes"] >= low * 1024 and (high is None or r["bytes"] < high * 1024)]
        row = {"size": size_bucket_name(low, high), "files": len(inside), "bytes": sum(r["bytes"] for r in inside)}
        if inside:
            row["char_accuracy"] = _accuracy(sum(r["char_edits"] for r in inside), sum(r["chars"] for r in inside))
            row["exact_file_rate"] = float(np.mean([r["exact"] for r in inside]))
            if parse:
                row["original_parse_rate"] = float(np.mean([r["original_parses"] for r in inside]))
                row["reconstructed_parse_rate"] = float(np.mean([r["reconstructed_parses"] for r in inside]))
        out.append(row)
    return out


def summarize(records: list[dict], parse: bool = True) -> dict:
    tot = {k: sum(int(r[k]) for r in records) for k in ("tokens", "token_errors", "bytes", "byte_edits", "chars",
                                                          "char_edits")}
    out = {
        "files": len(records),
        **tot,
        "token_accuracy": _accuracy(tot["token_errors"], tot["tokens"]),
        "byte_accuracy": _accuracy(tot["byte_edits"], tot["bytes"]),
        "char_accuracy": _accuracy(tot["char_edits"], tot["chars"]),
        "char_error_rate": tot["char_edits"] / tot["chars"] if tot["chars"] else float("nan"),
        "mean_file_byte_accuracy": float(np.mean([_accuracy(r["byte_edits"], r["bytes"]) for r in records
                                                  if r["bytes"]])),
        "mean_file_char_accuracy": float(np.mean([_accuracy(r["char_edits"], r["chars"]) for r in records
                                                  if r["chars"]])),
        "exact_file_rate": float(np.mean([r["exact"] for r in records])),
    }
    if parse:
        original = np.asarray([r["original_parses"] for r in records])
        recon = np.asarray([r["reconstructed_parses"] for r in records])
        sizes = np.asarray([r["bytes"] for r in records], dtype=np.float64)
        out["original_parse_rate"] = float(original.mean())
        out["reconstructed_parse_rate"] = float(recon.mean())
        out["parse_kept_rate"] = float(recon[original].mean()) if original.any() else None
        out["original_parse_rate_by_bytes"] = float((sizes * original).sum() / sizes.sum())
        out["reconstructed_parse_rate_by_bytes"] = float((sizes * recon).sum() / sizes.sum())
        out["original_parse_sha256"] = parse_vector_sha256(original)
    out["size_buckets"] = size_buckets(records, parse)
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b, c = files only the first / only the second side parses."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap(m3: dict, m2: dict, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """95 % intervals over files resampled with replacement (the same files on both sides): the reconstructed
    parse-rate difference (M3 - M2) and the char error ratio (M3 / M2)."""
    a, b = m3["per_file"], m2["per_file"]
    n = len(a["char_edits"])
    rng = np.random.default_rng(seed)
    out = {"samples": samples, "seed": seed}
    parse_diffs, ratios = [], []
    edits3, edits2 = np.asarray(a["char_edits"], np.float64), np.asarray(b["char_edits"], np.float64)
    parse3, parse2 = np.asarray(a["reconstructed_parses"], np.float64), np.asarray(b["reconstructed_parses"],
                                                                                  np.float64)
    for _ in range(samples):
        idx = rng.integers(0, n, size=n)
        parse_diffs.append(parse3[idx].mean() - parse2[idx].mean())
        e2 = edits2[idx].sum()
        ratios.append(edits3[idx].sum() / e2 if e2 else (math.inf if edits3[idx].sum() else 1.0))
    out["reconstructed_parse_diff_95"] = [float(np.percentile(parse_diffs, 2.5)),
                                          float(np.percentile(parse_diffs, 97.5))]
    out["char_error_ratio_95"] = [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]
    return out


def check_pins(m3: dict, m2: dict) -> None:
    """Refuse a verdict whose two sides do not pin the same comparison (module docstring)."""
    if m3.get("files_sha256") != m2.get("files_sha256"):
        raise ValueError("the two results are on different file sets (files_sha256 differs)")
    for side, result in (("candidate", m3), ("baseline", m2)):
        if "reconstructed_parse_rate" not in result:
            raise ValueError(f"the {side} result was run without the Prism parse: no verdict")
        if "per_file" not in result or "ruby_version" not in result:
            raise ValueError(f"the {side} result has no per-file numbers or Ruby versions (an older gate): run it "
                             f"again")
    for key in ("ruby_version", "prism_version", "original_parse_sha256"):
        if m3[key] != m2[key]:
            raise ValueError(f"{key} differs: candidate {m3[key]}, baseline {m2[key]}")
    if m2.get("layout") != "file-pad":
        raise ValueError(f"the baseline must use layout file-pad (as M2 trained), got {m2.get('layout')}")
    if m3.get("layout") != "packed" or not m3.get("headers"):
        raise ValueError(f"the candidate must use layout packed with path headers (as M3 trains), got "
                         f"{m3.get('layout')} headers={m3.get('headers')}")


def gate_verdict(m3: dict, m2: dict) -> dict:
    """The gate of an M3 summary against M2's on the same files (module docstring)."""
    check_pins(m3, m2)
    parse_need = m2["reconstructed_parse_rate"] - PARSE_MARGIN
    char_need = m2["char_error_rate"] * CHAR_ERROR_RATIO
    parse_ok = m3["reconstructed_parse_rate"] >= parse_need
    char_ok = m3["char_error_rate"] <= char_need
    a, b = m3["per_file"]["reconstructed_parses"], m2["per_file"]["reconstructed_parses"]
    only_m3 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_m2 = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    return {
        "binding": "reconstructed_parse_rate",
        "reconstructed_parse_rate": {"m3": m3["reconstructed_parse_rate"], "m2": m2["reconstructed_parse_rate"],
                                     "need": parse_need, "pass": bool(parse_ok)},
        "char_error_rate": {"m3": m3["char_error_rate"], "m2": m2["char_error_rate"], "need": char_need,
                            "pass": bool(char_ok)},
        "mcnemar_parse": {"only_m3_parses": only_m3, "only_m2_parses": only_m2,
                          "p_two_sided": mcnemar_exact(only_m3, only_m2)},
        "bootstrap": paired_bootstrap(m3, m2),
        "pass": bool(parse_ok and char_ok),
    }


def render(summary: dict) -> str:
    def pct(v):
        return "n/a" if v is None else f"{100 * v:.3f} %"

    lines = [
        f"compressor gate: {summary['files']:,} files, layout {summary['layout']}, vocab {summary['vocab_size']:,}, "
        f"{summary['windows']:,} windows",
        f"  token accuracy      {pct(summary['token_accuracy'])} of {summary['tokens']:,} tokens",
        f"  byte accuracy       {pct(summary['byte_accuracy'])} of {summary['bytes']:,} bytes "
        f"(mean per file {pct(summary['mean_file_byte_accuracy'])})",
        f"  char accuracy       {pct(summary['char_accuracy'])} of {summary['chars']:,} characters "
        f"(mean per file {pct(summary['mean_file_char_accuracy'])})",
        f"  exact files         {pct(summary['exact_file_rate'])}",
    ]
    if "original_parse_rate" in summary:
        lines += [f"  parse rate          original {pct(summary['original_parse_rate'])}, reconstructed "
                  f"{pct(summary['reconstructed_parse_rate'])} (kept {pct(summary['parse_kept_rate'])}); by bytes "
                  f"{pct(summary['original_parse_rate_by_bytes'])} -> "
                  f"{pct(summary['reconstructed_parse_rate_by_bytes'])}",
                  f"  parser              Ruby {summary['ruby_version']}, Prism {summary['prism_version']}"]
    for row in summary["size_buckets"]:
        if row["files"]:
            parse = (f", parse {pct(row['original_parse_rate'])} -> {pct(row['reconstructed_parse_rate'])}"
                     if "original_parse_rate" in row else "")
            lines += [f"  {row['size']:<12}        {row['files']:,} files, char {pct(row['char_accuracy'])}, exact "
                      f"{pct(row['exact_file_rate'])}{parse}"]
    if "token_accuracy_by_level" in summary:
        lines += ["  accuracy by levels  " + " ".join(f"{100 * a:.1f}" for a in summary["token_accuracy_by_level"])]
    lines += ["  codebook use        " + " ".join(f"{100 * u:.0f}" for u in summary["utilization_by_level"])]
    lines += ["  by frequency        " + ", ".join(
        f"{b['occurrences']}: {pct(b['accuracy'])} ({b['tokens']:,})" for b in summary["token_accuracy_by_frequency"])]
    if "verdict" in summary:
        v = summary["verdict"]
        p, c, boot = v["reconstructed_parse_rate"], v["char_error_rate"], v["bootstrap"]
        low, high = (100 * x for x in boot["reconstructed_parse_diff_95"])
        lines += [
            f"  gate vs baseline    {'PASS' if v['pass'] else 'FAIL'}",
            f"    parse (binding)   {pct(p['m3'])} vs M2 {pct(p['m2'])}, need >= {pct(p['need'])}: "
            f"{'pass' if p['pass'] else 'FAIL'}; difference 95 % "
            f"[{low:+.2f}, {high:+.2f}] points; McNemar p {v['mcnemar_parse']['p_two_sided']:.3g} "
            f"({v['mcnemar_parse']['only_m3_parses']} only M3 / {v['mcnemar_parse']['only_m2_parses']} only M2)",
            f"    char error        {pct(c['m3'])} vs M2 {pct(c['m2'])}, "
            f"need <= {pct(c['need'])} (x{CHAR_ERROR_RATIO}): "
            f"{'pass' if c['pass'] else 'FAIL'}; ratio 95 % [{boot['char_error_ratio_95'][0]:.3f}, "
            f"{boot['char_error_ratio_95'][1]:.3f}]",
        ]
    return "\n".join(lines)
