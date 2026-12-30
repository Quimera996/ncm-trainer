"""M3 data: reading the train-ready token chunks and packing them into repo-level training sequences.

* `trainready`: streaming reads of one language / split of the train-ready data (zstd token chunks, offsets, index
  parquets, `manifest.json` with SHA-256 checks), from a local folder or over SSH (`source`).
* `order`: the train-ready order (`bucket`, `train_ready_rank`, `sort_key`) and the packer's order inside a repo.
* `bpe`: the 32k BPE's encode (upstream's algorithm), for the path headers.
* `packer`: repo items (re-rank, path headers, separators, cap) and the greedy sequence packer with doc ids.
* `pipeline`: the pre-pass, the merge of the language streams per repo, the passes and mix, the packed output.
* `packed`: the packed output format (writer with resume, reader with 2k pieces and the raw stream).

Design: `research/m3-trainer-design.md` sections 2 and 4 (internal)."""
