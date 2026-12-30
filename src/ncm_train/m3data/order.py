"""Orders: the train-ready order (to merge and check the language streams) and the packer's order inside a repo.

The train-ready writer orders files by `sort_key` = (position, group, rank(path), path, source_index, shard, row):
`position = bucket(seed, group)`, `group` = "repo\\n<repo_id>" for grouped languages (English: one group per file).
`bucket` and the rank rules are copies of the data repo's (`split.bucket`, `m3tok.order`), pinned by tests against
values computed there.

Inside a repo the packer re-ranks (`pack_rank`): manifests (Gemfile, *.gemspec, package.json, go.mod, pyproject.toml,
README* (any case), at the repo root or one folder down), config/routes, the rest of config/, db/schema, app/models,
app/controllers, app/views, app/helpers, lib, everything else, and tests last (spec/, test/, tests/, __tests__/,
*_spec.rb, *_test.rb, test_*.py, *_test.go, *.test.*, *.spec.*)."""

from __future__ import annotations

import hashlib
import re

TRAIN_READY_ORDER_VERSION = 1


def bucket(seed: int, group: str) -> float:
    """A deterministic number in [0, 1) for the group (blake2b; copy of the data repo's `split.bucket`)."""
    digest = hashlib.blake2b(f"{seed}\n{group}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


# the train-ready rules (m3tok.order.RULES, ORDER_VERSION 1): the outermost matching directory decides
TRAIN_READY_RULES: list[tuple[str, re.Pattern]] = [
    ("routes", re.compile(r"(?:^|/)config/routes(?:\.rb$|/)")),
    ("config", re.compile(r"(?:^|/)config/")),
    ("db_schema", re.compile(r"(?:^|/)db/(?:schema|structure\.sql$)")),
    ("models", re.compile(r"(?:^|/)app/models/")),
    ("controllers", re.compile(r"(?:^|/)app/controllers/")),
    ("views", re.compile(r"(?:^|/)app/views/")),
    ("helpers", re.compile(r"(?:^|/)app/helpers/")),
    ("lib", re.compile(r"(?:^|/)lib/")),
    ("tests", re.compile(r"(?:^|/)(?:spec|test|tests)/")),
]
TRAIN_READY_OTHER = len(TRAIN_READY_RULES)
_RULE_INDEX = {name: i for i, (name, _) in enumerate(TRAIN_READY_RULES)}


def _first_rule(path: str, rules: list[tuple[str, re.Pattern]]) -> int | None:
    best: tuple[int, int] | None = None  # (match start, rule index)
    for index, (_, pattern) in enumerate(rules):
        match = pattern.search(path)
        if match is None:
            continue
        start = match.start() + (1 if match.group(0).startswith("/") else 0)
        if best is None or (start, index) < best:
            best = (start, index)
    return None if best is None else best[1]


def train_ready_rank(path: str) -> int:
    """The train-ready rank of a path inside its repo (copy of `m3tok.order.rank`)."""
    found = _first_rule(path, TRAIN_READY_RULES)
    return TRAIN_READY_OTHER if found is None else found


def group_of(repo_id: str | None, source: str, path: str, grouped: bool) -> str:
    """The packing group: the repo, or (ungrouped language / no repo) the file itself (copy of `m3tok.order`)."""
    if grouped and repo_id:
        return f"repo\n{repo_id}"
    return f"doc\n{source}\n{path}"


def stream_key(seed: int, group: str, path: str) -> tuple:
    """The train-ready sort key without its tie-breaks (source index, shard, row): the stream order of a language
    must be non-decreasing in it, and the stream order itself settles the ties."""
    return (bucket(seed, group), group, train_ready_rank(path), path)


# --------------------------------------------------------------------------------------------
# the packer's order inside a repo
# --------------------------------------------------------------------------------------------
_MANIFEST_RE = re.compile(
    r"^(?:[^/]+/)?(?:Gemfile|package\.json|go\.mod|pyproject\.toml|[^/]+\.gemspec|(?i:readme)(?:\.[^/]*)?)$"
)
_TEST_DIR_RE = re.compile(r"(?:^|/)(?:spec|test|tests|__tests__)/")
_TEST_NAME_RE = re.compile(r"(?:_spec\.rb|_test\.rb|_test\.go)$|^test_[^/]*\.py$|\.(?:test|spec)\.[^/]+$")

PACK_RANKS = ["manifest", "routes", "config", "db_schema", "models", "controllers", "views", "helpers", "lib",
              "other", "tests"]
PACK_MANIFEST = 0
PACK_OTHER = PACK_RANKS.index("other")
PACK_TESTS = PACK_RANKS.index("tests")


def is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return _TEST_DIR_RE.search(path) is not None or _TEST_NAME_RE.search(name) is not None


def is_manifest_path(path: str) -> bool:
    return _MANIFEST_RE.match(path) is not None


def pack_rank(path: str) -> int:
    """The packer's rank of a path inside its repo (PACK_RANKS): tests last, manifests first, then the train-ready
    rules (outermost directory decides) for config/routes .. lib, everything else before the tests."""
    if is_test_path(path):
        return PACK_TESTS
    if is_manifest_path(path):
        return PACK_MANIFEST
    found = _first_rule(path, TRAIN_READY_RULES[: _RULE_INDEX["tests"]])
    return PACK_OTHER if found is None else found + 1
