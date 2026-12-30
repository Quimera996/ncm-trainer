"""The train-ready order copies are pinned against values computed with the data repo (ncm_m2_data.split.bucket,
ncm_m2_data.m3tok.order.rank), and the packer's re-rank puts manifests first and tests last."""

from __future__ import annotations

import pytest

from ncm_train.m3data.order import (
    PACK_RANKS,
    bucket,
    group_of,
    is_manifest_path,
    is_test_path,
    pack_rank,
    train_ready_rank,
)

# computed with ncm_m2_data.split.bucket (data repo, 2026-12-30)
BUCKETS = [
    (2027, "repo\nexample-owner/example-app", 0.6906141867416192),
    (2027, "repo\nalpha/beta", 0.3188840811666834),
    (0, "", 0.8099804779449096),
    (7, "doc\nwiki\nen/Article_1", 0.4613210136875911),
    (2028, "repo\nsome-user/some_gem", 0.570163555014149),
    (2027, "ünïcode/repo", 0.3825255918455668),
    (2027, "pass\n1\nrepo\nalpha/beta", 0.6603681335213963),
]

# computed with ncm_m2_data.m3tok.order.rank
TRAIN_READY_RANKS = {
    "config/routes.rb": 0, "config/routes/api.rb": 0, "engines/x/app/models/y.rb": 3, "lib/foo/config/z.rb": 7,
    "db/schema.rb": 2, "db/structure.sql": 2, "db/migrate/1.rb": 9, "spec/models/a_spec.rb": 8,
    "app/views/a.erb": 5, "Gemfile": 9, "test/x.rb": 8, "app/helpers/a.rb": 6, "app/controllers/a.rb": 4,
    "tests/a.py": 8,
}


@pytest.mark.parametrize(("seed", "group", "value"), BUCKETS)
def test_bucket_matches_the_data_repo(seed, group, value):
    assert bucket(seed, group) == value


@pytest.mark.parametrize(("path", "rank"), sorted(TRAIN_READY_RANKS.items()))
def test_train_ready_rank_matches_the_data_repo(path, rank):
    assert train_ready_rank(path) == rank


def test_group_of():
    assert group_of("a/b", "stack", "x.rb", True) == "repo\na/b"
    assert group_of(None, "stack", "x.rb", True) == "doc\nstack\nx.rb"
    assert group_of("a/b", "wiki", "x.txt", False) == "doc\nwiki\nx.txt"


@pytest.mark.parametrize("path", [
    "spec/models/user_spec.rb", "test/unit/a_test.rb", "tests/test_x.py", "lib/foo_spec.rb", "pkg/x_test.go",
    "src/__tests__/a.js", "src/a.test.ts", "src/a.spec.js", "test_util.py", "engines/e/spec/x.rb", "config/x_test.rb",
])
def test_tests(path):
    assert is_test_path(path)
    assert pack_rank(path) == PACK_RANKS.index("tests")


@pytest.mark.parametrize("path", ["app/models/user.rb", "lib/testing.rb", "spec_helper_notes.md", "contest/a.rb",
                                  "app/models/post_spec_helper.rb", "latest/x.rb"])
def test_not_tests(path):
    assert not is_test_path(path)


@pytest.mark.parametrize("path", ["Gemfile", "foo.gemspec", "package.json", "go.mod", "pyproject.toml", "README.md",
                                  "README", "readme.md", "Readme.rdoc", "engines/Gemfile", "sub/package.json"])
def test_manifests_first(path):
    assert is_manifest_path(path)
    assert pack_rank(path) == 0


def test_deep_manifests_are_not_moved_to_the_front():
    assert not is_manifest_path("a/b/package.json")
    assert pack_rank("a/b/package.json") == PACK_RANKS.index("other")


def test_rails_order():
    paths = ["spec/models/user_spec.rb", "lib/x.rb", "app/helpers/h.rb", "app/views/v.erb", "app/controllers/c.rb",
             "app/models/m.rb", "db/schema.rb", "config/application.rb", "config/routes.rb", "Gemfile", "bin/setup",
             "db/migrate/1.rb"]
    ranked = sorted(paths, key=lambda p: (pack_rank(p), p))
    assert ranked == ["Gemfile", "config/routes.rb", "config/application.rb", "db/schema.rb", "app/models/m.rb",
                      "app/controllers/c.rb", "app/views/v.erb", "app/helpers/h.rb", "lib/x.rb", "bin/setup",
                      "db/migrate/1.rb", "spec/models/user_spec.rb"]
