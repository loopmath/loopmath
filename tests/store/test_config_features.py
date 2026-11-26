"""The `[features]` config root: set, validate, read back."""

from __future__ import annotations


import pytest

from loopmath.store import config as C


def test_coerce_feature_keys():
    assert C.coerce("features.min_tasks", "3") == 3
    assert C.coerce("features.domain.values", "web, cli") == ["web", "cli"]
    assert C.coerce("features.n.edges", "100, 1000") == [100.0, 1000.0]
    assert C.coerce("features.grid.kind", "Bool") == "bool"
    assert C.coerce("features.domain", '{"values": ["web"]}') == {"values": ["web"]}
    assert C.coerce("features.domain", "null") is None
    for key, value in (("features.min_tasks", "0"), ("features.min_tasks", "two"), ("features.domain", "web"),
                       ("features.domain", '{"kind": "enum"}'), ("features.n.edges", "a, b"),
                       ("features.domain.colour", "red")):
        with pytest.raises(C.ConfigError):
            C.coerce(key, value)


def test_set_reverts_a_bad_declaration(tmp_path):
    conf = C.Config(tmp_path / "config.toml")
    conf.set("features.domain.values", ["web", "cli"])
    assert conf.features().specs["domain"].values == ("web", "cli")
    with pytest.raises(C.ConfigError, match="set the whole table"):
        conf.set("features.n.kind", "number")
    assert "n" not in conf.data["features"]
    with pytest.raises(C.ConfigError, match="task type"):
        conf.set("features.domain.types", ["chore"])
    assert conf.data == {"features": {"domain": {"values": ["web", "cli"]}}}
    conf.set("features.n", {"kind": "number", "edges": [1, 10], "labels": ["a", "b", "c"]})
    conf.save()
    again = C.Config.load(tmp_path / "config.toml")
    assert again.features().to_json() == conf.features().to_json()
    assert again.features().normalize({"n": "5"}) == {"n": "b"}


def test_bad_file_raises_on_read(tmp_path):
    (tmp_path / "config.toml").write_text('[features.size]\nvalues = ["a"]\n')
    with pytest.raises(C.ConfigError, match="built-in"):
        C.Config.load(tmp_path / "config.toml").features()
