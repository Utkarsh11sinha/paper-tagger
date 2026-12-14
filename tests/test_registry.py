"""Tests for the model version registry (no trained models needed)."""
import json

import pytest

from shared.registry import list_versions, load_registry, register, resolve, set_production


def make_source(tmp_path, name="src"):
    src = tmp_path / name
    src.mkdir()
    (src / "model.bin").write_text("weights")
    return src


def info(val_f1, test_f1=0.5):
    return {"val_metrics": {"micro_f1": val_f1}, "test_metrics": {"micro_f1": test_f1}, "notes": "t"}


def test_first_version_becomes_production(tmp_path):
    vdir = tmp_path / "versions"
    name, promoted = register(vdir, make_source(tmp_path), info(0.6))
    assert (name, promoted) == ("v1", True)
    assert load_registry(vdir)["production"] == "v1"
    saved = json.loads((vdir / "v1" / "version.json").read_text())
    assert saved["version"] == "v1" and "created" in saved
    assert (vdir / "v1" / "model.bin").exists()


def test_only_better_versions_are_promoted(tmp_path):
    vdir = tmp_path / "versions"
    register(vdir, make_source(tmp_path, "a"), info(0.6))
    assert register(vdir, make_source(tmp_path, "b"), info(0.5)) == ("v2", False)
    assert load_registry(vdir)["production"] == "v1"
    assert register(vdir, make_source(tmp_path, "c"), info(0.7)) == ("v3", True)
    assert load_registry(vdir)["production"] == "v3"
    assert list_versions(vdir) == ["v1", "v2", "v3"]


def test_promote_always_and_never(tmp_path):
    vdir = tmp_path / "versions"
    register(vdir, make_source(tmp_path, "a"), info(0.6))
    assert register(vdir, make_source(tmp_path, "b"), info(0.1), promote="always") == ("v2", True)
    assert register(vdir, make_source(tmp_path, "c"), info(0.9), promote="never") == ("v3", False)
    assert load_registry(vdir)["production"] == "v2"


def test_resolve_and_rollback(tmp_path):
    vdir = tmp_path / "versions"
    register(vdir, make_source(tmp_path, "a"), info(0.6))
    register(vdir, make_source(tmp_path, "b"), info(0.7))
    assert resolve(vdir).name == "v2"            # production
    assert resolve(vdir, "latest").name == "v2"
    assert resolve(vdir, "v1").name == "v1"
    set_production(vdir, "v1")                   # roll back
    assert resolve(vdir).name == "v1"
    with pytest.raises(FileNotFoundError):
        resolve(vdir, "v9")
    with pytest.raises(FileNotFoundError):
        set_production(vdir, "../etc")
