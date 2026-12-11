"""Restricted benchmark sets stay outside the repository (V16); inventory and attribution exist (V14, V15)."""

import re
from pathlib import Path

import pytest
import yaml

from biomimicry.datasets import restricted

ROOT = Path(__file__).resolve().parents[1]
PLANTED = ROOT / "tests" / "fixtures" / "leak" / "planted.txt"


def test_repository_holds_no_restricted_file(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "JY_BIO_DATA", str(tmp_path)
    )  # the committed list alone, as on the build server
    assert restricted.leak_check(ROOT) == []


def test_leak_check_fails_on_a_planted_file(monkeypatch, tmp_path):
    folder = tmp_path / "someset"
    folder.mkdir()
    (folder / restricted.MANIFEST).write_text(f"{restricted.sha256(PLANTED)}  frames/0001.png\n")
    monkeypatch.setenv("JY_BIO_DATA", str(tmp_path))
    hits = restricted.leak_check(ROOT)
    assert [h["file"] for h in hits] == ["tests/fixtures/leak/planted.txt"]


def test_absent_set_gives_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("JY_BIO_DATA", str(tmp_path))
    with pytest.raises(restricted.RestrictedDataMissing, match="jy-bio data fetch mvsydog"):
        restricted.require("mvsydog")


def test_fetch_refuses_without_acceptance(monkeypatch, tmp_path):
    monkeypatch.setenv("JY_BIO_DATA", str(tmp_path))
    said = []
    result = restricted.fetch("3ddogs", accept_terms=False, say=said.append)
    assert result["status"] == "missing_data" and "may not be redistributed" in said[0]
    assert not any(tmp_path.iterdir())


def test_sample_rules_keep_ground_truth_and_bound_the_frames():
    state: dict = {}
    keep = restricted.SETS["mvsydog"].keep
    assert keep("dog1_walk/ms_3_50.bvh", 600_000, state)
    assert not keep("dog1_walk/sequence.0/step1.001.Depth_2.exr", 50_000, state)
    kept = [keep(f"dog1_walk/sequence.{i}/step1.001.png", 300_000, state) for i in range(15)]
    assert sum(kept) == 10
    state = {}
    keep = restricted.SETS["3ddogs"].keep
    assert keep("Data/Optical/x/optical_sync_align_d28_t3_b.txt", 10_000, state)
    kept = [keep(f"Data/RGBD/x/d30_t{i}a/Images/101/00001.png", 4_000_000, state) for i in range(8)]
    assert sum(kept) == 4


def test_v14_v15_inventory_and_attribution():
    inventory = (ROOT / "docs" / "reuse_inventory.md").read_text()
    for module in sorted((ROOT / "src" / "biomimicry").iterdir()):
        if module.is_dir() and module.name not in {"__pycache__", "compat", "contracts"}:
            assert re.search(rf"`{module.name}/", inventory), (
                f"{module.name}/ is not in the reuse inventory"
            )
    notice = (ROOT / "NOTICE").read_text()
    assert "Teardown" in notice and "three.js" in notice
    register = (ROOT / "docs" / "rights_register.md").read_text()
    assert all(word in register for word in ("Weights", "Training data", "Patents"))


def test_detector_leg_points_keep_their_checked_mapping():
    """The detector's three leg points are elbow, carpus, paw and stifle, hock, paw (checked on frames)."""
    config = yaml.safe_load((ROOT / "src/biomimicry/subjects/quadruped.yaml").read_text())
    mapping = config["detectors"]["superanimal_quadruped"]["map"]
    for side, s in (("left", "l"), ("right", "r")):
        assert mapping[f"front_{side}_thai"] == f"elbow_{s}"
        assert mapping[f"front_{side}_knee"] == f"wrist_{s}"
        assert mapping[f"back_{side}_thai"] == f"knee_{s}"
        assert mapping[f"back_{side}_knee"] == f"hock_{s}"
    assert not {"shoulder_l", "shoulder_r", "hip_l", "hip_r"} & set(mapping.values())
