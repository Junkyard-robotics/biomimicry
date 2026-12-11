"""Synthetic ground truth: built from a recipe, the same every time, and consistent with itself."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from biomimicry import api
from biomimicry.subjects import load_subject

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ["synth_dog", "synth_longleg"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_truth_is_reproducible(example, tmp_path):
    for name in ("one", "two"):
        api.synth(ROOT / "examples" / example, out=tmp_path / name, render=False)
    files = sorted(
        p.relative_to(tmp_path / "one") for p in (tmp_path / "one").rglob("*") if p.is_file()
    )
    assert len(files) >= 10
    for rel in files:
        assert (tmp_path / "one" / rel).read_bytes() == (tmp_path / "two" / rel).read_bytes(), rel
    # the committed answer is this recipe's answer (round-off may differ between machines)
    for rel in ("truth/cycle.npz", "truth/c.npz"):
        with (
            np.load(tmp_path / "one" / rel) as new,
            np.load(ROOT / "examples" / example / rel) as old,
        ):
            assert set(new.files) == set(old.files)
            for key in new.files:
                if new[key].dtype.kind == "f":
                    np.testing.assert_allclose(
                        new[key], old[key], atol=1e-6, err_msg=f"{rel}:{key}"
                    )


@pytest.mark.parametrize("example", EXAMPLES)
def test_truth_is_consistent(example):
    folder = ROOT / "examples" / example
    truth = json.loads((folder / "truth" / "truth.json").read_text())
    with np.load(folder / "truth" / "cycle.npz") as d:
        positions, names = d["positions"], truth["keypoints"]
    assert positions.shape[1] == len(names) and np.isfinite(positions).all()
    # rigid links: every bone keeps its length over the cycle
    bones = {link: (a, b) for link, a, b in load_subject("quadruped").bones()}
    for bone, length in truth["bone_lengths_m"].items():
        a, b = bones[bone]
        seen = np.linalg.norm(positions[:, names.index(a)] - positions[:, names.index(b)], axis=-1)
        assert np.abs(seen - length).max() < 1e-6, bone
    assert set(truth["joint_types"].values()) <= {"fixed", "hinge", "universal", "ball"}
    listed = {s["file"] for s in yaml.safe_load((folder / "sources.yaml").read_text())["sources"]}
    assert all((folder / f).exists() for f in listed), "every listed clip is rendered"


def test_examples_differ():
    a, b = (
        json.loads((ROOT / "examples" / e / "truth" / "truth.json").read_text()) for e in EXAMPLES
    )
    ratios = [b["bone_lengths_m"][k] / a["bone_lengths_m"][k] for k in a["bone_lengths_m"]]
    assert max(ratios) / min(ratios) > 1.2, (
        "the second subject has other proportions, not another size"
    )
    assert abs(a["gait"]["period_s"] - b["gait"]["period_s"]) > 0.05
