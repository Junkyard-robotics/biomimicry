"""The invariants V1-V13. Each test names the invariant it guards."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from biomimicry import api
from biomimicry.contracts.base import Provenance
from biomimicry.project import Project, StaleInput
from biomimicry.project.report import RESEARCH_ONLY

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "biomimicry"
JSON_FILES = [
    "skeleton.json",
    "motion.json",
    "gait.json",
    "kinematic_graph.json",
    "cameras.json",
    "shell.json",
    "signatures.json",
]


def copy_beside(project: Path, name: str) -> Path:
    """A working copy at the same depth, so the relative media path still holds."""
    work = project.parent / name
    shutil.copytree(project, work)
    return work


def walk(node, path=""):
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}.{i}")


def quantities(project: Path):
    for name in JSON_FILES:
        data = json.loads((project / name).read_text())
        for path, node in walk(data, name):
            if isinstance(node.get("provenance"), str) and not path.endswith(".arrays"):
                yield path, node


def test_v1_every_quantity_has_provenance_and_confidence(project_c):
    seen = 0
    for path, node in quantities(project_c):
        seen += 1
        assert node["provenance"] in set(Provenance), path
        if "value" in node:
            if node["value"] is None:
                continue  # unknown is null, and says so
            assert node.get("confidence") is not None, f"{path}: a known value needs a confidence"
        elif "confidence" in node:
            assert node["confidence"] is not None, path
    assert seen > 100
    graph = json.loads((project_c / "kinematic_graph.json").read_text())
    for joint in graph["joints"]:
        assert joint["confidence"] is not None and joint["provenance"]
        for c in joint["coordinates"]:
            assert c["confidence"] is not None and c["provenance"]
    requirements = yaml.safe_load((project_c / "requirements.yaml").read_text())
    assert requirements["mass_kg"] is None, "an unknown stays null, never 0"


def test_v2_rendered_sources_make_everything_synthetic(project_a, project_c):
    for project in (project_a, project_c):
        kinds = {node["provenance"] for path, node in quantities(project)}
        assert kinds <= {"synthetic", "designed"}, kinds
        covers = json.loads((project / "shell.json").read_text())["covers"]
        assert {c["provenance"] for c in covers} == {"designed"}


def test_v3_edit_invalidates_dependants_and_stale_files_are_refused(project_a):
    work = copy_beside(project_a, "v3")
    assert api.status(work)["steps"]["s3"]["status"] == "ok"
    result = api.set_value(work, "params.kinematics.harmonics", 5)
    assert "s3" in result["invalidated"] and "shell" in result["invalidated"]
    assert "s2a" not in result["invalidated"], "only dependants go stale"
    status = api.status(work)["steps"]
    assert status["s3"]["status"] == "not_run" and status["s2d"]["status"] == "ok"
    skeleton = json.loads((work / "skeleton.json").read_text())
    skeleton["schema_version"] = "0.1"
    (work / "skeleton.json").write_text(json.dumps(skeleton))
    with pytest.raises(StaleInput):
        Project(work).load("skeleton")


def test_v4_v5_viewer_reads_only_and_stays_offline(project_a, tmp_path):
    pytest.importorskip("playwright")
    before = Project(project_a).hash()
    try:
        result = api.view(project_a, out=tmp_path / "view", check=True)
    except Exception as exc:  # no browser installed on this machine
        if "Executable doesn't exist" in str(exc):
            pytest.skip("headless browser not installed: run `playwright install chromium`")
        raise
    checks = {c["id"]: c for c in result["checks"]}
    for name in (
        "hash_unchanged",
        "no_network_request",
        "no_console_error",
        "panel_numbers",
        "provenance_badges",
        "synthetic_marked",
        "tour_runs",
    ):
        assert checks[name]["ok"], checks[name]
    assert Project(project_a).hash() == before
    page = (tmp_path / "view" / "index.html").read_text()
    assert "<script src=" not in page and '<link rel="stylesheet"' not in page, (
        "everything is inlined"
    )
    assert (tmp_path / "view" / "index.html").stat().st_size < 15e6


def test_v6_no_subject_specific_value_in_the_code():
    subject = yaml.safe_load((SRC / "subjects" / "quadruped.yaml").read_text())
    ids = set()
    for _path, node in walk(subject):
        for key in ("id", "origin", "tip", "joint"):
            if isinstance(node.get(key), str):
                ids.add(node[key])
    # "head" and "trunk" are also the names of two cover kinds, which every subject class shares
    ids -= {
        "quadruped",
        subject.get("template_id"),
        "root",
        "hinge",
        "universal",
        "ball",
        "fixed",
        "head",
        "trunk",
    }
    assert len(ids) > 20
    literal = re.compile(r"""["'`]([a-z][a-z0-9_]*)["'`]""")
    found = {}
    for path in SRC.rglob("*"):
        if (
            path.suffix not in {".py", ".js", ".html"}
            or "vendor" in path.parts
            or "subjects" in path.parts
        ):
            continue
        hits = {m for m in literal.findall(path.read_text()) if m in ids}
        if hits:
            found[str(path.relative_to(SRC))] = sorted(hits)
    assert not found, f"subject ids hard-coded outside subjects/: {found}"
    thresholds = yaml.safe_load((SRC / "verify" / "thresholds.yaml").read_text())
    assert not any("synth" in str(k) or "dog" in str(k) for _p, n in walk(thresholds) for k in n), (
        "one set of thresholds for every example"
    )


# Files written before the kinematics step. They are byte-identical from one run to the next.
V7_STRICT = ("skeleton.json", "motion.json", "gait.json", "cameras.json", "capture.json", "motion.npz",
             "body.glb", "keypoints/side_left.npz", "fused.npz")  # fmt: skip
NUMBER = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


HASH = re.compile(r"sha256:[0-9a-f]{64}")


def _same_up_to_last_digit(name: str, one: bytes, two: bytes) -> str | None:
    """None when two outputs of the kinematics step agree apart from the last stored digit."""
    if name.endswith(".npz"):
        a, b = np.load(io.BytesIO(one)), np.load(io.BytesIO(two))
        for key in a.files:
            if key == "__meta__" or a[key].dtype.kind not in "fc":
                continue
            if a[key].shape != b[key].shape or not np.allclose(
                a[key], b[key], rtol=0, atol=1e-6, equal_nan=True
            ):
                return f"array {key} differs by more than 1e-6"
        return None
    if name.endswith(".glb"):
        from biomimicry.export import glb

        (_, a), (_, b) = glb.read(one), glb.read(two)
        if [n["name"] for n in a] != [n["name"] for n in b]:
            return "different nodes"
        for m, n in zip(a, b, strict=True):
            if m["faces"].shape != n["faces"].shape or not np.array_equal(m["faces"], n["faces"]):
                return f"faces of {m['name']} differ"
            if m["vertices"].shape != n["vertices"].shape or not np.allclose(
                m["vertices"], n["vertices"], rtol=0, atol=2e-5
            ):
                return f"vertices of {m['name']} differ by more than 2e-5 m"
        return None
    # a file that records the hashes of the files above differs wherever they do
    x, y = (HASH.sub("sha256:#", t.decode()) for t in (one, two))
    if NUMBER.sub("#", x) != NUMBER.sub("#", y):
        return "text differs outside the numbers"
    for u, v in zip(NUMBER.findall(x), NUMBER.findall(y), strict=True):
        # one unit of the last printed digit, or 2e-5 relative, whichever is larger
        digits = len(u.split(".")[1]) if "." in u and "e" not in u.lower() else 0
        unit = 10.0**-digits if digits else 0.0
        if u != v and abs(float(u) - float(v)) > max(1.01 * unit, 2e-5 * max(1.0, abs(float(u)))):
            return f"{u} against {v}"
    return None


def test_v7_same_inputs_give_identical_bytes(project_a, tmp_path):
    """Byte identity up to the motion step; agreement to the last stored digit after it.

    KNOWN GAP (docs/BLOCKED.md): the outputs of the kinematics step can differ in their last digit
    between two runs, because a BLAS routine gives different rounding for different memory
    positions of its input. Until that call is found and replaced, this test holds those files to
    the last-digit tolerance instead of byte identity. Do not widen the tolerance.
    """
    from tests_support import build

    again = build(tmp_path, "synth_dog", "a")
    names = [*JSON_FILES, "motion.npz", "kinematics.npz", "body.glb", "shell.glb", "robot.mjcf", "robot.urdf",
             "export/motion.bvh", "loops.json", "keypoints/side_left.npz", "fused.npz"]  # fmt: skip
    for name in names:
        one, two = (project_a / name).read_bytes(), (again / name).read_bytes()
        if one == two:
            continue
        assert name not in V7_STRICT, f"{name} differs between two runs"
        why = _same_up_to_last_digit(name, one, two)
        assert why is None, f"{name} differs between two runs beyond the last digit: {why}"


def test_v8_every_dependency_is_in_the_licence_list():
    text = (ROOT / "docs" / "licences.md").read_text().lower()
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = (
        meta["project"]["dependencies"]
        + meta["dependency-groups"]["dev"]
        + meta["project"]["optional-dependencies"]["browser"]
    )
    for dep in deps:
        name = re.split(r"[ @<>=!~\[]", dep, maxsplit=1)[0].lower()
        assert name in text, f"{name} is missing from docs/licences.md"
    assert "three.js" in text and "ffmpeg" in text
    assert (SRC / "viewer" / "vendor" / "THREE-LICENSE").exists()


def test_v9_no_model_weights_in_the_repository():
    weights = {
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".safetensors",
        ".h5",
        ".pb",
        ".tflite",
        ".bin",
        ".weights",
    }
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"],
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    assert [f for f in listed if Path(f).suffix.lower() in weights] == []


def test_v10_research_only_components_are_listed(project_a):
    report = json.loads((project_a / "report.json").read_text())
    assert report["research_only_components"] == [], (
        "the synthetic run uses no research-only component"
    )
    assert "superanimal_quadruped" in RESEARCH_ONLY
    from biomimicry.steps import s2a_keypoints

    assert "research_only" in Path(s2a_keypoints.__file__).read_text(), (
        "the keypoint step declares the detector it used"
    )
    assert "Research-only components used: none" in (project_a / "report.md").read_text()


def test_v11_wording(project_a, project_c):
    for project in (project_a, project_c):
        for name in ("report.md", "reports/explain.md"):
            text = (project / name).read_text()
            assert not re.search(r"\bvalidated\b", text, re.I), name
            assert not re.search(r"\bmeasured\b", text, re.I), (
                f"{name}: nothing was physically measured in a synthetic project"
            )
            for line in text.splitlines():
                if re.search(r"\blimits?\b", line, re.I):
                    assert re.search(r"\bnot\b|unknown", line, re.I), (
                        f"{name}: an observed range must not be called a limit: {line!r}"
                    )
        graph = json.loads((project / "kinematic_graph.json").read_text())
        keys = {k for _p, node in walk(graph) for k in node}
        assert not any("limit" in k for k in keys) and "observed_range_deg" in keys
        for kind in ("mjcf", "urdf"):
            xml = (project / f"robot.{kind}").read_text()
            assert "range=" not in xml and "<limit" not in xml, (
                f"{kind}: observed ranges are not exported as limits"
            )


def test_v12_library_through_its_public_api_only():
    users = [
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if re.search(r"^\s*(from|import) junkyard\b", p.read_text(), re.M)
    ]
    assert users == ["export/signatures.py"]
    assert [p.name for p in (SRC / "compat").glob("*.py")] == ["__init__.py"], (
        "no shim is needed with the pinned library"
    )


def test_v13_a_failed_gate_is_reported_not_hidden(project_a):
    work = copy_beside(project_a, "v13")
    api.set_value(work, "params.kinematics.foot_path_fraction", 1e-6)
    ran = api.run(work)
    assert ran["status"] == "failed_validation"
    api.verify(work)
    report = json.loads((work / "report.json").read_text())
    assert (
        report["status"] == "failed_validation" and "s3/foot_paths" in report["blocking_failures"]
    )
    steps = {s["step"]: s["status"] for s in report["steps"]}
    assert steps["s3"] == "failed_validation" and steps["shell"] == "not_run"
    assert "MISSED" in (work / "report.md").read_text()
    assert all(steps[s] == "not_available" for s in ("s4", "s5", "s6", "s7", "s8"))
