"""Step 3 through the command line: the fitted model, its questions and its files."""

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from biomimicry.cli import app

ROOT = Path(__file__).resolve().parents[1]
TRUTH = json.loads((ROOT / "examples" / "synth_dog" / "truth" / "truth.json").read_text())
GOLDEN = json.loads((Path(__file__).parent / "golden" / "synth_dog_c.json").read_text())
cli = CliRunner()


def call(*args):
    result = cli.invoke(app, [*args, "--json"])
    return result.exit_code, json.loads(result.stdout)


def test_queries_and_tools(project_a):
    code, joints = call("query", str(project_a), "joints")
    assert code == 0, joints
    assert len(joints["joints"]) >= 12
    code, gait = call("query", str(project_a), "gait")
    assert gait["gait"]["period_s"]["provenance"] == "synthetic"
    code, amb = call("query", str(project_a), "ambiguities")
    assert amb["ambiguities"], "a single side view must list what it cannot see"
    code, fk = call("fk", str(project_a), "--phase", "0.25")
    assert code == 0 and len(fk["positions"]) > 10
    foot = next(iter(gait["gait"]["feet"]))
    code, ik = call(
        "ik",
        str(project_a),
        "--foot",
        foot,
        "--target",
        *[str(v) for v in fk["positions"][foot]],
        "--phase",
        "0.25",
    )
    assert code == 0 and ik["residual_m"] < 1e-4


def test_joint_types_from_four_views(project_c):
    graph = json.loads((project_c / "kinematic_graph.json").read_text())
    got = {j["id"]: j["type"] for j in graph["joints"]}
    legs = {k: v for k, v in TRUTH["joint_types"].items() if k in got}
    right = sum(got[k] == v for k, v in legs.items())
    assert right / len(legs) >= 0.9, {k: (got[k], v) for k, v in legs.items() if got[k] != v}
    assert graph["dof"] == GOLDEN["dof"]
    assert got == GOLDEN["joint_types"]


def test_golden_numbers(project_c):
    """Key numbers of the reference run, with room for round-off between machines."""
    gait = json.loads((project_c / "gait.json").read_text())
    skeleton = json.loads((project_c / "skeleton.json").read_text())
    np.testing.assert_allclose(gait["period_s"]["value"], GOLDEN["period_s"], rtol=2e-3)
    np.testing.assert_allclose(
        gait["stride_length_m"]["value"], GOLDEN["stride_length_m"], rtol=1e-2
    )
    lengths = {l["id"]: l["length_m"]["value"] for l in skeleton["links"] if l["length_m"]}
    for link, want in GOLDEN["bone_lengths_m"].items():
        np.testing.assert_allclose(lengths[link], want, rtol=1e-2, err_msg=link)


def test_compare_does_not_change_the_project(project_c):
    before = (project_c / "kinematic_graph.json").read_bytes()
    joint = next(k for k, v in GOLDEN["joint_types"].items() if v == "universal")
    code, result = call("compare", str(project_c), "--alt", f"{joint}=hinge")
    assert code == 0, result
    row = result["comparisons"][0]
    assert row["alternative"]["residual_deg"] > row["current"]["residual_deg"], (
        "one axis fits a two-axis joint worse"
    )
    assert (project_c / "kinematic_graph.json").read_bytes() == before


def test_simulation_files_load_and_replay(project_c):
    report = json.loads((project_c / "reports" / "s3.json").read_text())
    gates = {g["id"]: g for g in report["gates"]}
    for name in (
        "foot_paths",
        "mjcf_loads",
        "mjcf_replay",
        "urdf_pinocchio",
        "signatures",
        "ambiguity_report",
    ):
        assert gates[name]["status"] == "ok", gates[name]
    assert gates["mjcf_replay"]["value"] < 0.001
    code, out = call("export", str(project_c), "mjcf")
    assert code == 0 and out["artefacts"][0].endswith("robot.mjcf")
