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


def test_animated_glb_plays_the_fitted_cycle(project_a):
    """export/motion.glb: every body segment under one root, moved by one looped animation."""
    import json
    import struct

    import numpy as np

    data = (project_a / "export" / "motion.glb").read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and total == len(data)
    jlen, _ = struct.unpack_from("<I4s", data, 12)
    doc = json.loads(data[20 : 20 + jlen])
    blob = data[28 + jlen :]
    (anim,) = doc["animations"]
    links = [n for n in doc["nodes"] if "mesh" in n]
    (root,) = [n for n in doc["nodes"] if "children" in n]
    assert sorted(root["children"]) == list(range(len(links))) and doc["scenes"][0]["nodes"] == [
        len(links)
    ]
    assert len(anim["channels"]) == 2 * len(links)  # a translation and a rotation per segment

    def read(i):
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
        return np.frombuffer(blob, np.float32, acc["count"] * width, view["byteOffset"]).reshape(
            acc["count"], width
        )

    times = read(anim["samplers"][0]["input"])[:, 0]
    gait = json.loads((project_a / "gait.json").read_text())
    assert np.all(np.diff(times) > 0) and abs(times[-1] - gait["period_s"]["value"]) < 1e-4
    for ch in anim["channels"]:
        values = read(anim["samplers"][ch["sampler"]]["output"])
        assert len(values) == len(times) and np.allclose(
            values[0], values[-1], atol=1e-5
        )  # the loop closes
        if ch["target"]["path"] == "rotation":
            assert np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-4)
            assert np.all(
                np.sum(values[1:] * values[:-1], axis=1) > 0
            )  # no sign jump between samples


def test_hand_measured_link_lengths_are_fixed_and_set_the_scale(tmp_path):
    """A measured limb length replaces the estimate, sets the scale, and other dimensions are compared."""
    import warnings

    from tests_support import EXAMPLES

    from biomimicry import api
    from biomimicry.project import io

    project = tmp_path / "measured"
    api.init(project, media=EXAMPLES / "synth_dog", capture_set="a", force=True)
    req = io.read_yaml(project / "requirements.yaml")
    hand = {"value": None, "unit": "m", "provenance": "measured", "confidence": 0.9}
    req["known_dimensions"] = {
        "upper_arm_length_m": {**hand, "value": 0.2},
        "forearm_length_m": {**hand, "value": 0.25},
        "shoulder_height_m": {**hand, "value": 0.6},
    }
    io.write_yaml(project / "requirements.yaml", req)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        api.run(project, until="s1", past_gates=True)
    sk = io.read_json(project / "skeleton.json")
    links = {l["id"]: l["length_m"] for l in sk["links"] if l["length_m"]}
    for side in "lr":
        assert links[f"upper_arm_{side}"]["value"] == 0.2
        assert links[f"upper_arm_{side}"]["provenance"] == "measured"
        assert links[f"forearm_{side}"]["value"] == 0.25
    assert links["thigh_l"]["provenance"] != "measured"  # not given: stays an estimate
    assert sk["scale"]["provenance"] == "measured" and "hand-measured" in sk["scale_source"]
    numbers = next(s for s in io.read_json(project / "report.json")["steps"] if s["step"] == "s1")[
        "numbers"
    ]
    assert set(numbers["measured_links"]) == {
        "upper_arm_l",
        "upper_arm_r",
        "forearm_l",
        "forearm_r",
    }
    assert numbers["measured_dimensions_compared"]["shoulder_height"]["measured_m"] == 0.6
