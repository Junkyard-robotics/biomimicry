"""Shell kit: parts are well-formed meshes, clearance is fitted, what still touches is listed."""

import json

import numpy as np

from biomimicry.shell import clearance, kit
from biomimicry.shell.clearance import Solid
from biomimicry.subjects import load_subject

Y, Z = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])


def _volume(m) -> float:
    v, f = m.vertices, m.faces
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def test_every_part_is_a_finite_mesh_facing_outwards():
    made = {
        "hinge_housing": kit.hinge_housing(Y, 0.05, 0.08),
        "hinge_housing_sided": kit.hinge_housing(Y, 0.05, 0.08, shift=0.02, both_faces=False),
        "gimbal_housing": kit.gimbal_housing(Y, np.array([1.0, 0, 0]), 0.06),
        "actuator": kit.actuator(Y, 0.03, 0.05, 0.07),
        "link_cover": kit.link_cover(np.zeros(3), -0.3 * Z, 0.05, 0.04, Y, 0.004),
        "head_module": kit.head_module(np.zeros(3), np.array([0.3, 0, 0]), 0.06, Y),
        "trunk_module": kit.trunk_module(
            np.array([0.5, 0, 0]), np.array([-0.5, 0, 0]), 0.15, 0.12, 0.006, Y, True
        ),
        "chain_segments": kit.chain_segments(np.zeros(3), np.array([-0.4, 0, 0]), 0.03, Y),
        "foot_pad": kit.foot_pad(np.zeros(3), Z, 0.03),
    }
    assert {n.replace("_sided", "") for n in made} == set(kit.PARTS)
    for name, pieces in made.items():
        for piece in pieces:
            assert np.isfinite(piece.mesh.vertices).all(), name
            assert piece.mesh.faces.max() < len(piece.mesh.vertices), name
            assert _volume(piece.mesh) > 0, f"{name}{piece.tag} is inside out or open"
            assert piece.material in kit.MATERIALS


def test_link_cover_is_two_plates_with_a_seam_inside_its_radius():
    a, b = np.zeros(3), np.array([0.0, 0.0, -0.3])
    plates = kit.link_cover(a, b, 0.05, 0.04, np.array([1.0, 0, 0]), 0.006)
    sides = sorted(float(np.sign(p.mesh.vertices[:, 1].mean())) for p in plates)
    assert sides == [-1.0, 1.0]
    for piece in plates:
        assert np.abs(piece.mesh.vertices[:, 1]).min() >= 0.003 - 1e-9  # half the seam on each side
        radial = np.linalg.norm(piece.mesh.vertices[:, :2], axis=1)
        assert (
            radial.max() <= 0.05 + 1e-9
        )  # inside the capsule that stands for it in the clearance fit


def test_sided_hinge_housing_has_one_marked_face_looking_outwards():
    pieces = kit.hinge_housing(Y, 0.05, 0.08, shift=0.016, both_faces=False)
    marks = [p for p in pieces if p.kind == "axis_mark"]
    assert len(marks) == 1 and marks[0].mesh.vertices[:, 1].mean() > 0.04


def _motion(K=8):
    eye = np.tile(np.eye(3), (K, 1, 1))
    Rw = {"a": eye, "b": eye, "c": eye}
    approach = np.linspace(0.3, 0.1, K)
    pw = {
        "a": np.zeros((K, 3)),
        "b": np.stack([np.zeros(K), approach, np.zeros(K)], 1),
        "c": np.zeros((K, 3)),
    }
    return Rw, pw


def test_clearance_shrinks_two_parts_until_the_gap_holds():
    Rw, pw = _motion()
    a = Solid("a", "a", np.zeros(3), Z * 0.2, 0.06)
    b = Solid("b", "b", np.zeros(3), Z * 0.2, 0.06)
    exceptions, smallest = clearance.fit([a, b], Rw, pw, 0.005)
    assert not exceptions and smallest >= 0.005 - 1e-9
    assert (
        a.scale < 1
        and b.scale < 1
        and a.radius * a.scale + b.radius * b.scale <= 0.1 - 0.005 + 1e-9
    )


def test_parts_at_their_floor_that_still_touch_are_listed_with_the_phase():
    Rw, pw = _motion()
    a = Solid("a", "a", np.zeros(3), Z * 0.2, 0.12, floor=0.9)
    b = Solid("b", "b", np.zeros(3), Z * 0.2, 0.12, floor=0.9)
    exceptions, smallest = clearance.fit([a, b], Rw, pw, 0.005)
    assert smallest < 0 and len(exceptions) == 1
    assert (
        exceptions[0]["a"] == "a"
        and exceptions[0]["b"] == "b"
        and exceptions[0]["at_cycle"] == 0.875
    )
    assert abs(exceptions[0]["depth_m"] - (0.12 * 0.9 * 2 - 0.1)) < 1e-4


def test_joined_parts_are_not_judged_and_untouched_parts_keep_their_size():
    Rw, pw = _motion()
    a = Solid("a", "a", np.zeros(3), Z * 0.2, 0.12, joined={"b"})
    b = Solid("b", "b", np.zeros(3), Z * 0.2, 0.12)
    far = Solid("c", "c", np.array([2.0, 0, 0]), np.array([2.0, 0, 0.2]), 0.1)
    exceptions, _ = clearance.fit([a, b, far], Rw, pw, 0.005)
    assert not exceptions and a.scale == b.scale == far.scale == 1.0


def test_a_chassis_slims_to_let_a_part_pass_beside_it():
    Rw, pw = _motion()
    pw["b"][:, 1] += 0.02  # the limb passes 0.12 from the spine at its closest
    chassis = Solid(
        "a",
        "a",
        np.array([-0.5, 0, 0]),
        np.array([0.5, 0, 0]),
        0.2,
        floor=0.4,
        box=np.array([0.6, 0.2, 0.2]),
    )
    limb = Solid("b", "b", np.zeros(3), -Z * 0.3, 0.03, floor=0.9)
    exceptions, smallest = clearance.fit([chassis, limb], Rw, pw, 0.004)
    assert not exceptions and smallest >= 0.004 - 1e-9
    assert chassis.scale < 1.0 and 0.2 * chassis.scale + 0.03 * limb.scale <= 0.12 - 0.004 + 1e-9


def test_subject_config_maps_covers_and_joint_types_to_kit_parts():
    plan = load_subject("quadruped").shell_kit
    used = {*plan["covers"].values(), *plan["joints"].values()}
    assert used <= set(kit.PARTS)
    assert {l.cover for l in load_subject("quadruped").links} <= set(plan["covers"])


def test_shell_of_a_project_is_kit_parts_with_a_clearance_record(project_c):
    shell = json.loads((project_c / "shell.json").read_text())
    kinds = {c["kind"] for c in shell["covers"]}
    assert {
        "trunk",
        "limb",
        "housing",
        "gimbal",
        "foot_pad",
        "segment",
        "actuator",
        "axis_mark",
        "sensor",
    } <= kinds
    assert all(c["part"] in kit.PARTS for c in shell["covers"])
    assert all(
        c["status"] == "concept" and c["mass_role"] == "none" and c["collision_role"] == "none"
        for c in shell["covers"]
    )
    assert all(
        c["joint"] for c in shell["covers"] if c["kind"] in ("housing", "gimbal", "actuator")
    )
    assert shell["clearance_m"] > 0 and shell["smallest_gap_m"] is not None
    # an exception is listed on both parts, with its phase
    for x in shell["overlap_pairs"]:
        assert 0 <= x["at_cycle"] < 1 and x["depth_m"] > 0
        assert any(x["b"] in c["overlaps"] for c in shell["covers"] if c["id"].startswith(x["a"]))
    report = json.loads((project_c / "reports" / "shell.json").read_text())
    gate = next(g for g in report["gates"] if g["id"] == "interpenetration")
    assert (gate["status"] == "ok") == (not shell["overlap_pairs"]) and gate["value"] == len(
        shell["overlap_pairs"]
    )
