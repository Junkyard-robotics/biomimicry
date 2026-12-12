"""``jy-bio verify``: consistency gates for every project, truth gates for synthetic ones."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from biomimicry.contracts import Gate, Status
from biomimicry.contracts.models import StepReport
from biomimicry.fit import rotations as rot
from biomimicry.project import Project, io
from biomimicry.project.store import FILES
from biomimicry.steps.common import skeleton_subject
from biomimicry.steps.s3_kinematics import load_model

HERE = Path(__file__).parent


def thresholds() -> dict[str, dict]:
    return io.read_yaml(HERE / "thresholds.yaml")


def _wrap(x):
    return (np.asarray(x) + 0.5) % 1.0 - 0.5


class Book:
    def __init__(self, mode: str):
        self.mode, self.gates, self.numbers, self.notes = mode, [], {}, []
        self.table = thresholds()

    def limit(self, key: str) -> tuple[float | None, bool]:
        row = self.table[key]
        value, blocking = row["value"], row.get("blocking", False)
        if isinstance(value, dict):
            value = value.get(self.mode)
        if isinstance(blocking, dict):
            blocking = blocking.get(self.mode, False)
        return value, bool(blocking)

    def add(self, key: str, title: str, value: float | None, *, higher_is_better: bool = False, unit: str | None = None,
            detail: str | None = None, gate_id: str | None = None) -> None:  # fmt: skip
        limit, blocking = self.limit(key)
        if value is None or not np.isfinite(value):
            self.gates.append(
                Gate(
                    id=gate_id or key,
                    title=title,
                    status=Status.missing_data,
                    blocking=blocking,
                    detail=detail or "no value could be computed",
                )
            )
            return
        value = float(value)
        if limit is None:  # reported for this mode, no threshold in the plan
            self.gates.append(
                Gate(
                    id=gate_id or key,
                    title=title,
                    status=Status.ok,
                    value=round(value, 5),
                    threshold="reported",
                    unit=unit,
                    detail=detail,
                )
            )
            return
        ok = value >= limit if higher_is_better else value <= limit
        self.gates.append(Gate(id=gate_id or key, title=title, status=Status.ok if ok else Status.failed_validation, blocking=blocking,
                               value=round(value, 5), threshold=f"{'>=' if higher_is_better else '<='} {limit}", unit=unit, detail=detail))  # fmt: skip


def _sagittal(P: np.ndarray, names: list[str], subject, keypoint: str) -> np.ndarray:
    """Angle in the x-z plane between the bone leaving ``keypoint`` and the bone arriving at it."""
    link = next(l for l in subject.links if l.origin == keypoint)
    child = P[:, names.index(link.tip)] - P[:, names.index(link.origin)]
    parent = subject.link(link.parent)
    if parent.parent is None:
        fore = np.mean([P[:, names.index(k)] for k in subject.reference[0]], axis=0)
        hind = np.mean([P[:, names.index(k)] for k in subject.reference[1]], axis=0)
        ref = fore - hind
    else:
        ref = P[:, names.index(parent.tip)] - P[:, names.index(parent.origin)]
    return np.unwrap(np.arctan2(child[:, 2], child[:, 0]) - np.arctan2(ref[:, 2], ref[:, 0]))


def _abduction(P: np.ndarray, R_root: np.ndarray, names: list[str], link) -> np.ndarray:
    d = rot.unit(P[:, names.index(link.tip)] - P[:, names.index(link.origin)])
    local = np.einsum("kji,kj->ki", R_root, d)
    return np.arctan2(local[:, 1], np.hypot(local[:, 0], local[:, 2]))


def consistency(project: Project, book: Book) -> None:
    """Gates that need no known answer."""
    bad = []
    for kind in FILES:
        if project.exists(kind):
            try:
                project.load(kind)
            except Exception as exc:
                bad.append(f"{kind}: {type(exc).__name__}")
    state = (
        io.read_json(project.path("runs/state.json"))
        if project.path("runs/state.json").exists()
        else {}
    )
    hashed = bool(state.get("steps")) and all(v.get("input_hash") for v in state["steps"].values())
    reports = [io.read_json(p) for p in sorted(project.path("reports").glob("s*.json"))]
    statuses = all(r.get("status") for r in reports) and bool(reports)
    ok = not bad and hashed and statuses
    book.gates.append(Gate(id="contracts", title="Schemas validate; inputs hashed; statuses set", status=Status.ok if ok else Status.failed_validation,
                           blocking=True, value=len(reports), detail="; ".join(bad) or None))  # fmt: skip
    if not project.path("motion.npz").exists():
        return
    sk = project.load("skeleton")
    subject, rest, names = skeleton_subject(sk)
    motion = project.load_arrays("motion.npz")
    X = motion["positions"]
    L_ref = float(sk.reference_length_m.value)
    cv = [
        float(np.std(seg) / np.mean(seg))
        for seg in (
            np.linalg.norm(X[:, names.index(b)] - X[:, names.index(a)], axis=-1)
            for _, a, b in subject.bones()
        )
    ]
    book.add(
        "bone_stability",
        "Bone-length variation over the cycle (worst bone)",
        max(cv),
        detail=f"median {np.median(cv):.4f}",
    )
    cams = project.load("cameras")
    for c in cams.cameras:
        if c.reprojection_rms is not None:
            book.add("reprojection", f"Reprojection of the fused cycle, view {c.view} (share of body length)", c.reprojection_rms,
                     gate_id=f"reprojection_{c.view}", detail=f"source provenance: {c.provenance}")  # fmt: skip
    s1 = (
        io.read_json(project.path("reports/s1.json"))
        if project.path("reports/s1.json").exists()
        else {}
    )
    check = s1.get("numbers", {}).get("scale_check")
    if check:
        book.add(
            "scale_check",
            f"Scale against the known {check['dimension']}",
            abs(check["estimated_over_known"] - 1.0),
        )
    del L_ref


def against_truth(project: Project, truth_dir: Path, book: Book) -> None:
    mode = book.mode
    truth = io.read_json(truth_dir / "truth.json")
    T, _ = io.read_npz(truth_dir / "cycle.npz")
    tset = io.read_json(truth_dir / f"{project.file.capture_set}.json")
    sk = project.load("skeleton")
    subject, rest, names = skeleton_subject(sk)
    t_names = list(truth["keypoints"])
    t_idx = [t_names.index(n) for n in names]
    BL = float(truth["body_length_m"])
    motion = project.load_arrays("motion.npz")
    K = len(motion["positions"])
    if len(T["positions"]) != K:
        book.notes.append("truth and project use different numbers of samples; truth gates skipped")
        return
    P = motion["positions"] - motion["root_position"][:, None]
    c_idx = [names.index(k) for k in subject.root.points]
    P = P - P[:, c_idx].mean(1, keepdims=True)
    Pt = T["positions"][:, t_idx]
    Pt = Pt - Pt[:, c_idx].mean(1, keepdims=True)
    legs = [l for e in subject.end_effectors for l in subject.chain(e)]

    # bone lengths
    est = {l.id: float(l.length_m.value) for l in sk.links if l.length_m is not None}
    rel = {
        l: abs(est[l] / truth["bone_lengths_m"][l] - 1.0)
        for l in est
        if l in truth["bone_lengths_m"]
    }
    leg_rel = {l.id: rel[l.id] for l in legs if l.id in rel}
    worst = max(leg_rel, key=leg_rel.get)
    others = {k: round(v, 3) for k, v in rel.items() if k not in leg_rel}
    book.add("bone_length", "Bone-length recovery, leg bones (worst, share of true length)", leg_rel[worst],
             detail=f"worst: {worst}; other bones: {others}" + ("; lengths compared in the image plane of the side view" if mode == "A" else ""))  # fmt: skip
    # positions
    err = np.linalg.norm(P - Pt, axis=-1) / BL
    book.add("position_error", "3D joint position error over the cycle (median, share of body length)", float(np.median(err)),
             detail=f"95th percentile {np.percentile(err, 95):.4f}; per axis mean abs {np.round(np.mean(np.abs(P - Pt), (0, 1)) / BL, 4).tolist()}")  # fmt: skip
    # sagittal angles
    worst_angle, detail = 0.0, {}
    for label, kps in subject.named_joints.items():
        for kp in kps:
            if kp not in names:
                continue
            d = np.degrees(_sagittal(P, names, subject, kp) - _sagittal(Pt, names, subject, kp))
            d = (d + 180) % 360 - 180
            detail[kp] = round(float(np.sqrt(np.mean(d**2))), 2)
            worst_angle = max(worst_angle, detail[kp])
    book.add(
        "sagittal_angle",
        "Sagittal joint-angle error (worst named joint, RMS)",
        worst_angle,
        unit="deg",
        detail=str(detail),
    )
    # abduction
    R_est, R_tru = rot.exp(motion["root_rotation"]), T[f"rot__{subject.root.id}"]
    ab = {}
    for link in subject.links:
        if link.parent == subject.root.id and any(link.id == l.id for l in legs):
            d = np.degrees(_abduction(P, R_est, names, link) - _abduction(Pt, R_tru, names, link))
            ab[link.id] = round(float(np.sqrt(np.mean(d**2))), 2)
    if ab:
        book.add("abduction_angle", "Out-of-plane (abduction) angle error (worst leg, RMS)", max(ab.values()), unit="deg",
                 detail=str(ab) + ("; held by the template in a single view" if mode == "A" else ""))  # fmt: skip
    # phase
    mmeta = project.load("motion")
    anchor = []
    for v in mmeta.views:
        tv = tset["views"][v.view]
        anchor.append(float(_wrap(tv["start_phase"] + v.cycle_start_s / tv["period_s"])))
    anchor = np.array(anchor)
    mean_anchor = float(np.angle(np.mean(np.exp(2j * np.pi * anchor))) / (2 * np.pi))
    if len(anchor) > 1 and mode == "C":
        book.add("phase_alignment", "Phase alignment between views (worst view, share of the cycle)", float(np.abs(_wrap(anchor - mean_anchor)).max()),
                 detail=f"per view: {dict(zip([v.view for v in mmeta.views], np.round(_wrap(anchor - mean_anchor), 4).tolist(), strict=True))}")  # fmt: skip
    # cameras
    if mode == "C":
        cams = project.load("cameras")
        worst_cam, detail = 0.0, {}
        for c in cams.cameras:
            tv = tset["views"][c.view]
            if abs(tv["elevation_deg"]) < 60:
                d = abs((c.azimuth_deg - tv["azimuth_deg"] + 180) % 360 - 180)
            else:  # near the vertical the azimuth means little: compare the viewing directions
                d = float(
                    np.degrees(
                        rot.angle_between(np.array(c.rotation)[2], np.array(tv["rotation"])[2])
                    )
                )
            detail[c.view] = round(float(d), 2)
            worst_cam = max(worst_cam, d)
        book.add(
            "camera_azimuth",
            "Camera pose recovery (worst view)",
            worst_cam,
            unit="deg",
            detail=str(detail),
        )
    # gait
    gait = project.load("gait")
    per = max(abs(v.period_s / tset["views"][v.view]["period_s"] - 1.0) for v in mmeta.views)
    book.add("gait_period", "Gait period (worst view, relative error)", per)
    tg = truth["gait"]
    ref = gait.reference_foot
    timing = {}
    for foot, fg in gait.feet.items():
        if fg.touchdown_cycle.value is None:
            timing[foot] = None
            continue
        td_true = tg["touchdown_cycle"][foot] - tg["touchdown_cycle"][ref]
        td = float(fg.touchdown_cycle.value) - float(gait.feet[ref].touchdown_cycle.value)
        lo = float(fg.liftoff_cycle.value) - float(gait.feet[ref].touchdown_cycle.value)
        timing[foot] = max(
            abs(float(_wrap(td - td_true))), abs(float(_wrap(lo - (td_true + tg["duty_factor"]))))
        )
    known = [v for v in timing.values() if v is not None]
    timing_err = max([*known, abs(mean_anchor)]) if len(known) == len(timing) else None
    book.add("contact_timing", "Contact timing (worst touchdown or lift-off, share of the cycle)", timing_err,
             detail=f"per foot: { {k: None if v is None else round(v, 4) for k, v in timing.items()} }; cycle start against truth: {mean_anchor:+.4f}")  # fmt: skip
    # joint types and axes
    if project.path("kinematic_graph.json").exists():
        graph = project.load("kinematic_graph")
        model, cyc = load_model(project)
        Rw, _ = model.fk(cyc["root_position"], cyc["root_rotation"], cyc["q"])
        leg_joints = {l.joint for l in legs}
        right, wrong, axis_err, plane_err = 0, {}, {}, {}
        for j in graph.joints:
            if j.id not in leg_joints:
                continue
            want = truth["joint_types"][j.id]
            seen = "hinge" if (mode == "A" and want == "universal") else want
            if j.type in (seen, want):
                right += 1
            else:
                wrong[j.id] = f"{j.type} (true: {want})"
                continue
            mj = next(m for m in model.joints if m.id == j.id)
            cur = Rw[mj.parent] @ mj.home
            ta = T[f"axis__{j.id}"]
            qj = cyc["q"][:, model.slices[j.id]]
            world = []
            for i in range(len(mj.axes)):
                w = np.einsum("kij,j->ki", cur, mj.axes[i])
                world.append(w)
                cur = cur @ rot.axis_rot(mj.axes[i], qj[:, i])
                axis_err[f"{j.id}:{i}"] = round(
                    min(
                        float(np.degrees(np.mean(rot.angle_between(w, ta[:, t], axial=True))))
                        for t in range(ta.shape[1])
                    ),
                    2,
                )
            if len(world) == 2 and ta.shape[1] == 2:
                # the direction about which the joint does not turn: well posed even when the two axes are not
                plane_err[j.id] = round(
                    float(
                        np.degrees(
                            np.mean(
                                rot.angle_between(
                                    np.cross(world[0], world[1]),
                                    np.cross(ta[:, 0], ta[:, 1]),
                                    axial=True,
                                )
                            )
                        )
                    ),
                    2,
                )
        book.add("joint_type", "Joint type recovery (share of leg joints)", right / max(len(leg_joints), 1), higher_is_better=True,
                 detail=(f"wrong: {wrong}" if wrong else "all correct") + ("; a single side view cannot show the second axis of a two-axis joint: hinge and two-axis both count" if mode == "A" else ""))  # fmt: skip
        if axis_err:
            vals = np.array(list(axis_err.values()))
            book.add("joint_axis", "Joint axis recovery (worst axis of correctly typed leg joints)", float(vals.max()), unit="deg",
                     detail=f"median {np.median(vals):.2f}; over 10 deg: { {k: v for k, v in axis_err.items() if v > 10} }")  # fmt: skip
        book.numbers["axis_error_deg"] = axis_err
        book.numbers["axis_plane_error_deg"] = plane_err
        # What the axis fit is given: the rotation of each two-axis link relative to its parent, from
        # step 2, against the true one. An axis moves by about ten times this error when the smaller
        # of the two ranges is 10 to 15 degrees (docs/verification.md), so the number is reported
        # next to the axis error to tell a poor fit from poor input.
        link_ids = [l.id for l in subject.links]
        rv = motion["link_rotation"]
        given = {}
        for link in subject.links:
            if link.parent is None or truth["joint_types"].get(link.joint) != "universal":
                continue
            if f"rot__{link.id}" not in T or f"rot__{link.parent}" not in T:
                continue
            est = np.einsum(
                "kji,kjl->kil",
                rot.exp(rv[:, link_ids.index(link.parent)]),
                rot.exp(rv[:, link_ids.index(link.id)]),
            )
            true = np.einsum("kji,kjl->kil", T[f"rot__{link.parent}"], T[f"rot__{link.id}"])
            bone = rot.unit(rest[link.tip] - rest[link.origin])
            r = rot.log(np.einsum("kji,kjl->kil", true, est))
            roll = r @ bone
            bend = r - roll[:, None] * bone
            given[link.joint] = {"bend_rms": round(float(np.degrees(np.sqrt(np.mean(np.sum(bend**2, -1))))), 2),
                                 "roll_rms": round(float(np.degrees(np.sqrt(np.mean(roll**2)))), 2)}  # fmt: skip
        book.numbers["relative_rotation_error_deg"] = given
        # Combined rotation of the two-axis joints: the fitted model's rotation of the child against
        # its parent, compared with the true one. The two axes of such a joint are not well posed one
        # by one when one range is small; their combined rotation is. Roll about the bone is left out:
        # positions do not show it.
        combined = {}
        for link in subject.links:
            if link.parent is None or truth["joint_types"].get(link.joint) != "universal":
                continue
            if f"rot__{link.id}" not in T or f"rot__{link.parent}" not in T:
                continue
            est = np.einsum("kji,kjl->kil", Rw[link.parent], Rw[link.id])
            true = np.einsum("kji,kjl->kil", T[f"rot__{link.parent}"], T[f"rot__{link.id}"])
            bone = rot.unit(rest[link.tip] - rest[link.origin])
            r = rot.log(np.einsum("kji,kjl->kil", true, est))
            bend = r - (r @ bone)[:, None] * bone
            combined[link.joint] = round(
                float(np.degrees(np.sqrt(np.mean(np.sum(bend**2, -1))))), 2
            )
        if combined:
            book.add("combined_rotation", "Combined rotation of two-axis joints (worst joint, RMS)", max(combined.values()), unit="deg",
                     detail=f"{combined}; bending of the child bone against its parent, roll about the bone left out")  # fmt: skip


def verify(path: Path | str) -> dict[str, Any]:
    """Run every gate on a project, write ``reports/verify.json`` and refresh the report."""
    from biomimicry.project.report import compose
    from biomimicry.steps.registry import runner

    project = Project(path)
    mode = (
        io.read_json(project.path("cameras.json")).get("mode")
        if project.path("cameras.json").exists()
        else "none"
    )
    book = Book(mode)
    consistency(project, book)
    truth_dir = project.media_dir / "truth"
    if (truth_dir / "truth.json").exists() and project.path("motion.npz").exists():
        against_truth(project, truth_dir, book)
        book.notes.append("truth gates: compared with the known answer of the synthetic recipe")
    else:
        book.notes.append("no known answer for this project: consistency gates only")
    failed_blocking = any(g.status != Status.ok and g.blocking for g in book.gates)
    status = Status.failed_validation if failed_blocking else Status.ok
    rep = StepReport(
        step="verify",
        title="Verification",
        status=status,
        gates=book.gates,
        notes=book.notes,
        numbers=io.clean(book.numbers),
    )
    io.write_json(project.path("reports/verify.json"), rep.model_dump(mode="json"))
    report = compose(project, runner(project))
    return {"status": str(getattr(report.status, "value", report.status)), "verify": status.value, "gates": [g.model_dump(mode="json") for g in book.gates],
            "blocking_failures": report.blocking_failures, "missed": report.missed,
            "artefacts": [str(project.path(p)) for p in ("reports/verify.json", "report.json", "report.md")], "warnings": book.notes}  # fmt: skip
