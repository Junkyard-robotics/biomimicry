"""Step 1: geometry and skeleton. Runs after the keypoints, which it is built from.

The template skeleton of the subject class receives bone lengths from the fused 3D cycle, an
absolute scale, and body segments (capsules) sized from silhouettes where the media allows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.capture import silhouette
from biomimicry.contracts import Provenance, derived, q, weakest
from biomimicry.contracts.models import (
    Skeleton,
    SkeletonJoint,
    SkeletonLink,
    SkeletonSegment,
    TopologyAlternative,
)
from biomimicry.export import glb, mesh
from biomimicry.fit import frames
from biomimicry.fit import rotations as rot
from biomimicry.project import Ctx, Project
from biomimicry.subjects import Subject, load_subject


def reads(project: Project) -> list[Path]:
    base = project.media_dir
    return [project.path("requirements.yaml")] + [base / s.file for s in project.active_sources()]


def dimension(rest: dict[str, np.ndarray], spec: dict, effectors: tuple[str, ...]) -> float | None:
    """A named dimension of the subject in the rest pose (same unit as ``rest``)."""
    try:
        if "between" in spec:
            a, b = (np.mean([rest[k] for k in side], axis=0) for side in spec["between"])
            return float(np.linalg.norm(a - b))
        if "height_of" in spec:
            ground = min(rest[e][2] for e in effectors)
            return float(np.mean([rest[k][2] for k in spec["height_of"]]) - ground)
    except KeyError:
        return None
    return None


def rest_pose(
    subject: Subject,
    template: Subject,
    root_shape: dict[str, np.ndarray],
    lengths: dict[str, float],
) -> dict[str, np.ndarray]:
    """Standing pose: estimated trunk shape, template bone directions, estimated lengths."""
    rest = dict(root_shape)
    for link in subject.links:
        if link.parent is None or not (link.origin and link.tip):
            continue
        direction = rot.unit(template.rest[link.tip] - template.rest[link.origin])
        rest[link.tip] = rest[link.origin] + direction * lengths[link.id]
    return rest


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["skeleton"]
    capture = project.load("capture")
    fused = project.load_arrays("fused.npz")
    template = load_subject(project.file.subject_class)
    names = [str(n) for n in fused["names"]]
    X, conf = fused["positions"], fused["confidence"]
    unit = str(fused["unit"])
    present = {n for j, n in enumerate(names) if np.isfinite(X[:, j]).all()}
    subject = template.reduced(present)
    data_prov = Provenance(capture.provenance)
    views = [v.view for v in capture.views]

    # -- bone lengths ---------------------------------------------------------------------
    lengths, spreads, confs = {}, {}, {}
    for link, a, b in subject.bones():
        seg = np.linalg.norm(X[:, names.index(b)] - X[:, names.index(a)], axis=-1)
        lengths[link] = float(np.median(seg))
        spreads[link] = float(1.4826 * np.median(np.abs(seg - lengths[link])))
        confs[link] = float(
            np.mean(np.minimum(conf[:, names.index(a)], conf[:, names.index(b)]))
            / (1 + (spreads[link] / max(lengths[link], 1e-9) / 0.05) ** 2)
        )
    # -- trunk shape: mean of the root keypoints in the trunk's own frame -----------------------
    root_pts = [k for k in subject.root.points]
    tmpl_rest = {k: template.rest[k] for k in template.keypoints}
    R_root, centre, rigid = frames.root_frames(X, subject, names, tmpl_rest)
    shape = np.mean(
        [np.einsum("kji,kj->ki", R_root, X[:, names.index(k)] - centre) for k in root_pts], axis=1
    )
    R0 = rot.mean_rotation(R_root)  # express the standing trunk level with the mean posture
    del R0
    root_shape = {k: shape[i] for i, k in enumerate(root_pts)}
    rest_units = rest_pose(subject, template, root_shape, lengths)

    # -- scale ----------------------------------------------------------------------------
    req = project.requirements
    known = {
        k[:-2]: v
        for k, v in req.known_dimensions.items()
        if k.endswith("_m") and v.value is not None and k[:-2] in template.dimensions
    }
    wanted = p.get("scale_dimension")
    order = (
        ([wanted] if wanted else [])
        + [k for k in known if known[k].provenance == "measured"]
        + list(known)
    )
    chosen = next(
        (
            k
            for k in order
            if k in known and dimension(rest_units, template.dimensions[k], subject.end_effectors)
        ),
        None,
    )
    ratio_note = None
    if unit == "m" and not (chosen and known[chosen].provenance == "measured"):
        scale, scale_prov, scale_conf, source = 1.0, data_prov, 0.9, "camera calibration"
        if chosen:
            est = dimension(rest_units, template.dimensions[chosen], subject.end_effectors)
            ratio_note = (chosen, est / float(known[chosen].value))
    elif chosen:
        est = dimension(rest_units, template.dimensions[chosen], subject.end_effectors)
        scale = float(known[chosen].value) / est
        kp = Provenance(known[chosen].provenance)
        scale_prov = kp if kp == Provenance.measured else weakest(kp, derived(data_prov))
        scale_conf, source = (
            float(known[chosen].confidence or 0.5),
            f"known dimension {chosen} ({known[chosen].provenance})",
        )
    else:
        scale = template.default_scale_m / subject.reference_length(rest_units)
        scale_prov, scale_conf, source = (
            Provenance.synthetic,
            0.2,
            "template default size (no known dimension)",
        )
        ctx.notes.append(
            "no known dimension: the absolute size is the template default and is tagged synthetic"
        )
    # -- hand-measured link lengths replace the estimates and set the scale --------------------
    # The estimated lengths of the same links say how large the reconstruction is: the median of
    # measured over estimated is the scale that makes the motion data and the measured skeleton
    # agree. Any other measured dimension (a height, the body length) is then compared, not used.
    measured_links: dict[str, float] = {}
    for link_id, key in template.link_dimensions.items():
        d = req.known_dimensions.get(f"{key}_m")
        if link_id in lengths and d is not None and d.provenance == "measured" and d.value:
            measured_links[link_id] = float(d.value)
    if unit == "m":  # calibrated capture: lengths come from the cameras; measurements are compared
        measured_links = {}
    # A measured standing pose (landmarks of a side photo with a scale) gives every bone between two
    # of its landmarks, and the standing pose itself: the skeleton is then built from it, not from
    # the motion data, and the data only say how large the reconstruction is.
    standing = template.standing_pose(req.standing_landmarks) if unit != "m" else {}
    if standing:
        measured_links = {
            link: float(np.linalg.norm(standing[b] - standing[a]))
            for link, a, b in subject.bones()
            if a in standing and b in standing
        }
    if measured_links:
        estimated_units = {l: lengths[l] for l in measured_links}
        scale = float(np.median([v / estimated_units[l] for l, v in measured_links.items()]))
        scale_prov, scale_conf = Provenance.measured, 0.8
        source = f"hand-measured lengths of {len(measured_links)} links (measured)"
        chosen = None
        estimated_m = {l: estimated_units[l] * scale for l in measured_links}
        for link_id, value in measured_links.items():
            lengths[link_id] = value / scale
            spreads[link_id] = 0.0
            known_length = req.known_dimensions.get(f"{template.link_dimensions.get(link_id)}_m")
            confs[link_id] = float((known_length.confidence if known_length else None) or 0.8)
        if standing:
            origin = np.mean([standing[k] for k in subject.root.points if k in standing], axis=0)
            root_shape = {
                k: (standing[k] - origin) / scale if k in standing else root_shape[k]
                for k in subject.root.points
            }
            rest_units = dict(root_shape)
            for link in subject.links:
                if link.parent is None or not (link.origin and link.tip):
                    continue
                if link.tip in standing and link.origin in standing:
                    rest_units[link.tip] = (standing[link.tip] - origin) / scale
                else:  # no landmark (a tail tip): template direction, estimated length
                    direction = rot.unit(template.rest[link.tip] - template.rest[link.origin])
                    rest_units[link.tip] = rest_units[link.origin] + direction * lengths[link.id]
            source = f"standing photo: {len(measured_links)} link lengths (measured)"
        else:
            rest_units = rest_pose(subject, template, root_shape, lengths)
        ctx.numbers["measured_links"] = {
            l: {"measured_m": round(v, 4), "estimated_m": round(estimated_m[l], 4)}
            for l, v in measured_links.items()
        }
        ctx.notes.append(
            ("standing pose and link lengths taken from the photo landmarks: " if standing
             else "link lengths taken from hand measurements: ") + ", ".join(sorted(measured_links))
        )  # fmt: skip
    # every other measured dimension is compared with the estimate, never used silently
    compared = {}
    gate_rest = dict(rest_units)
    if (
        standing
    ):  # landmarks the cameras do not track (chest, rump) still belong to the standing pose
        gate_rest |= {k: (v - origin) / scale for k, v in standing.items() if k not in gate_rest}
    for k, d in known.items():
        if k != chosen and d.provenance == "measured":
            est = dimension(gate_rest, template.dimensions[k], subject.end_effectors)
            if est:
                compared[k] = {"measured_m": float(d.value), "estimated_m": round(est * scale, 4)}
    if compared:
        ctx.numbers["measured_dimensions_compared"] = compared
    rest_m = {k: v * scale for k, v in rest_units.items()}
    L_ref = subject.reference_length(rest_m)
    len_prov = weakest(derived(data_prov) if unit != "m" else data_prov, scale_prov)

    # -- body segments from silhouettes -------------------------------------------------------
    ratios: dict[str, list[tuple[float, float, str]]] = {}
    bones_idx = {
        l: (np.array([names.index(a)]), np.array([names.index(b)])) for l, a, b in subject.bones()
    }
    bones_idx[subject.root.id] = (
        np.array([names.index(k) for k in subject.reference[0]]),
        np.array([names.index(k) for k in subject.reference[1]]),
    )
    for cv in capture.views:
        video = project.media_dir / cv.file
        if not video.exists():
            continue
        kp = project.load_arrays(f"keypoints/{cv.view}.npz")
        for link, (ratio, spread, n) in silhouette.width_ratios(
            video, kp["xy"], kp["confidence"], bones_idx, int(p["silhouette_frames"])
        ).items():
            ratios.setdefault(link, []).append((ratio, spread, cv.view))
    radii = {}
    for link in subject.links:
        bone_len = lengths.get(link.id, subject.reference_length(rest_units)) * scale
        fallback = link.radius * L_ref
        seen = ratios.get(link.id, [])
        if seen:
            ratio, spread, view = min(
                seen
            )  # the narrowest view: overlaps only ever widen a silhouette
            r = ratio * bone_len
            if 0.3 * fallback <= r <= 2.5 * fallback:
                radii[link.id] = q(r, "m", weakest(len_prov, derived(data_prov)), 1.0 / (1.0 + (spread / max(ratio, 1e-9) / 0.2) ** 2),
                                   inputs=[view], spread=spread * bone_len)  # fmt: skip
                continue
        radii[link.id] = q(
            fallback,
            "m",
            Provenance.synthetic,
            0.2,
            note="template proportion (no usable silhouette)",
        )
    # a side the cameras did not show cleanly takes the width estimated on the opposite side
    for link in subject.links:
        other = subject.mirror_link(link.id)
        if other and radii[link.id].note and not radii[other].note:
            radii[link.id] = q(radii[other].value, "m", weakest(Provenance.inferred, radii[other].provenance), 0.8 * float(radii[other].confidence or 0.0),
                               inputs=list(radii[other].inputs or []), note=f"mirrored from {other}")  # fmt: skip
    from_template = [
        l
        for l, r in radii.items()
        if r.provenance == "synthetic" and r.note and "template" in r.note
    ]
    if from_template:
        ctx.notes.append("segment radius from the template for: " + ", ".join(from_template))

    # -- files ----------------------------------------------------------------------------
    inferred: set[str] = set()  # joints no detector marked: placed in the keypoint step
    for cv in capture.views:
        flags = project.load_arrays(f"keypoints/{cv.view}.npz").get("inferred")
        if flags is not None:
            inferred |= {n for n, f in zip(template.keypoints, flags, strict=False) if f}
    joints = []
    for k in template.keypoints:
        if k in rest_m:
            j = names.index(k)
            guessed = k in inferred
            if k in standing:
                joints.append(SkeletonJoint(id=k, link=subject.link_of(k).id if k not in subject.root.points else subject.root.id, present=True,
                                            rest_position_m=q(rest_m[k], "m", Provenance.measured, 0.8, inputs=["photo"],
                                                              note="standing photo; the half-width is the template's")))  # fmt: skip
                continue
            joints.append(SkeletonJoint(id=k, link=subject.link_of(k).id if k not in subject.root.points else subject.root.id, present=True,
                                        rest_position_m=q(rest_m[k], "m", weakest(Provenance.inferred, len_prov) if guessed else len_prov,
                                                          float(np.mean(conf[:, j])), inputs=views,
                                                          note="not marked by the detector: placed from the trunk frame and a constant bone length" if guessed else None)))  # fmt: skip
        else:
            joints.append(SkeletonJoint(id=k, link=template.link_of(k).id if k not in template.root.points else template.root.id, present=False,
                                        rest_position_m=q(None, "m", weakest(Provenance.inferred, data_prov), None, note="no view provides this keypoint")))  # fmt: skip
    links = []
    for link in subject.links:
        has_len = link.id in lengths
        links.append(SkeletonLink(
            id=link.id, parent=link.parent, origin=link.origin, tip=link.tip, points=list(link.points), joint=link.joint,
            expected_type=link.expected, merged_from=list(link.merged_from),
            length_m=(q(measured_links[link.id], "m", Provenance.measured, confs[link.id], note="standing photo" if standing else "hand measurement")
                      if link.id in measured_links
                      else q(lengths[link.id] * scale, "m", len_prov, confs[link.id], inputs=views, spread=spreads[link.id] * scale)) if has_len else None,
            radius_m=radii[link.id],
        ))  # fmt: skip
    symmetry, worst = [], 0.0
    for a, b in subject.symmetry:
        la, lb = subject.link_of(a), subject.link_of(b)
        if la.id in lengths and lb.id in lengths and la.tip == a and lb.tip == b:
            diff = abs(lengths[la.id] - lengths[lb.id]) / (0.5 * (lengths[la.id] + lengths[lb.id]))
            symmetry.append({"left": la.id, "right": lb.id, "difference": round(diff, 4)})
            worst = max(worst, diff)
    sk = Skeleton(
        meta=project.meta("skeleton"), subject_class=template.id, template_id=template.template_id,
        scale=q(scale, "m per unit" if unit != "m" else "ratio", scale_prov, scale_conf), scale_source=source,
        reference_length_m=q(L_ref, "m", len_prov, float(np.mean([confs[l] for l in confs])) if confs else 0.0, inputs=views),
        joints=joints, links=links, absent=list(subject.absent), symmetry=symmetry,
        segments=[SkeletonSegment(id=seg["id"], link=seg["link"], between=list(seg["between"]),
                                  length_m=q(float(np.linalg.norm(rest_m[seg["between"][0]] - rest_m[seg["between"][1]])), "m",
                                             Provenance.measured if standing else len_prov, 0.8 if standing else 0.5))
                  for seg in template.segments if all(k in rest_m for k in seg["between"])],
        rest_source="standing photo (measured)" if standing else None,
        alternatives=[TopologyAlternative(**a) for a in template.alternatives],
    )  # fmt: skip
    ctx.write_model("skeleton", sk)

    nodes = []
    c_rest = np.mean([rest_m[k] for k in subject.root.points], axis=0)
    for link in subject.links:
        r = float(radii[link.id].value)
        if link.parent is None:
            a = np.mean([rest_m[k] for k in subject.reference[0]], axis=0) - c_rest
            b = np.mean([rest_m[k] for k in subject.reference[1]], axis=0) - c_rest
        else:
            a, b = np.zeros(3), rest_m[link.tip] - rest_m[link.origin]
        nodes.append({"name": link.id, "mesh": mesh.capsule(a, b, r), "color": (0.72, 0.74, 0.78),
                      "extras": {"link": link.id, "kind": "body_segment", "radius_m": r, "provenance": radii[link.id].provenance}})  # fmt: skip
    ctx.write_bytes("body.glb", glb.write(nodes, project.meta("body").model_dump(mode="json")))
    # the same segments in the rest pose as one OBJ (metres, x forward, y left, z up), one group per link
    lines, offset = ["# Junkyard Biomimicry: estimated body segments, rest pose, metres, z up"], 1
    for link, node in zip(subject.links, nodes, strict=True):
        shift = c_rest if link.parent is None else rest_m[link.origin]
        v = node["mesh"].vertices + shift
        lines.append(f"g {link.id}")
        lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
        lines += [f"f {a + offset} {b + offset} {c + offset}" for a, b, c in node["mesh"].faces]
        offset += len(v)
    ctx.write_text("export/body.obj", "\n".join(lines) + "\n")

    # -- gates ----------------------------------------------------------------------------
    unaccounted = [k for k in template.keypoints if k not in rest_m and k not in subject.absent]
    ctx.gate("joints_accounted", "All template joints present or explicitly marked absent", not unaccounted, blocking=True,
             value=len(rest_m), detail=(f"absent: {list(subject.absent)}" if subject.absent else None))  # fmt: skip
    if standing:
        checks = {}
        for name in template.standing_gate:
            known_value = req.known_dimensions.get(f"{name}_m")
            built = dimension(gate_rest, template.dimensions[name], subject.end_effectors)
            if known_value is not None and known_value.value and built:
                checks[name] = {"photo_m": float(known_value.value), "skeleton_m": round(built * scale, 4),
                                "difference": round(abs(built * scale / float(known_value.value) - 1), 4)}  # fmt: skip
        worst_check = max((c["difference"] for c in checks.values()), default=None)
        limit = float(p["standing_tolerance"])
        ctx.gate("standing_pose", "Standing skeleton against the photo (shoulder height, hip height, body length)",
                 worst_check is not None and len(checks) == len(template.standing_gate) and worst_check <= limit,
                 value=worst_check, threshold=f"<= {limit}", blocking=True, detail=f"{checks}")  # fmt: skip
        ctx.numbers["standing_pose"] = checks
    tol = float(p["symmetry_tolerance"])
    ctx.gate(
        "bone_symmetry",
        "Left/right bone-length symmetry",
        worst <= tol,
        value=worst,
        threshold=f"<= {tol}",
    )
    ctx.gate(
        "scale_source",
        "Scale source recorded",
        True,
        blocking=True,
        value=source,
        detail=f"provenance: {scale_prov.value}",
    )
    if ratio_note:
        ctx.numbers["scale_check"] = {
            "dimension": ratio_note[0],
            "estimated_over_known": round(ratio_note[1], 4),
        }
    ctx.numbers.update({"scale": round(scale, 6), "reference_length_m": round(L_ref, 5), "trunk_rigidity_m": round(float(np.mean(rigid)) * scale, 5),
                        "bone_lengths_m": {l: round(v * scale, 5) for l, v in lengths.items()}})  # fmt: skip
