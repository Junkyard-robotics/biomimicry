"""Concept shell: robot-styled covers generated from the body segments.

Each cover is a smoothed offset of its body segment: a squared-off skin lofted along the bone,
split into panels with seams, plus a cap on every joint that turns. Covers are bound to link
ids and live in the link frame, so they follow the kinematic model. They are a concept: no
mass, no collision role, provenance ``designed``.

Where two neighbouring covers would run into each other as the joint bends over the fitted
motion, both are cut back from the joint. Overlaps that remain anywhere in the cycle are
listed, so the viewer can highlight them instead of hiding them.
"""

from __future__ import annotations

import numpy as np

from biomimicry.contracts import Provenance
from biomimicry.contracts.models import Cover, Shell
from biomimicry.export import glb, mesh
from biomimicry.fit import rotations as rot
from biomimicry.project import Ctx
from biomimicry.steps.common import skeleton_subject
from biomimicry.steps.s3_kinematics import load_model, segments_of

WHITE, GRAPHITE, ACCENT = (0.93, 0.94, 0.95), (0.16, 0.17, 0.19), (0.98, 0.45, 0.09)


def panel(
    a: np.ndarray,
    b: np.ndarray,
    wa: tuple[float, float],
    wb: tuple[float, float],
    power: float,
    hint: np.ndarray,
    chamfer: float,
) -> mesh.Mesh:
    """One cover panel from ``a`` to ``b``: half-widths ``wa`` at a and ``wb`` at b, chamfered ends."""
    d, u, v = mesh.basis(b - a, hint)
    length = float(np.linalg.norm(b - a))
    c = min(chamfer, 0.3 * length)
    ts = np.array([0.0, c, 0.5 * length, length - c, length]) / max(length, 1e-9)
    shrink = np.array([0.8, 1.0, 1.0, 1.0, 0.8])
    centres = a[None] + ts[:, None] * (b - a)[None]
    wu = (wa[0] + ts * (wb[0] - wa[0])) * shrink
    wv = (wa[1] + ts * (wb[1] - wa[1])) * shrink
    n = len(ts)
    return mesh.loft(
        centres, np.tile(u, (n, 1)), np.tile(v, (n, 1)), wu, wv, power=power, segments=28
    )


def capsule_distance(p1, q1, p2, q2) -> float:
    """Smallest distance between two segments (sampled; enough for a clearance report)."""
    t = np.linspace(0, 1, 9)
    a = p1[None] + t[:, None] * (q1 - p1)[None]
    b = p2[None] + t[:, None] * (q2 - p2)[None]
    return float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min())


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["shell"]
    sk = project.load("skeleton")
    subject, rest, names = skeleton_subject(sk)
    model, cyc = load_model(project)
    graph = project.load("kinematic_graph")
    L_ref = float(sk.reference_length_m.value)
    radius = {l.id: float(l.radius_m.value) for l in sk.links}
    grow = 1.0 + float(p["offset_fraction"])
    rc = {l: r * grow + 0.004 * L_ref for l, r in radius.items()}
    gap = float(p["seam_gap_fraction"]) * L_ref
    segs = segments_of(subject, rest)
    K = len(cyc["q"])
    Rw, pw = model.fk(cyc["root_position"], cyc["root_rotation"], cyc["q"])
    lateral = np.array([0.0, 1.0, 0.0])
    root = subject.root
    c_rest = np.mean([rest[k] for k in root.points], axis=0)

    # -- trims at the joints: how far each cover stays back so the bend has room ------------------
    trim = {l.id: [0.0, 0.0] for l in subject.links}  # [proximal, distal]
    for link in subject.links:
        if link.parent is None:
            continue
        parent = subject.link(link.parent)
        child_dir = np.einsum(
            "kij,j->ki", Rw[link.id], rot.unit(segs[link.id][1] - segs[link.id][0])
        )
        length = float(np.linalg.norm(segs[link.id][1]))
        if parent.parent is None:  # on the trunk: start just outside the trunk's skin
            trim[link.id][0] = min(0.3 * length, 0.35 * rc[link.id])
            continue
        parent_dir = np.einsum(
            "kij,j->ki", Rw[parent.id], rot.unit(segs[parent.id][1] - segs[parent.id][0])
        )
        bend = float(np.max(rot.angle_between(child_dir, parent_dir)))
        back = np.tan(min(bend, np.radians(150)) / 2)
        plen = float(np.linalg.norm(segs[parent.id][1]))
        trim[link.id][0] = float(min(0.35 * length, rc[link.id] * back + gap))
        trim[parent.id][1] = float(
            max(trim[parent.id][1], min(0.35 * plen, rc[parent.id] * back + gap))
        )

    # -- panels -------------------------------------------------------------------------------------
    nodes, covers, solids = [], [], {}
    explode_unit = 0.35 * L_ref
    for link in subject.links:
        a, b = segs[link.id]
        r = rc[link.id]
        if link.parent is None:
            half_width = max(
                r,
                0.5 * max(abs(rest[k][1] - c_rest[1]) * 2 for k in root.points)
                + 0.4 * max(rc[c.id] for c in subject.children(link.id)),
            )
            d = rot.unit(b - a)
            a2, b2 = a - d * 0.9 * r, b + d * 0.9 * r
            cuts = [0.0, 0.3, 0.7, 1.0]
            labels = (
                ["front", "mid", "rear"]
                if (a2 - b2) @ np.array([1.0, 0, 0]) > 0
                else ["rear", "mid", "front"]
            )
            for i, label in enumerate(labels):
                s = a2 + (b2 - a2) * cuts[i] + d * (gap / 2 if i else 0.0)
                e = a2 + (b2 - a2) * cuts[i + 1] - d * (gap / 2 if i < 2 else 0.0)
                taper = lambda t: 1.0 - 0.18 * abs(2 * t - 1) ** 2  # noqa: E731
                wa, wb = (
                    (half_width * taper(cuts[i]), r * taper(cuts[i])),
                    (half_width * taper(cuts[i + 1]), r * taper(cuts[i + 1])),
                )
                node = f"cover_{link.id}_{label}"
                nodes.append({"name": node, "mesh": panel(s, e, wa, wb, 3.6, lateral, 0.25 * r), "color": WHITE, "metallic": 0.1, "roughness": 0.45,
                              "extras": {"link": link.id, "kind": "trunk", "cover": node}})  # fmt: skip
                away = {
                    "front": np.array([0.6, 0, 0.5]),
                    "mid": np.array([0, 0, 1.0]),
                    "rear": np.array([-0.6, 0, 0.5]),
                }[label]
                covers.append(
                    Cover(
                        id=node,
                        link=link.id,
                        kind="trunk",
                        node=node,
                        provenance=Provenance.designed,
                        explode=np.round(away * explode_unit, 5).tolist(),
                    )
                )
            solids[link.id] = (
                a,
                b,
                r,
            )  # clearance uses the trunk's vertical radius: limbs sit beside it
            continue
        length = float(np.linalg.norm(b - a))
        d = rot.unit(b - a)
        s, e = a + d * trim[link.id][0], b - d * trim[link.id][1]
        if link.cover == "head":
            e = b + d * 0.35 * r
            wa, wb = (r, r), (0.55 * r, 0.5 * r)
            parts = [("", s, e, wa, wb)]
            power, color = 3.2, WHITE
        else:
            mid = (s + e) / 2
            leaf = not subject.children(link.id)
            tip_scale = 0.8 if leaf else 0.92
            parts = [
                ("_a", s, mid - d * gap / 2, (r, r), (0.96 * r, 0.96 * r)),
                ("_b", mid + d * gap / 2, e, (0.96 * r, 0.96 * r), (tip_scale * r, tip_scale * r)),
            ]
            power, color = 2.8, WHITE
            if length - trim[link.id][0] - trim[link.id][1] < 4 * gap:
                parts = [("", s, e, (r, r), (tip_scale * r, tip_scale * r))]
        side = float(np.sign((rest[link.origin] + rest[link.tip])[1] / 2 - c_rest[1]))
        away = rot.unit(
            np.array(
                [
                    0.25 * float(np.sign(d[0]) if abs(d[0]) > 0.5 else 0.0),
                    side,
                    -0.2 if side else 0.6,
                ]
            )
            + (d * 0.8 if side == 0 else 0)
        )
        depth = 1 + len(_ancestors(subject, link.id)) * 0.45
        for suffix, ps, pe, wa, wb in parts:
            node = f"cover_{link.id}{suffix}"
            nodes.append({"name": node, "mesh": panel(ps, pe, wa, wb, power, lateral, 0.3 * r), "color": color, "metallic": 0.1, "roughness": 0.45,
                          "extras": {"link": link.id, "kind": link.cover, "cover": node}})  # fmt: skip
            covers.append(Cover(id=node, link=link.id, kind="head" if link.cover == "head" else "limb", node=node, provenance=Provenance.designed,
                                explode=np.round(away * explode_unit * depth * (1.15 if suffix == "_b" else 1.0), 5).tolist(),
                                trimmed_m=[round(trim[link.id][0], 5), round(trim[link.id][1], 5)]))  # fmt: skip
        solids[link.id] = (s, e, r)
    # joint caps: a disc on every axis that turns
    for gj in graph.joints:
        if not gj.coordinates:
            continue
        axis = np.array(gj.coordinates[-1].axis_child)
        r = rc[gj.child]
        node = f"cap_{gj.id}"
        nodes.append({"name": node, "mesh": mesh.disc(np.zeros(3), axis, 0.78 * r, 2.0 * r + 0.012 * L_ref), "color": GRAPHITE, "metallic": 0.6, "roughness": 0.35,
                      "extras": {"link": gj.child, "kind": "joint_cap", "cover": node, "joint": gj.id}})  # fmt: skip
        covers.append(Cover(id=node, link=gj.child, kind="joint_cap", node=node, provenance=Provenance.designed,
                            explode=np.round(rot.unit(axis * (1 if axis[1] >= 0 else -1)) * explode_unit * 0.5, 5).tolist()))  # fmt: skip

    # -- overlaps that remain over the cycle -------------------------------------------------------
    pairs = []
    sample = np.unique(np.linspace(0, K - 1, int(p["clearance_samples"])).astype(int))
    ids = [l.id for l in subject.links]
    for i, la in enumerate(ids):
        for lb in ids[i + 1 :]:
            worst, at = 0.0, None
            for k in sample:
                ends = [
                    (pw[l][k] + Rw[l][k] @ solids[l][0], pw[l][k] + Rw[l][k] @ solids[l][1])
                    for l in (la, lb)
                ]
                depth = solids[la][2] + solids[lb][2] - capsule_distance(*ends[0], *ends[1])
                if depth > worst:
                    worst, at = depth, k
            related = subject.link(lb).parent == la or subject.link(la).parent == lb
            if root.id in (la, lb):
                continue  # limbs are mounted on the trunk and swing beside it: not judged with capsules
            allowed = (
                (0.9 * min(solids[la][2], solids[lb][2]) + gap) if related else 0.0
            )  # neighbours share a joint cap
            if worst > allowed + 1e-4:
                pairs.append(
                    {
                        "a": la,
                        "b": lb,
                        "depth_m": round(worst - allowed, 5),
                        "at_cycle": round(float(at) / K, 3),
                        "neighbours": related,
                    }
                )
    by_link: dict[str, list[str]] = {}
    for pair in pairs:
        by_link.setdefault(pair["a"], []).append(pair["b"])
        by_link.setdefault(pair["b"], []).append(pair["a"])
    covers = [
        c.model_copy(update={"overlaps": sorted(by_link.get(c.link, []))})
        if c.kind != "joint_cap"
        else c
        for c in covers
    ]

    ctx.write_bytes("shell.glb", glb.write(nodes, project.meta("shell").model_dump(mode="json")))
    ctx.write_model("shell", Shell(
        meta=project.meta("shell"),
        note="Concept covers generated from the body segments. They carry no mass and no collision role, and are not a design for manufacture.",
        covers=covers, overlap_pairs=pairs,
    ))  # fmt: skip
    links_with = {c.link for c in covers if c.kind != "joint_cap"}
    ctx.gate(
        "covers_bound",
        "Every link has a cover bound to its id",
        links_with == set(ids),
        blocking=True,
        value=len(covers),
    )
    ctx.gate("overlaps_listed", "Overlaps over the fitted motion are listed", True, value=len(pairs),
             detail="; ".join(f"{x['a']}/{x['b']} {x['depth_m'] * 1000:.0f} mm" for x in pairs) or "none")  # fmt: skip
    ctx.numbers.update(
        {
            "covers": len(covers),
            "overlap_pairs": len(pairs),
            "trim_m": {k: [round(x, 4) for x in v] for k, v in trim.items()},
        }
    )


def _ancestors(subject, link_id: str) -> list[str]:
    out = []
    cur = subject.link(link_id)
    while cur.parent is not None:
        out.append(cur.parent)
        cur = subject.link(cur.parent)
    return out
