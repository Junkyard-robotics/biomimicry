"""Concept shell: parts of the robot shell kit, placed on the fitted model and sized by clearance.

The subject config says which kit part dresses each link cover and each joint type. Every part is
bound to a link id and lives in the link frame, so it follows the kinematic model. Covers are cut
back from each joint by the bend the fitted motion shows there, then every part is fitted into the
gap its neighbours leave over the whole cycle (``biomimicry.shell.clearance``). Parts that still
touch are exceptions: listed with their phase, and highlighted by the viewer. The shell is a
concept: no mass, no collision role, provenance ``designed``.
"""

from __future__ import annotations

import numpy as np

from biomimicry.contracts import Provenance
from biomimicry.contracts.models import Cover, Shell
from biomimicry.export import glb
from biomimicry.fit import rotations as rot
from biomimicry.project import Ctx
from biomimicry.shell import clearance, kit
from biomimicry.shell.clearance import Solid
from biomimicry.steps.common import skeleton_subject
from biomimicry.steps.s3_kinematics import load_model, segments_of

LATERAL = np.array([0.0, 1.0, 0.0])


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["shell"]
    sk = project.load("skeleton")
    subject, rest, names = skeleton_subject(sk)
    model, cyc = load_model(project)
    graph = project.load("kinematic_graph")
    plan = subject.shell_kit
    L_ref = float(sk.reference_length_m.value)
    grow = 1.0 + float(p["offset_fraction"])
    rc = {l.id: float(l.radius_m.value) * grow + 0.004 * L_ref for l in sk.links}
    seam = float(p["seam_gap_fraction"]) * L_ref
    gap = float(p["clearance_fraction"]) * L_ref
    segs = segments_of(subject, rest)
    Rw, pw = model.fk(cyc["root_position"], cyc["root_rotation"], cyc["q"])
    root = subject.root
    c_rest = np.mean([rest[k] for k in root.points], axis=0)
    joints = {gj.child: gj for gj in graph.joints}
    side_of = lambda l: float(np.sign(round((rest[l.origin] + rest[l.tip])[1] / 2 - c_rest[1], 6)))  # noqa: E731

    # -- how far each cover stays back from its joints, from the largest bend of the fitted motion --
    trim = {l.id: [0.0, 0.0] for l in subject.links}  # [proximal, distal]
    for link in subject.links:
        if link.parent is None:
            continue
        parent = subject.link(link.parent)
        length = float(np.linalg.norm(segs[link.id][1]))
        if parent.parent is None:  # mounted on the trunk: start outside the joint housing
            trim[link.id][0] = min(0.3 * length, 0.6 * rc[link.id])
            continue
        along = [
            np.einsum("kij,j->ki", Rw[l.id], rot.unit(segs[l.id][1] - segs[l.id][0]))
            for l in (link, parent)
        ]
        bend = float(np.max(rot.angle_between(*along)))
        back = np.tan(min(bend, np.radians(150)) / 2)
        plen = float(np.linalg.norm(segs[parent.id][1]))
        trim[link.id][0] = float(min(0.35 * length, rc[link.id] * back + seam))
        trim[parent.id][1] = float(
            max(trim[parent.id][1], min(0.35 * plen, rc[parent.id] * back + seam))
        )

    # -- the solids that wrap each part, at nominal size ---------------------------------------------
    solids: dict[str, Solid] = {}
    spans = {}
    for link in subject.links:
        a, b = segs[link.id]
        if link.parent is None:
            # the chassis is a box: as long as the spine, as wide as the limb mounts, as deep as the trunk
            wide = max(rc[link.id], 0.5 * max(abs(rest[k][1] - c_rest[1]) * 2 for k in root.points)
                       + 0.4 * max(rc[c.id] for c in subject.children(link.id)))  # fmt: skip
            long = 0.5 * float(np.linalg.norm(b - a)) + 0.9 * rc[link.id]
            solids[f"cover_{link.id}"] = Solid(f"cover_{link.id}", link.id, a, b, rc[link.id], floor=0.4,
                                               box=np.array([long, wide, rc[link.id]]))  # fmt: skip
            continue
        d = rot.unit(b - a)
        s, e = a + d * trim[link.id][0], b - d * trim[link.id][1]
        if link.cover == "head":
            e = b + d * 0.12 * float(np.linalg.norm(b - a))
        spans[link.id] = (s, e)
        solids[f"cover_{link.id}"] = Solid(
            f"cover_{link.id}", link.id, s, e, rc[link.id], floor=0.4
        )
    housing = {}
    for link in subject.links:
        gj = joints.get(link.id)
        if gj is None or not gj.coordinates:
            continue
        part = plan["joints"].get(gj.type)
        if part is None:
            continue
        r = 0.9 * rc[link.id]
        if part == "hinge_housing":
            axis = rot.unit(np.array(gj.coordinates[-1].axis_child))
            side = side_of(link)
            if side and axis[1] * side < 0:
                axis = -axis  # the marked face and the actuator look away from the body
            width = 1.5 * rc[link.id]
            lip = 0.15 * width  # the end cap and the axis mark
            shift = 0.2 * width if side else 0.0  # a housing on the side of a limb sits outboard
            inner = width / 2 - shift + (0.0 if side else lip)
            outer = width / 2 + shift + lip
            motor = (0.6 * r, 0.9 * rc[link.id]) if plan.get("actuators") else None
            far = outer + (motor[1] if motor else 0.0)
            housing[gj.id] = {"part": part, "axis": axis, "radius": r, "width": width, "motor": motor, "outer": outer,
                              "shift": shift, "sided": bool(side)}  # fmt: skip
            solids[f"housing_{gj.id}"] = Solid(
                f"housing_{gj.id}", link.id, -axis * inner, axis * far, 1.08 * r, floor=0.45
            )
        else:
            axes = [rot.unit(np.array(c.axis_child)) for c in gj.coordinates[:2]]
            housing[gj.id] = {"part": part, "axes": axes, "radius": r}
            solids[f"housing_{gj.id}"] = Solid(
                f"housing_{gj.id}", link.id, np.zeros(3), np.zeros(3), r, floor=0.45
            )
    pads = {}
    if plan.get("foot_pads"):
        for effector in subject.end_effectors:
            link = next(l for l in subject.links if l.tip == effector)
            r = 0.95 * rc[link.id]
            pads[effector] = (link, r)
            solids[f"pad_{effector}"] = Solid(
                f"pad_{effector}", link.id, segs[link.id][1], segs[link.id][1], r, floor=0.6
            )
    # parts that are built to meet: a link and its parent, a housing and the two links it joins,
    # anything mounted on the trunk and the trunk, a pad and its link
    for link in subject.links:
        me = solids[f"cover_{link.id}"]
        if link.parent is not None:
            me.joined.add(f"cover_{link.parent}")
        gj = joints.get(link.id)
        if gj is not None and f"housing_{gj.id}" in solids:
            solids[f"housing_{gj.id}"].joined |= {me.id, f"cover_{link.parent}"}
            for other in subject.children(link.parent):  # housings that share a mount
                oj = joints.get(other.id)
                if oj is not None and link.parent != root.id and f"housing_{oj.id}" in solids:
                    solids[f"housing_{gj.id}"].joined.add(f"housing_{oj.id}")
            for child in subject.children(
                link.id
            ):  # the next housing down the limb sits on this link
                cj = joints.get(child.id)
                if cj is not None and f"housing_{cj.id}" in solids:
                    me.joined.add(f"housing_{cj.id}")
    # whatever is mounted on the chassis meets it: the first link of each limb and its housing
    for child in subject.children(root.id):
        solids[f"cover_{root.id}"].joined.add(f"cover_{child.id}")
        cj = joints.get(child.id)
        if cj is not None and f"housing_{cj.id}" in solids:
            solids[f"cover_{root.id}"].joined.add(f"housing_{cj.id}")
    for effector, (link, _) in pads.items():
        solids[f"pad_{effector}"].joined |= {f"cover_{link.id}"}
        gj = joints.get(link.id)
        if gj is not None and f"housing_{gj.id}" in solids:
            solids[f"pad_{effector}"].joined.add(f"housing_{gj.id}")

    exceptions, smallest = clearance.fit(list(solids.values()), Rw, pw, gap)
    scale = {k: s.scale for k, s in solids.items()}
    touching: dict[str, set[str]] = {}
    for x in exceptions:
        touching.setdefault(x["a"], set()).add(x["b"])
        touching.setdefault(x["b"], set()).add(x["a"])

    # -- the parts ------------------------------------------------------------------------------------
    nodes, covers = [], []
    unit = 0.35 * L_ref

    def add(base: str, pieces: list[kit.Piece], link_id: str, part: str, solid: str, explode: np.ndarray, stage: int,
            joint: str | None = None, effector: str | None = None, trimmed=(0.0, 0.0)) -> None:  # fmt: skip
        for piece in pieces:
            node = f"{base}{piece.tag}"
            nodes.append({"name": node, "mesh": piece.mesh, **kit.MATERIALS[piece.material],
                          "extras": {"link": link_id, "kind": piece.kind, "cover": node, "part": part,
                                     **({"joint": joint} if joint else {}), **({"effector": effector} if effector else {})}})  # fmt: skip
            covers.append(Cover(
                id=node, link=link_id, kind=piece.kind, part=part, joint=joint, effector=effector, stage=stage, node=node,
                scale=round(scale[solid], 4), provenance=Provenance.designed,
                explode=np.round(explode * (1.15 if piece.tag == "_b" else 1.0), 5).tolist(),
                trimmed_m=[round(trimmed[0], 5), round(trimmed[1], 5)], overlaps=sorted(touching.get(solid, ())),
            ))  # fmt: skip

    depth_of = lambda l: 1 + len(_ancestors(subject, l.id)) * 0.45  # noqa: E731
    for link in subject.links:
        a, b = segs[link.id]
        key = f"cover_{link.id}"
        r = rc[link.id] * scale[key]
        part = plan["covers"][link.cover]
        if link.parent is None:
            half = solids[key].box * scale[key]
            pieces = kit.trunk_module(
                a, b, half[1], half[2], seam, LATERAL, bool((a - b) @ np.array([1.0, 0, 0]) > 0)
            )
            away = {"_front": np.array([0.6, 0, 0.5]), "_mid": np.array([0, 0, 1.0]), "_rear": np.array([-0.6, 0, 0.5]),
                    "_sensor": np.array([0.9, 0, 0.6])}  # fmt: skip
            for piece in pieces:
                add(key, [piece], link.id, part, key, away[piece.tag] * unit, 1)
            continue
        s, e = spans[link.id]
        d = rot.unit(b - a)
        side = side_of(link)
        away = rot.unit(np.array([0.25 * float(np.sign(d[0]) if abs(d[0]) > 0.5 else 0.0), side, -0.2 if side else 0.6])
                        + (d * 0.8 if side == 0 else 0))  # fmt: skip
        leaf = not subject.children(link.id)
        if part == "link_cover":
            pieces = kit.link_cover(s, e, r, (0.8 if leaf else 0.92) * r, LATERAL, seam)
        elif part == "head_module":
            pieces = kit.head_module(s, b, r, LATERAL)
        elif part == "chain_segments":
            pieces = kit.chain_segments(s, e, r, LATERAL)
        else:
            raise ValueError(f"the shell kit has no cover part {part!r}")
        add(key, pieces, link.id, part, key, away * unit * depth_of(link), 1, trimmed=trim[link.id])
    for link in subject.links:
        gj = joints.get(link.id)
        if gj is None or gj.id not in housing:
            continue
        h, key = housing[gj.id], f"housing_{gj.id}"
        k = scale[key]
        if h["part"] == "hinge_housing":
            out = h["axis"] * unit * 0.5
            add(key, kit.hinge_housing(h["axis"], h["radius"] * k, h["width"] * k, h["shift"] * k, not h["sided"]),
                link.id, h["part"], key, out, 2, joint=gj.id)  # fmt: skip
            if h["motor"]:
                add(f"actuator_{gj.id}", kit.actuator(h["axis"], h["motor"][0] * k, h["motor"][1] * k, (h["outer"] + h["motor"][1] / 2) * k),
                    link.id, "actuator", key, out * 1.5, 2, joint=gj.id)  # fmt: skip
        else:
            axes = (
                h["axes"]
                if len(h["axes"]) == 2
                else [h["axes"][0], rot.unit(np.cross(h["axes"][0], [0.3, 0.2, 0.9]))]
            )
            out = rot.unit(np.array([0.0, side_of(link) or 0.0, 0.4])) * unit * 0.5
            add(
                key,
                kit.gimbal_housing(axes[0], axes[1], h["radius"] * k),
                link.id,
                h["part"],
                key,
                out,
                2,
                joint=gj.id,
            )
    for effector, (link, r) in pads.items():
        key = f"pad_{effector}"
        down = Rw[link.id][0].T @ np.array([0.0, 0.0, -1.0])
        add(
            key,
            kit.foot_pad(segs[link.id][1], down, r * scale[key]),
            link.id,
            "foot_pad",
            key,
            down * unit * 0.4,
            2,
            effector=effector,
        )

    ctx.write_bytes("shell.glb", glb.write(nodes, project.meta("shell").model_dump(mode="json")))
    ctx.write_model("shell", Shell(
        meta=project.meta("shell"),
        note="Concept shell assembled from kit parts on the fitted model. The parts carry no mass and no collision role, "
             "and are not a design for manufacture; actuators are placeholders.",
        covers=covers, clearance_m=round(gap, 5), smallest_gap_m=round(smallest, 5), overlap_pairs=exceptions,
    ))  # fmt: skip
    ids = {l.id for l in subject.links}
    ctx.gate("covers_bound", "Every link has a cover bound to its id", {c.link for c in covers if c.stage == 1} == ids,
             blocking=True, value=len(covers))  # fmt: skip
    ctx.gate("interpenetration", "Shell parts that touch over the fitted motion", not exceptions, value=len(exceptions),
             threshold="0", blocking=bool(p["interpenetration_blocking"]),
             detail="; ".join(f"{x['a']} / {x['b']}: {x['depth_m'] * 1000:.0f} mm at phase {x['at_cycle']}" for x in exceptions)
             or f"none; smallest gap {smallest * 1000:.1f} mm between parts that are not joined ")  # fmt: skip
    shrunk = {k: round(v, 3) for k, v in scale.items() if v < 0.999}
    ctx.numbers.update({"parts": len(covers), "exceptions": len(exceptions), "smallest_gap_m": round(smallest, 5),
                        "shrunk_to_fit": shrunk, "trim_m": {k: [round(x, 4) for x in v] for k, v in trim.items()}})  # fmt: skip


def _ancestors(subject, link_id: str) -> list[str]:
    out = []
    cur = subject.link(link_id)
    while cur.parent is not None:
        out.append(cur.parent)
        cur = subject.link(cur.parent)
    return out
