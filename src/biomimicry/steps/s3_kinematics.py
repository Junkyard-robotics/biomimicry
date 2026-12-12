"""Step 3: kinematic identification and checks."""

from __future__ import annotations

import numpy as np

from biomimicry.contracts import Provenance, derived
from biomimicry.contracts.models import (
    Ambiguity,
    Candidate,
    Coordinate,
    GraphJoint,
    GraphLink,
    KinematicGraph,
    Loops,
    PathSignature,
    ProfileSignature,
    Signatures,
)
from biomimicry.export import bvh, glb, mjcf, signatures, urdf
from biomimicry.export.mesh import Mesh
from biomimicry.fit import frames, joints
from biomimicry.fit import rotations as rot
from biomimicry.fit.model import KinematicModel, MJoint
from biomimicry.project import Ctx
from biomimicry.project.io import clean
from biomimicry.steps.common import skeleton_subject
from biomimicry.steps.s1_skeleton import dimension
from biomimicry.subjects import load_subject

OBSERVED = {"observed", "measured"}


def build_model(
    subject, rest: dict[str, np.ndarray], fits: dict[str, joints.JointFit]
) -> KinematicModel:
    root = subject.root
    c_rest = np.mean([rest[k] for k in root.points], axis=0)
    frame_origin = {root.id: c_rest}
    points = {k: (root.id, rest[k] - c_rest) for k in root.points}
    mj = []
    for link in subject.links:
        if link.parent is None:
            continue
        frame_origin[link.id] = rest[link.origin]
        f = fits[link.id]
        mj.append(
            MJoint(
                link.joint,
                link.parent,
                link.id,
                f.model,
                rest[link.origin] - frame_origin[link.parent],
                f.home,
                f.axes,
            )
        )
        for k in link.keypoints:
            points[k] = (link.id, rest[k] - rest[link.origin])
    return KinematicModel(root.id, mj, points)


def segments_of(subject, rest: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Capsule end points of every link in its own frame."""
    root = subject.root
    c_rest = np.mean([rest[k] for k in root.points], axis=0)
    out = {root.id: (np.mean([rest[k] for k in subject.reference[0]], axis=0) - c_rest,
                     np.mean([rest[k] for k in subject.reference[1]], axis=0) - c_rest)}  # fmt: skip
    for link in subject.links:
        if link.parent is not None:
            out[link.id] = (np.zeros(3), rest[link.tip] - rest[link.origin])
    return out


def load_model(project) -> tuple[KinematicModel, dict]:
    """The fitted model of a project and its cycle (root pose and coordinates), from the files."""
    graph = project.load("kinematic_graph")
    mj = [MJoint(j.id, j.parent, j.child, j.type, np.array(j.origin_m), rot.exp(np.array(j.home)),
                 np.array([c.axis_child for c in j.coordinates]).reshape(-1, 3)) for j in graph.joints]  # fmt: skip
    points = {k: (l.id, np.array(v)) for l in graph.links for k, v in l.points_m.items()}
    model = KinematicModel(graph.root, mj, points)
    q = np.radians(
        np.array([c.trajectory_deg for j in graph.joints for c in j.coordinates]).T.reshape(
            -1, model.ndof
        )
    )
    cycle = {"root_position": np.array(graph.root_trajectory["position_m"]), "root_rotation": np.array(graph.root_trajectory["rotation"]),
             "q": q, "stride": np.array(graph.stride_m)}  # fmt: skip
    return model, cycle


def bootstrap_positions(
    fused: dict, cameras, sel: list[int], scale: float, n: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Replicates of the 3D cycle from resampled cycles, cameras held fixed (changes in metres).

    A replicate moves every view's mean cycle to the mean of a resample of its cycles; the
    change is carried to 3D through the cameras' linear rows. What a camera does not see does
    not move, so template-held directions show no spread: they are reported as unobserved,
    not as certain.
    """
    out = []
    if "boot3d" in fused:
        stack, w = (
            fused["boot3d"][:, :, sel].astype(float),
            fused["boot3d_weight"][:, :, sel].astype(float),
        )
        base = (stack * w[..., None]).sum(0) / np.maximum(w.sum(0), 1e-9)[..., None]
        for _ in range(n):
            pick = rng.integers(0, len(stack), len(stack))
            rep = (stack[pick] * w[pick][..., None]).sum(0) / np.maximum(w[pick].sum(0), 1e-9)[
                ..., None
            ]
            out.append((rep - base) * scale)
        return out
    views = [str(v) for v in fused["views"]]
    cams = {c.view: c for c in cameras.cameras}
    stacks = {
        v: (
            fused[f"boot__{v}"][:, :, sel].astype(float),
            fused[f"bootw__{v}"][:, :, sel].astype(float),
        )
        for v in views
    }
    rows = {v: np.array(cams[v].rotation)[:2] * float(cams[v].scale) for v in views}
    for _ in range(n):
        A = np.zeros((*next(iter(stacks.values()))[0].shape[1:3], 3, 3))
        b = np.zeros(A.shape[:-1])
        for v in views:
            stack, w = stacks[v]
            base = (stack * w[..., None]).sum(0) / np.maximum(w.sum(0), 1e-9)[..., None]
            pick = rng.integers(0, len(stack), len(stack))
            rep = (stack[pick] * w[pick][..., None]).sum(0) / np.maximum(w[pick].sum(0), 1e-9)[
                ..., None
            ]
            wv = float(cams[v].weight) * (w.sum(0) > 0)
            A += wv[..., None, None] * (rows[v].T @ rows[v])
            b += wv[..., None] * ((rep - base) @ rows[v])
        out.append(
            np.einsum("kjab,kjb->kja", np.linalg.pinv(A, rcond=1e-6, hermitian=True), b) * scale
        )
    return out


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["kinematics"]
    capture = project.load("capture")
    cameras = project.load("cameras")
    sk = project.load("skeleton")
    gait = project.load("gait")
    motion = project.load_arrays("motion.npz")
    fused = project.load_arrays("fused.npz")
    subject, rest, names = skeleton_subject(sk)
    template = load_subject(sk.subject_class)
    K = len(motion["positions"])
    period = float(gait.period_s.value)
    stride = motion["stride"]
    stride_len = float(np.linalg.norm(stride))
    data_prov = Provenance(capture.provenance)
    kin_prov = derived(data_prov)
    mode = capture.mode
    links = [l.id for l in subject.links]
    R = {l: rot.exp(motion["link_rotation"][:, i]) for i, l in enumerate(links)}
    s_dir = {l: motion["sigma_direction"][:, i] for i, l in enumerate(links)}
    s_roll = {l: motion["sigma_roll"][:, i] for i, l in enumerate(links)}
    positions = motion["positions"]
    conf_kp = {n: float(np.mean(motion["confidence"][:, j])) for j, n in enumerate(names)}
    forced = dict(p.get("alternatives") or {})
    motion_meta = project.load("motion")
    held = dict(
        motion_meta.not_observed_reasons
    )  # links held in the standing pose by the motion step
    forced |= {subject.link(l).joint: "fixed" for l in held if subject.link(l).joint}
    rng = np.random.default_rng(ctx.seed)

    # -- 1, 2: axis fitting; the type starts from the anatomical prior of the subject config -------
    effectors = list(subject.end_effectors)
    solver = "mink" if "solver_q" in motion else "geometric"
    stance = np.array([gait.contact[e] for e in effectors], dtype=bool).T
    e_idx = [names.index(e) for e in effectors]

    def link_rotations(X: np.ndarray):
        """Link rotations and their uncertainties for a cycle of positions, by the solver of step 2."""
        Rg, sd, sr, _ = frames.link_frames(
            X - motion["root_position"][:, None], subject, names, rest, motion["spread"]
        )
        if solver == "mink":
            from biomimicry.adapters import mink_ik

            planted = mink_ik.planted_targets(positions[:, e_idx], stance, stride)
            w = np.clip(motion["confidence"], 0.05, 1.0)
            Rg = mink_ik.solve(
                subject,
                names,
                rest,
                X,
                w,
                planted,
                stance,
                float(ctx.params["motion"]["stance_cost"]),
                float(ctx.params["motion"]["posture_cost"]),
                start=motion["solver_q"],
            ).rotations
        return Rg, sd, sr  # fmt: skip

    def relative(Rset, sd, sr, link):
        Q = np.einsum("kji,kjl->kil", Rset[link.parent], Rset[link.id])
        return Q, np.hypot(sd[link.id], sd[link.parent]), np.hypot(sr[link.id], sr[link.parent])

    cam_forward = np.array(cameras.cameras[0].rotation)[2] if mode == "A" else None

    def unseen(f: joints.JointFit, link) -> bool:
        """A single camera does not see a rotation about an axis that lies across its line of sight."""
        if cam_forward is None or not f.dof or not np.isfinite(f.score):
            return False
        world = joints.world_axes(f, R[link.parent])
        return any(abs(float(np.mean(world[:, i] @ cam_forward))) < 0.7 for i in range(f.dof))

    free: dict[str, list[joints.JointFit]] = {}  # fits with equal priors: what the data alone says
    bones = {}
    moving = [l for l in subject.links if l.parent is not None]
    for link in moving:
        bones[link.id] = rot.unit(rest[link.tip] - rest[link.origin])
        Q, sb, sr = relative(R, s_dir, s_roll, link)
        free[link.id] = joints.select(Q, bones[link.id], sb, sr, None, p)

    # -- 3: bootstrap over cycles: scores of every model and axes of every model, per resample -----
    all_names = [str(n) for n in fused["names"]]
    sel = [all_names.index(n) for n in names]
    scale = float(sk.scale.value)
    n_boot = int(p["bootstrap"])
    cycles_used = min(
        [len(fused[k]) for k in fused if k.startswith("boot__")] or [len(fused.get("boot3d", []))]
    )
    cutoff = float(ctx.params["fusion"]["smooth_cutoff_harmonic"])

    def refit(X: np.ndarray):
        """Scores and axes of every model of every joint on a changed cycle, restarted from the full fits."""
        Rb, sdb, srb = link_rotations(X)
        scores, axes = {}, {}
        for link in moving:
            start = {f.model: f for f in free[link.id]}
            Q, sb, sr = relative(Rb, sdb, srb, link)
            again = joints.select(Q, bones[link.id], sb, sr, None, p, start=start)
            scores[link.id] = {f.model: float(f.score) for f in again}
            axes[link.id] = {
                f.model: f.axes_parent() for f in again if f.dof and np.isfinite(f.score)
            }
        return scores, axes

    boot_scores: dict[str, list[dict[str, float]]] = {l.id: [] for l in moving}
    boot_axes: dict[str, list[dict[str, np.ndarray]]] = {l.id: [] for l in moving}
    # The data may replace an anatomical prior only with enough pooled cycles; with fewer, the
    # resamples still give the spread of the axes, and every joint type is its prior.
    types_from_data = cycles_used >= int(p["type_cycles"])
    if n_boot and cycles_used >= 3:
        for delta in bootstrap_positions(fused, cameras, sel, scale, n_boot, rng):
            scores, axes = refit(positions + rot.periodic_smooth(delta, cutoff))
            for l in boot_scores:
                boot_scores[l].append(scores[l])
                boot_axes[l].append(axes[l])
    else:
        ctx.notes.append(
            f"bootstrap skipped: {cycles_used} cycles available, 3 needed; joint types are the priors"
        )

    # -- decision: the prior, unless one alternative wins the resamples by a set margin (V20) ------
    ranked: dict[str, list[joints.JointFit]] = {}
    decisions: dict[str, dict] = {}
    if not types_from_data:
        ctx.notes.append(
            f"joint types are the anatomical priors: {cycles_used} pooled cycles, {p['type_cycles']} needed "
            "before the data may replace one"
        )
    for link in moving:
        d = joints.decide(
            link.expected,
            free[link.id],
            boot_scores[link.id] if types_from_data else [],
            float(p["replace_share"]),
            float(p["replace_margin"]),
            {f.model for f in free[link.id] if unseen(f, link)},
        )
        if forced.get(link.joint):
            d["model"], d["forced"] = forced[link.joint], True
        decisions[link.id] = d
        ranked[link.id] = sorted(free[link.id], key=lambda f, m=d["model"]: (f.model != m, f.score))
    fits = {l: r[0] for l, r in ranked.items()}
    spread: dict[str, list[float]] = {l: [] for l in fits}
    for l, f in fits.items():
        seen = [a[f.model] for a in boot_axes[l] if f.model in a]
        if seen and f.dof:
            ref = f.axes_parent()
            spread[l] = [float(np.degrees(np.sqrt(np.mean([rot.angle_between(s[i], ref[i], axial=True) ** 2 for s in seen]))))
                         for i in range(f.dof)]  # fmt: skip

    # -- stability: the same decision on inputs perturbed by the noise of the fused points ---------
    # Each perturbed run is scored like a resample. The type of a joint has changed when the rule,
    # applied to the perturbed runs, gives another type than the one chosen above.
    n_stab = int(p["stability_runs"])
    changed: dict[str, str] = {}
    favour: dict[str, dict[str, int]] = {}
    axis_dev: dict[str, list[float]] = {l: [] for l in fits}
    stab_rng = np.random.default_rng(ctx.seed + 1)
    noise_sigma = np.nan_to_num(motion["spread"], nan=0.0)
    seen_axes: dict[str, list[np.ndarray]] = {l: [] for l in fits}
    stab_scores: dict[str, list[dict[str, float]]] = {l.id: [] for l in moving}
    for _ in range(n_stab):
        noise = rot.periodic_smooth(
            stab_rng.normal(size=positions.shape) * noise_sigma[..., None], cutoff
        )
        scores, axes = refit(positions + noise)
        for link in moving:
            stab_scores[link.id].append(scores[link.id])
            if fits[link.id].model in axes[link.id]:
                seen_axes[link.id].append(axes[link.id][fits[link.id].model])
    for link in moving:
        d = decisions[link.id]
        if d.get("forced") or not stab_scores[link.id] or not types_from_data:
            continue
        again = joints.decide(
            link.expected,
            free[link.id],
            stab_scores[link.id],
            float(p["replace_share"]),
            float(p["replace_margin"]),
            {f.model for f in free[link.id] if unseen(f, link)},
        )
        # a type that replaced the prior must also win the perturbed runs; a kept prior must not lose them
        # (moving between a prior and its stand-in is not a change of type: the joint is the prior by
        # anatomy either way, and the stand-in is already listed as such)
        if again["model"] not in (d["model"], d["prior"] if d["stand_in"] else d["model"]):
            changed[link.joint] = again["model"]
        favour[link.joint] = {m: round(w * n_stab) for m, w in again["wins"].items()}
    for l, f in fits.items():
        if seen_axes[l] and f.dof:
            ref = f.axes_parent()
            axis_dev[l] = [float(np.degrees(np.sqrt(np.mean([rot.angle_between(s[i], ref[i], axial=True) ** 2 for s in seen_axes[l]]))))
                           for i in range(f.dof)]  # fmt: skip

    # -- 5: inverse kinematics of the fitted graph against the Step 2 cycle ------------------------
    model = build_model(subject, rest, fits)
    root_idx = [names.index(k) for k in subject.root.points]
    root_pos = positions[:, root_idx].mean(1)
    root_rot = motion["root_rotation"].copy()
    q = (
        np.concatenate([fits[j.child].angles for j in model.joints], axis=1)
        if model.ndof
        else np.zeros((K, 0))
    )
    direct = np.linalg.norm(model.keypoints(root_pos, root_rot, q, names) - positions, axis=-1)
    weights = np.array([max(conf_kp[n], 0.05) for n in names])
    # the fitted graph follows the step-2 keypoints: mink on the MuJoCo model of the graph
    from biomimicry.adapters import mink_ik

    sk_links = {l.id: l for l in sk.links}
    radii = {l.id: float(sk_links[l.id].radius_m.value) for l in subject.links}
    segs = segments_of(subject, rest)
    header = (f"Junkyard Biomimicry {project.file.name}: fitted kinematic model, estimated from media. "
              "Kinematics only: masses are nominal, there are no joint ranges and no contacts.")  # fmt: skip
    import mujoco

    graph_model = mujoco.MjModel.from_xml_string(
        mjcf.build(model, project.file.name, radii, segs, header)
    )
    solved, _ = mink_ik.track(graph_model, [f"kp_{n}" for n in names], positions, np.tile(weights, (K, 1)),
                              mjcf.qpos_of(root_pos, root_rot, q), np.full(graph_model.nv, 1e-4), max_iterations=30, lm_damping=0.05)  # fmt: skip
    root_pos, q = solved[:, :3], solved[:, 6:]
    root_rot = rot.log(rot.rx(solved[:, 3]) @ rot.ry(solved[:, 4]) @ rot.rz(solved[:, 5]))
    h = int(ctx.params["motion"]["harmonics"])
    root_rot = np.unwrap(root_rot, axis=0)
    root_pos, root_rot, q = (
        rot.periodic_lowpass(a, h) for a in (root_pos, root_rot, np.unwrap(q, axis=0))
    )
    fitted = model.keypoints(root_pos, root_rot, q, names)
    err = np.linalg.norm(fitted - positions, axis=-1)
    per_joint = {n: float(np.sqrt(np.mean(err[:, j] ** 2))) for j, n in enumerate(names)}
    effectors = list(subject.end_effectors)
    per_foot = {e: {"rms_m": per_joint[e], "max_m": float(err[:, names.index(e)].max()),
                    "max_over_stride": float(err[:, names.index(e)].max() / max(stride_len, 1e-9))} for e in effectors}  # fmt: skip

    # workspace and distance to singular configurations, per foot
    Rw, pw = model.fk(root_pos, root_rot, q)
    Rroot = Rw[model.root]
    workspace = {}
    for e in effectors:
        j = names.index(e)
        chain = subject.chain(e)
        local = np.einsum("kji,kj->ki", Rroot, fitted[:, j] - pw[model.root])
        base = np.einsum(
            "kji,kj->ki", Rroot, fitted[:, names.index(chain[0].origin)] - pw[model.root]
        )
        leg = sum(float(np.linalg.norm(rest[l.tip] - rest[l.origin])) for l in chain)
        dofs = model.chain_dofs(chain[-1].id)
        sv = np.array([np.linalg.svd(model.point_jacobian(e, root_pos[k], root_rot[k], q[k], dofs), compute_uv=False)[: min(3, len(dofs))]
                       for k in range(K)]) / leg if dofs else np.zeros((K, 1))  # fmt: skip
        reach = np.linalg.norm(local - base, axis=-1) / leg
        workspace[e] = {
            "frame": "root link", "observed_box_min_m": local.min(0), "observed_box_max_m": local.max(0),
            "leg_length_m": leg, "observed_reach_min": float(reach.min()), "observed_reach_max": float(reach.max()),
            "chain_dof": len(dofs), "singularity_measure_min": float(sv[:, -1].min()), "singularity_measure_at_cycle": float(np.argmin(sv[:, -1]) / K),
            "note": "smallest singular value of the foot Jacobian over leg length; 0 is singular. Observed over one cycle, not a limit.",
        }  # fmt: skip

    # -- 4: assemble the graph ------------------------------------------------------------------
    small, big_spread, close = (
        float(p["small_range_deg"]),
        float(p["bootstrap_spread_deg"]),
        float(p["margin_small"]),
    )
    g_joints, ambiguities, reasons = [], [], []
    for mjoint in model.joints:
        link = subject.link(mjoint.child)
        order = ranked[link.id]
        f = order[0]
        qs = np.degrees(q[:, model.slices[mjoint.id]])
        runner = next((c for c in order[1:] if np.isfinite(c.score)), None)
        margin = float(runner.score - f.score) if runner and np.isfinite(f.score) else None
        base = min(conf_kp[link.tip], conf_kp[link.origin])
        m_factor = 1.0 if margin is None else float(1 - np.exp(-max(margin, 0.0) / close))
        if (
            decisions[link.id]["prior"] == f.model
        ):  # held by anatomy: the data does not have to carry it alone
            m_factor = max(m_factor, 0.5)
        world = joints.world_axes(f, R[link.parent])
        coords, flagged = [], []
        for i in range(f.dof):
            rng_deg = float(np.ptp(qs[:, i]))
            sp = spread[link.id][i] if spread[link.id] else None
            prov = kin_prov
            if cam_forward is not None and abs(float(np.mean(world[:, i] @ cam_forward))) < 0.7:
                prov = (
                    Provenance.synthetic
                )  # a rotation the single camera cannot see: held by the template
                flagged.append(
                    (
                        "synthetic_only",
                        f"axis {i}",
                        "the single view does not see this rotation; it follows the template",
                    )
                )
            elif data_prov == Provenance.synthetic:
                flagged.append(
                    ("synthetic_only", f"axis {i}", "every source of this capture is synthetic")
                )
            if rng_deg < small:
                flagged.append(
                    (
                        "small_range",
                        f"axis {i}",
                        f"observed range {rng_deg:.1f} deg is under {small:.0f} deg",
                    )
                )
            if sp is not None and sp > big_spread:
                flagged.append(
                    (
                        "bootstrap_spread",
                        f"axis {i}",
                        f"axis moves {sp:.1f} deg across resampled cycles",
                    )
                )
            if (
                abs(float(f.axes[i] @ bones[link.id])) > 0.7
                and float(np.mean(s_roll[link.id])) > 0.35
            ):
                flagged.append(
                    (
                        "unobserved_axis",
                        f"axis {i}",
                        "the axis runs along the bone and the roll about the bone is poorly seen",
                    )
                )
            c = base * min(1.0, rng_deg / small) / (1.0 + ((sp or 0.0) / big_spread) ** 2)
            coords.append(Coordinate(
                id=f"{mjoint.id}:{i}", axis_parent=np.round(f.home @ f.axes[i], 5).tolist(), axis_child=np.round(f.axes[i], 5).tolist(),
                observed_range_deg=[round(float(qs[:, i].min()), 2), round(float(qs[:, i].max()), 2)],
                trajectory_deg=np.round(qs[:, i], 3).tolist(), confidence=round(float(c), 3), provenance=prov, axis_spread_deg=None if sp is None else round(sp, 2),
            ))  # fmt: skip
        if margin is not None and margin < close and runner is not None:
            flagged.append(
                (
                    "close_alternative",
                    "type",
                    f"{runner.model} scores {margin:+.1f} against {f.model} on the data alone",
                )
            )
        for reason, parameter, detail in flagged:
            ambiguities.append(
                Ambiguity(joint=mjoint.id, parameter=parameter, reason=reason, detail=detail)
            )
        j_conf = (
            float(
                np.mean([c.confidence for c in coords])
                if coords
                else base / (1.0 + (f.residual_deg / 5.0) ** 2)
            )
            * m_factor
        )
        j_prov = (
            Provenance.synthetic if any(c.provenance == "synthetic" for c in coords) else kin_prov
        )
        d = decisions[link.id]
        if link.joint in forced:
            chosen_by = "set by hand with `compare`/`set`"
        elif d["replaced"]:
            chosen_by = (f"replaces the prior {d['prior']}: best in {d['wins'].get(f.model, 0):.0%} of resampled cycles, "
                         f"median margin {d['margin']}")  # fmt: skip
        elif d["stand_in"]:
            chosen_by = f"stands in for the prior {d['prior']}, which has a coordinate this capture does not show"
        elif d["prior"] == f.model:
            chosen_by = "anatomical prior of the subject config" + (
                f"; {d['runner']} best in {d['wins'].get(d['runner'], 0):.0%} of resampled cycles, not enough to replace it"
                if d["runner"] else "")  # fmt: skip
        else:
            chosen_by = "lowest score (no prior for this joint)"
        if d["runner"] and not d["replaced"] and d["wins"].get(d["runner"], 0) >= 0.5:
            flagged.append(("close_alternative", "type", f"{d['runner']} has the best score in {d['wins'][d['runner']]:.0%} of resampled cycles"))  # fmt: skip
        if link.joint in changed:
            flagged.append(("unstable_type", "type", f"the perturbed runs give {changed[link.joint]}: {favour.get(link.joint)}"))  # fmt: skip
        ranges = ", ".join(
            f"{c.observed_range_deg[1] - c.observed_range_deg[0]:.0f} deg" for c in coords
        )
        reason = (f"{f.model} ({chosen_by}): leftover rotation {f.residual_deg:.1f} deg RMS"
                  + (f", observed range {ranges}" if coords else "")
                  + (f"; next best {runner.model} at +{margin:.1f}" if margin is not None else "")
                  + (f"; the subject config expects {link.expected}" if link.expected else ""))  # fmt: skip
        reasons.append((mjoint.id, reason, [x for x in flagged]))
        cands = []
        for c in order:
            if getattr(c, "degenerate", False) and c.model != f.model:
                # its spare axis is arbitrary: publishing it would be publishing round-off
                cands.append(
                    Candidate(
                        model=c.model,
                        dof=c.dof,
                        residual_deg=round(c.residual_deg, 3),
                        score=1e9,
                        prior=round(c.prior, 4),
                        degenerate=True,
                    )
                )
                continue
            cands.append(Candidate(
                model=c.model, dof=c.dof, residual_deg=round(c.residual_deg, 3), score=round(float(c.score), 2) if np.isfinite(c.score) else 1e9,
                prior=round(c.prior, 4), home=np.round(rot.log(c.home), 6).tolist(),
                coordinates=[Coordinate(id=f"{mjoint.id}:{i}", axis_parent=np.round(c.home @ c.axes[i], 5).tolist(), axis_child=np.round(c.axes[i], 5).tolist(),
                                        observed_range_deg=[round(float(np.degrees(c.angles[:, i].min())), 2), round(float(np.degrees(c.angles[:, i].max())), 2)],
                                        trajectory_deg=np.round(np.degrees(c.angles[:, i]), 3).tolist(), confidence=round(base, 3), provenance=j_prov)
                             for i in range(c.dof)],
            ))  # fmt: skip
        g_joints.append(GraphJoint(
            id=mjoint.id, parent=mjoint.parent, child=mjoint.child, type=f.model, origin_m=np.round(mjoint.origin, 6).tolist(),
            home=np.round(rot.log(f.home), 6).tolist(), coordinates=coords, confidence=round(j_conf, 3), provenance=j_prov,
            residual_deg=round(f.residual_deg, 3), margin=None if margin is None else round(margin, 2), reason=reason, candidates=cands,
            ambiguous=bool(flagged) and any(r[0] != "synthetic_only" or "single view" in r[2] for r in flagged),
            observed=link.id not in held,
            observed_note=f"not observed: {held[link.id]}; held in the standing pose" if link.id in held else None,
        ))  # fmt: skip
    g_links = []
    for link in subject.links:
        s = sk_links[link.id]
        quantities = [x for x in (s.length_m, s.radius_m) if x is not None] + [
            j.rest_position_m for j in sk.joints if j.present and j.link == link.id
        ]
        g_links.append(GraphLink(
            id=link.id, parent=link.parent, tip_m=None if link.tip is None else np.round(rest[link.tip] - rest[link.origin], 6).tolist(),
            points_m={k: np.round(off, 6).tolist() for k, (owner, off) in model.points.items() if owner == link.id},
            length_m=None if s.length_m is None else s.length_m.value, radius_m=s.radius_m.value,
            provenance=(s.length_m or s.radius_m).provenance, confidence=float((s.length_m or s.radius_m).confidence or 0.0),
            credibility=round(float(np.mean([x.provenance in OBSERVED for x in quantities])) if quantities else 0.0, 3),
        ))  # fmt: skip

    # -- 6: exports, replay ---------------------------------------------------------------------
    target = 1.0
    for key, val in project.requirements.target_scale.items():
        spec = template.dimensions.get(key[:-2] if key.endswith("_m") else key)
        have = dimension(rest, spec, subject.end_effectors) if spec else None
        if have and val.value:
            target = float(val.value) / have
            break
    xml = mjcf.build(model, project.file.name, radii, segs, header)
    xml = mjcf.build(model, project.file.name, radii, segs, header, mjcf.servo_gains(xml))
    ctx.write_text("robot.mjcf", xml)
    qpos = mjcf.qpos_of(root_pos, root_rot, q)
    rep = mjcf.replay(xml, qpos, period, [f"kp_{n}" for n in names])
    kin_err = float(np.linalg.norm(rep["kinematic"] - fitted, axis=-1).max()) * target
    foot_idx = [names.index(e) for e in effectors]
    ctl_err = (
        float(np.linalg.norm(rep["controlled"][:, foot_idx] - fitted[:, foot_idx], axis=-1).max())
        * target
    )
    urdf_path = project.path("robot.urdf")
    ctx.write_text("robot.urdf", urdf.build(model, project.file.name, radii, segs, header))
    try:
        pin_err = (
            float(
                np.linalg.norm(
                    urdf.pinocchio_points(urdf_path, model, root_pos, root_rot, q, names) - fitted,
                    axis=-1,
                ).max()
            )
            * target
        )
        pin_note = None
    except Exception as exc:  # reported by the gate below, never hidden
        pin_err, pin_note = None, f"{type(exc).__name__}: {exc}"
    ctx.write_text("export/motion.bvh", bvh.build(model, root_pos, root_rot, q, period))
    # joint angles over the cycle as a table: one row per sample, degrees, plus the root pose
    heads = [
        "phase",
        "time_s",
        "root_x_m",
        "root_y_m",
        "root_z_m",
        "root_rx_deg",
        "root_ry_deg",
        "root_rz_deg",
    ]
    heads += [f"{j.id}:{i}_deg" for j in model.joints for i in range(len(j.axes))]
    table = np.column_stack([np.arange(len(q)) / len(q), np.arange(len(q)) * period / len(q), root_pos,
                             np.degrees(root_rot), np.degrees(q)])  # fmt: skip
    ctx.write_text("export/joint_angles.csv", ",".join(heads) + "\n"
                   + "\n".join(",".join(f"{x:.5f}" for x in row) for row in table) + "\n")  # fmt: skip
    # the same cycle as an animated glTF: the body segments of step 1 carried by the fitted model
    _, body = glb.read(project.path("body.glb").read_bytes())
    Rk, pk = model.fk(root_pos, root_rot, q)
    loop = lambda a: np.concatenate([a, a[:1]])  # noqa: E731  (close the cycle)
    ctx.write_bytes("export/motion.glb", glb.write(
        [{"name": n["name"], "mesh": Mesh(n["vertices"].astype(float), n["faces"].astype(int)), "color": (0.72, 0.74, 0.78),
          "extras": n["extras"] | {"motion_provenance": str(getattr(kin_prov, "value", kin_prov))}} for n in body if n["name"] in Rk],
        project.meta("kinematic_graph").model_dump(mode="json") | {"note": "computed motion of the fitted kinematic model, one gait cycle, looped; the root stays in place"},
        animation={"name": "gait cycle", "times": np.arange(len(q) + 1) * period / len(q),
                   "translation": {l: loop(pk[l] - root_pos + root_pos.mean(0)) for l in Rk},
                   "rotation": {l: loop(Rk[l]) for l in Rk}},
    ))  # fmt: skip
    ctx.write_model(
        "loops",
        Loops(
            meta=project.meta("loops"),
            loops=[],
            note="The fitted graph is a tree: no kinematic loop.",
        ),
    )

    # -- 7: signatures --------------------------------------------------------------------------
    paths, profiles = {}, {}
    for e in effectors:
        local = np.einsum("kji,kj->ki", Rroot, fitted[:, names.index(e)] - pw[model.root])
        sig = signatures.path_signature(local)
        paths[e] = PathSignature(**{k: (np.round(v, 6).tolist() if isinstance(v, np.ndarray) else v) for k, v in sig.items()},
                                 provenance=kin_prov, confidence=round(conf_kp[e], 3))  # fmt: skip
    for gj in g_joints:
        for c in gj.coordinates:
            sig = signatures.profile_signature(np.array(c.trajectory_deg))
            profiles[c.id] = ProfileSignature(
                **sig, provenance=c.provenance, confidence=c.confidence
            )
    sig_problems = signatures.problems(
        {k: v.descriptor for k, v in paths.items()}, {k: v.descriptor for k, v in profiles.items()}
    )
    ctx.write_model("signatures", Signatures(
        meta=project.meta("signatures"), library=signatures.library_info(), paths=paths, profiles=profiles,
        motion_signature={"input": {"kind": "cycle", "unit": "cycle", "samples": K}, "output": {"kind": "foot paths in the root link frame and joint angles", "units": ["m", "deg"]},
                          "paths": {k: v.descriptor for k, v in paths.items()}, "profiles": {k: v.descriptor for k, v in profiles.items()}},
    ))  # fmt: skip

    validation = {
        "ik_residual_m": {"per_joint_rms": per_joint, "overall_rms": float(np.sqrt(np.mean(err**2))), "before_refinement_rms": float(np.sqrt(np.mean(direct**2)))},
        "per_foot": per_foot, "stride_length_m": stride_len,
        "mujoco": {"kinematic_max_m": kin_err, "position_control_foot_max_m": ctl_err, "slow_factor": rep["slow_factor"], "tracking_max_rad": rep["tracking_rad"],
                   "at_target_scale": target},
        "pinocchio": {"max_m": pin_err, "error": pin_note}, "bootstrap": {"replicates": n_boot if cycles_used >= 3 else 0, "cycles": int(cycles_used)},
    }  # fmt: skip
    ctx.write_model("kinematic_graph", KinematicGraph(
        meta=project.meta("kinematic_graph"), root=model.root,
        root_trajectory={"position_m": np.round(root_pos, 6).tolist(), "rotation": np.round(root_rot, 6).tolist()},
        stride_m=np.round(stride, 6).tolist(), links=g_links, joints=g_joints, dof=model.ndof, ambiguities=ambiguities,
        validation=clean(validation), workspace=clean(workspace),
    ))  # fmt: skip
    ctx.write_arrays("kinematics.npz", "kinematics", {"positions": fitted, "root_position": root_pos, "root_rotation": root_rot, "q": q,
                                                      "replay_controlled": rep["controlled"], "names": np.array(names), "coordinates": np.array(model.coordinate_names())})  # fmt: skip

    # -- 8: explain -----------------------------------------------------------------------------
    lines = ["## Why each joint type was chosen", "",
             "Each joint was fitted as fixed, hinge, two-axis and ball. The score adds the leftover rotation (in units of its uncertainty), "
             "a charge per parameter and the prior from the subject config; the lowest score wins.", ""]  # fmt: skip
    for jid, reason, flagged in reasons:
        lines.append(f"- **{jid}**: {reason}.")
        for r, parameter, detail in flagged:
            lines.append(f"  - ambiguous ({r.replace('_', ' ')}, {parameter}): {detail}.")
    lines += ["", "## What stays ambiguous", ""]
    if ambiguities:
        counts: dict[str, int] = {}
        for a in ambiguities:
            counts[a.reason] = counts.get(a.reason, 0) + 1
        lines.append(
            ", ".join(f"{n} x {r.replace('_', ' ')}" for r, n in sorted(counts.items()))
            + ". Details are listed per joint above and in `kinematic_graph.json`."
        )
    else:
        lines.append("Nothing was flagged.")
    lines += ["", "Observed ranges are what this one cycle shows. They are not joint limits.", ""]
    ctx.write_text("reports/explain.md", "\n".join(lines))

    # -- gates ----------------------------------------------------------------------------------
    thr = float(p["foot_path_fraction"])
    worst = max(v["max_over_stride"] for v in per_foot.values())
    ctx.gate(
        "foot_paths",
        "Fitted model against Step 2 foot paths (share of stride length)",
        worst <= thr,
        value=worst,
        threshold=f"<= {thr}",
        blocking=True,
    )
    tol = float(p["replay_tolerance_m"])
    ctx.gate(
        "mjcf_loads",
        "MJCF loads in MuJoCo and reproduces the fitted model",
        kin_err <= tol,
        value=kin_err,
        threshold=f"<= {tol}",
        unit="m",
        blocking=True,
    )
    ctx.gate("mjcf_replay", "MuJoCo position-control replay against the fitted foot paths", ctl_err <= tol, value=ctl_err, threshold=f"<= {tol}", unit="m",
             blocking=True, detail=f"at target scale x{target:.3f}, played {rep['slow_factor']:.0f}x slower than the gait")  # fmt: skip
    ctx.gate("urdf_pinocchio", "URDF loads in Pinocchio and reproduces the fitted model", pin_err is not None and pin_err <= tol, value=pin_err,
             threshold=f"<= {tol}", unit="m", blocking=True, detail=pin_note)  # fmt: skip
    complete = all(
        j.type
        and j.confidence is not None
        and j.provenance
        and len(j.coordinates) == joints.DOF[j.type]
        for j in g_joints
    )
    ctx.gate(
        "joints_complete",
        "Every joint has a type, axes, a confidence and a provenance",
        complete,
        blocking=True,
        value=len(g_joints),
    )
    ctx.gate("signatures", "Signatures accepted by the library format", not sig_problems, blocking=True, value=len(paths) + len(profiles),
             detail="; ".join(sig_problems) or None)  # fmt: skip
    listed = {(a.joint, a.parameter) for a in ambiguities if a.reason == "small_range"}
    expected_small = {
        (j.id, f"axis {i}")
        for j in g_joints
        for i, c in enumerate(j.coordinates)
        if c.observed_range_deg[1] - c.observed_range_deg[0] < small
    }
    ctx.gate(
        "ambiguity_report",
        "Low-observability joints listed with reasons",
        expected_small <= listed,
        blocking=True,
        value=len(ambiguities),
    )
    replaced = {l: d for l, d in decisions.items() if d["replaced"]}
    ctx.gate("type_stability", "Joint types unchanged under input noise", not changed, value=len(changed), threshold="0 joints", blocking=True,
             detail=(f"{n_stab} perturbed runs; the rule gives another type for: {changed}" if changed
                     else f"{n_stab} runs with inputs perturbed by the noise of the fused points; the rule gives the same type for every joint"
                     if types_from_data else "joint types are the anatomical priors (too few pooled cycles for the data to replace one), so noise cannot change them"))  # fmt: skip
    worst_ratio = max([dev / max(sp, 1.0) for l in fits for dev, sp in zip(axis_dev[l], spread[l] or [0.0] * len(axis_dev[l]), strict=False)] or [0.0])  # fmt: skip
    ctx.gate("axis_stability", "Axes under input noise stay within their reported spread", worst_ratio <= 3.0, value=round(worst_ratio, 2), threshold="<= 3 x spread",
             detail="worst ratio of the axis movement over the perturbed runs to the bootstrap spread (floor 1 deg)")  # fmt: skip
    ctx.numbers.update({"type_decisions": {subject.link(l).joint: {k: v for k, v in d.items()} for l, d in decisions.items()},
                        "types_replacing_the_prior": sorted(subject.link(l).joint for l in replaced),
                        "best_model_in_perturbed_runs": favour,
                        "axis_movement_under_noise_deg": {subject.link(l).joint: [round(x, 2) for x in v] for l, v in axis_dev.items() if v},
                        "dof": model.ndof, "joint_types": {j.id: j.type for j in g_joints}, "ik_rms_m": round(validation["ik_residual_m"]["overall_rms"], 5),
                        "ambiguities": len(ambiguities)})  # fmt: skip
