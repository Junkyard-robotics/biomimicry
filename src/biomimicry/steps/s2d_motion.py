"""Step 2d: motion on the skeleton, and the gait."""

from __future__ import annotations

import numpy as np

from biomimicry.capture import fusion
from biomimicry.contracts import PROVENANCE_CODES, Provenance, derived, q
from biomimicry.contracts.models import FootGait, Gait, MotionMeta, ViewTiming
from biomimicry.fit import frames
from biomimicry.fit import gait as gaitfit
from biomimicry.fit import rotations as rot
from biomimicry.project import Ctx
from biomimicry.steps.common import skeleton_subject


def fit_centre(positions: np.ndarray, subject, names: list[str]) -> np.ndarray:
    return positions[:, [names.index(k) for k in subject.root.points if k in names]].mean(1)


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["motion"]
    capture = project.load("capture")
    cameras = project.load("cameras")
    sk = project.load("skeleton")
    fused = project.load_arrays("fused.npz")
    subject, rest, names = skeleton_subject(sk)
    all_names = [str(n) for n in fused["names"]]
    sel = [all_names.index(n) for n in names]
    scale = float(sk.scale.value)
    X = fused["positions"][:, sel] * scale
    sigma = fused["sigma"][:, sel] * scale
    conf = fused["confidence"][:, sel]
    K = len(X)
    L_ref = float(sk.reference_length_m.value)
    mode = capture.mode
    data_prov = Provenance(capture.provenance)
    views = [v.view for v in capture.views]

    # -- period: the view that anchors timing ------------------------------------------------
    timing = []
    pass_display = {}
    cam_by_view = {c.view: c for c in cameras.cameras}
    for cv in capture.views:
        c = project.load_arrays(f"cycles/{cv.view}.npz")
        timing.append((cv, float(c["period_s"]), c["phase"], float(c["fps"])))
        if cv.passes:
            pass_display[cv.view] = str(c["file"]), float(c["clip_period_s"]), len(c["stack"])

    anchor = max(timing, key=lambda t: (t[0].factor, cam_by_view[t[0].view].confidence))
    period = float(fused["period_s"]) if "period_s" in fused else anchor[1]
    periods = np.array([t[1] for t in timing])

    # -- gait ------------------------------------------------------------------------------
    effectors = list(subject.end_effectors)
    feet = X[:, [names.index(e) for e in effectors]]
    g = gaitfit.analyse(
        feet,
        float(ctx.params["cycle"]["stance_height_fraction"]),
        float(p["stance_speed_fraction"]),
    )
    ground = float(
        np.mean(
            [
                np.mean((g.root[:, 2] + feet[:, e, 2])[g.stance[:, e]])
                for e in range(len(effectors))
                if g.stance[:, e].any()
            ]
        )
    )
    root_pos = g.root.copy()
    root_pos[:, 2] -= ground  # the planted feet sit at height zero
    stride = np.array([float(np.linalg.norm(g.stride)), 0.0, 0.0])
    positions = X + root_pos[:, None]

    # -- link rotations on the rigid skeleton ---------------------------------------------------
    # Direction and roll uncertainties come from the data in both cases; the rotations come from
    # the solver: mink on the fixed skeleton (default), or the geometric rule of the first release.
    R, s_dir, s_roll, centre = frames.link_frames(X, subject, names, rest, sigma)
    solver = str(p["solver"])
    observed = positions
    # -- what is not observed is not fitted: those links stay in the standing pose ---------------
    held: dict[str, str] = {}
    floor = float(p["observed_min_confidence"])
    for link in subject.links:
        if link.parent is None or not link.tip:
            continue
        sure = float(np.mean(conf[:, names.index(link.tip)]))
        if link.id in p["not_observed"]:
            held[link.id] = "listed as not observed for this capture"
        elif link.parent in held:
            held[link.id] = f"carried by {link.parent}, which is not observed"
        elif sure < floor:
            held[link.id] = f"mean keypoint confidence {sure:.2f} under {floor}"
    held_points = [names.index(subject.link(l).tip) for l in held]
    weights = np.clip(conf, 0.05, 1.0)
    weights[:, held_points] = 0.0
    if solver == "mink":
        from biomimicry.adapters import mink_ik

        e_idx = [names.index(e) for e in effectors]
        planted = mink_ik.planted_targets(positions[:, e_idx], g.stance, stride)
        # a foot is pinned only where the contact is sure; elsewhere it follows its keypoint
        pinned = g.stance & (g.confidence >= float(p["stance_min_confidence"]))
        fit = mink_ik.solve(subject, names, rest, positions, weights, planted, pinned,
                            stance_cost=float(p["stance_cost"]), posture_cost=float(p["posture_cost"]),
                            smooth_cost=float(p["smooth_cost"]), smooth_harmonics=int(p["smooth_harmonics"]))  # fmt: skip
        R, fk = fit.rotations, fit.positions
        root_pos = fit.centre
        positions = fk  # bone lengths are constant by construction from here on
        world = lambda i, run: fk[run % K, e_idx[i]] + run[:, None] / K * stride[None]  # noqa: E731
        for i in range(len(effectors)):
            on = g.stance[:, i]
            if not on.any() or on.all() or not np.isfinite(g.slip[i]):
                continue
            start = next(k for k in range(K) if on[k] and not on[k - 1])
            run = start + np.arange(next(n for n in range(K) if not on[(start + n) % K]))
            path = world(i, run)
            g.slip[i] = float(np.linalg.norm(path - path.mean(0), axis=1).max() * 2)
    elif solver == "geometric":
        fk = frames.forward_positions(R, centre, subject, names, rest) + root_pos[:, None]
    else:
        raise ValueError(f"unknown motion solver '{solver}': mink or geometric")
    ik_err = np.linalg.norm(fk - observed, axis=-1)
    ik_err[:, held_points] = np.nan  # held links are not fitted: their keypoints are not a residual
    ik_rms = float(np.sqrt(np.nanmean(ik_err**2)))
    per_joint = {n: round(float(np.sqrt(np.nanmean(ik_err[:, j] ** 2))), 4) for j, n in enumerate(names)
                 if j not in held_points}  # fmt: skip
    # residual in the image: the fitted skeleton against the 2D cycle of each view, in body lengths
    reprojection = {}
    for cv in capture.views:
        rec, c = cam_by_view[cv.view], project.load_arrays(f"cycles/{cv.view}.npz")
        if rec.model == "pinhole" or rec.scale is None:
            continue
        seen = fusion.ViewCycle(cv.view, c["mean"][:, sel], c["weight"][:, sel], np.eye(3), 1.0)
        obs, w = fusion.shifted(seen, float(rec.phase_shift_cycle or 0.0))
        rel = (fk - fit_centre(fk, subject, names)[:, None]) / scale
        proj = rel @ (np.array(rec.rotation)[:2].T * float(rec.scale)) + np.array(
            rec.offset or [0.0, 0.0]
        )
        gap = np.linalg.norm(proj - obs, axis=-1)
        ok = (w > 0) & np.isfinite(gap)
        ok[:, held_points] = False
        keep = [j for j in range(len(names)) if ok[:, j].any()]
        bias = np.array(
            [
                np.mean((proj - obs)[ok[:, j], j], axis=0) if ok[:, j].any() else [0, 0]
                for j in range(len(names))
            ]
        )
        moving = np.linalg.norm(proj - obs - bias[None], axis=-1)
        reprojection[cv.view] = {
            "rms_body_lengths": round(
                float(np.sqrt(np.mean(gap[ok] ** 2)) / float(rec.scale) / (L_ref / scale)), 4
            ),
            "rms_after_removing_each_keypoint_offset": round(
                float(np.sqrt(np.mean(moving[ok] ** 2)) / float(rec.scale) / (L_ref / scale)), 4
            ),
            "keypoints": len(keep),
        }
    links = [l.id for l in subject.links]
    velocity = rot.periodic_derivative(positions, period, 1, int(p["harmonics"])) + stride / period
    acceleration = rot.periodic_derivative(positions, period, 2, int(p["harmonics"]))

    # -- provenance per component --------------------------------------------------------------
    contribution = fused["contribution"][:, sel]
    code = np.zeros((len(names), 3), dtype=np.int8)
    components = {}
    one_view = mode == "A" or len(views) == 1
    cam_dir = np.array(cam_by_view[views[0]].rotation)[2] if one_view else None
    for j, name in enumerate(names):
        used = [views[i] for i in range(len(views)) if contribution[i, j] > 0.02]
        prov = [data_prov.value] * 3
        if one_view:  # what the single camera cannot see comes from the template (V2)
            prov = [
                Provenance.synthetic.value if abs(cam_dir[c]) > 0.5 else data_prov.value
                for c in range(3)
            ]
        code[j] = [PROVENANCE_CODES[x] for x in prov]
        components[name] = {
            "x": prov[0],
            "y": prov[1],
            "z": prov[2],
            "confidence": round(float(np.mean(conf[:, j])), 3),
            "views": used,
        }
    arrays = {
        "positions": positions, "root_position": root_pos, "root_rotation": rot.log(R[subject.root.id]),
        "link_rotation": np.stack([rot.log(R[l]) for l in links], 1), "fk_positions": fk,
        "velocity": velocity, "acceleration": acceleration, "confidence": conf, "spread": sigma,
        "provenance": np.broadcast_to(code, (K, *code.shape)).copy(),
        "sigma_direction": np.stack([s_dir[l] for l in links], 1), "sigma_roll": np.stack([s_roll[l] for l in links], 1),
        "stride": stride,
    }  # fmt: skip
    if solver == "mink":
        arrays["solver_q"] = fit.q
    has_series = "series_positions" in fused
    if has_series:
        arrays |= {"series_positions": fused["series_positions"][:, sel] * scale, "series_root": fused["series_root"] * scale,
                   "series_phase": fused["series_phase"], "series_time": fused["series_time"]}  # fmt: skip
    ctx.write_arrays("motion.npz", "motion", arrays)

    view_timing = []
    for cv, per, phase, fps in timing:
        shift = float(cam_by_view[cv.view].phase_shift_cycle or 0.0)
        if mode == "B":  # synchronised views share the phase of the 3D series
            ph, t = fused["series_phase"], fused["series_time"]
        else:
            ph, t = phase + shift, np.arange(len(phase)) / fps
        first = int(np.ceil(ph[0]))
        start = float(np.interp(first + (1 if ph[-1] - first > 2 else 0), ph, t))
        file, clip_period, cycles = pass_display.get(cv.view, (cv.file, per, float(ph[-1] - ph[0])))
        view_timing.append(ViewTiming(view=cv.view, file=file, fps=fps, cycle_start_s=start, period_s=clip_period,
                                      cycles=cycles, phase_shift_cycle=shift, provenance=cv.provenance))  # fmt: skip
    kin_prov = derived(data_prov)
    ctx.write_model("motion", MotionMeta(
        meta=project.meta("motion"), mode=mode, samples=K, joints=names, links=links,
        arrays={
            "positions": "(samples, joints, 3) m: joint positions over the cycle, walking in place, ground at z = 0",
            "root_position": "(samples, 3) m: periodic part of the trunk-centre path; add stride * phase to travel",
            "root_rotation": "(samples, 3) rotation vector of the root link",
            "link_rotation": "(samples, links, 3) rotation vector of every link, identity in the rest pose",
            "fk_positions": "(samples, joints, 3) m: positions of rigid links with those rotations",
            "velocity": "(samples, joints, 3) m/s, spectral derivative, includes the forward speed",
            "acceleration": "(samples, joints, 3) m/s^2, spectral derivative",
            "confidence": "(samples, joints) 0..1", "spread": "(samples, joints) m, 1-sigma",
            "provenance": "(samples, joints, 3) code per x, y, z (see provenance_codes)",
            "sigma_direction": "(samples, links) rad: uncertainty of the bone direction",
            "sigma_roll": "(samples, links) rad: uncertainty of the roll about the bone",
            "stride": "(3,) m: displacement per cycle",
            **({"solver_q": "(samples, nq) coordinates of the solver's skeleton model (free root, ball joints)"} if solver == "mink" else {}),
            **({"series_positions": "(frames, joints, 3) m: full time series relative to the trunk centre",
                "series_root": "(frames, 3) m: trunk-centre path", "series_phase": "(frames,) cycles",
                "series_time": "(frames,) s"} if has_series else {}),
        },
        provenance_codes=PROVENANCE_CODES, components=components, views=view_timing,
        ik_residual_m=q(ik_rms, "m", kin_prov, 1.0), has_time_series=has_series,
        not_observed=list(held), not_observed_reasons=held,
    ))  # fmt: skip

    leg_len = {}
    for e in effectors:
        leg_len[e] = sum(
            float(np.linalg.norm(rest[l.tip] - rest[l.origin])) for l in subject.chain(e)
        )
    feet_out, contact, contact_conf = {}, {}, {}
    ref = (
        subject.phase["zero"]["effector"]
        if subject.phase["zero"]["effector"] in effectors
        else effectors[0]
    )
    ref_td = float(g.touchdown[effectors.index(ref)])
    gait_conf = float(np.mean([np.mean(conf[:, names.index(e)]) for e in effectors]))
    for i, e in enumerate(effectors):
        ok = np.isfinite(g.touchdown[i])
        feet_out[e] = FootGait(
            duty_factor=q(g.duty[i] if ok else None, "ratio", kin_prov, gait_conf if ok else None),
            touchdown_cycle=q(g.touchdown[i] if ok else None, "cycle", kin_prov, gait_conf if ok else None),
            liftoff_cycle=q(g.liftoff[i] if ok else None, "cycle", kin_prov, gait_conf if ok else None),
            phase_offset_cycle=q((g.touchdown[i] - ref_td) % 1.0 if ok else None, "cycle", kin_prov, gait_conf if ok else None),
            slip_m=q(g.slip[i] if ok else None, "m", kin_prov, gait_conf if ok else None),
        )  # fmt: skip
        contact[e] = g.stance[:, i].astype(int).tolist()
        contact_conf[e] = np.round(g.confidence[:, i], 3).tolist()
    speed = stride[0] / period
    ctx.write_model("gait", Gait(
        meta=project.meta("gait"), period_s=q(period, "s", kin_prov, float(np.clip(1 - np.ptp(periods) / period, 0, 1)) if mode == "B" else 0.9),
        stride_length_m=q(stride[0], "m", kin_prov, gait_conf), speed_m_s=q(speed, "m/s", kin_prov, gait_conf),
        reference_foot=ref, feet=feet_out, samples=K, contact=contact, contact_confidence=contact_conf,
    ))  # fmt: skip

    # -- gates -----------------------------------------------------------------------------
    thr = float(p["ik_residual_fraction"])
    ctx.gate("ik_residual", "Rigid-skeleton residual (share of body length)", ik_rms / L_ref <= thr, value=ik_rms / L_ref,
             threshold=f"<= {thr}", blocking=True, detail=f"worst joint: {names[int(np.nanargmax(np.nan_to_num(np.sqrt(np.nanmean(ik_err**2, 0)))))]}")  # fmt: skip
    slip = {
        e: float(g.slip[i] / leg_len[e]) for i, e in enumerate(effectors) if np.isfinite(g.slip[i])
    }
    thr = float(p["slip_fraction"])
    ctx.gate("foot_slip", "Foot slip during stance (share of leg length)", bool(slip) and max(slip.values()) <= thr,
             value=max(slip.values()) if slip else None, threshold=f"<= {thr}", detail=f"per foot: { {k: round(v, 4) for k, v in slip.items()} }")  # fmt: skip
    heights = positions[:, [names.index(e) for e in effectors], 2]
    lift = np.array([np.ptp(heights[:, i]) for i in range(len(effectors))])
    low = np.mean(
        [
            np.mean(heights[g.stance[:, i], i] < 0.25 * lift[i])
            for i in range(len(effectors))
            if g.stance[:, i].any()
        ]
    )
    ctx.gate("contact_height", "Contacts consistent with foot height", low >= 0.9, value=float(low), threshold=">= 0.9",
             detail="share of stance samples with the foot in the lowest quarter of its lift")  # fmt: skip
    if held:
        ctx.notes.append(
            "not observed, held in the standing pose (not fitted, not animated): " + ", ".join(held)
        )
    ctx.numbers.update(
        {
            "residual_per_keypoint_m": per_joint,
            "reprojection": reprojection,
            "not_observed": held,
            "pinned_stance_share": round(float(pinned.sum() / max(g.stance.sum(), 1)), 3)
            if solver == "mink"
            else None,
        }
    )
    ctx.numbers.update({"period_s": round(period, 4), "stride_length_m": round(float(stride[0]), 4), "speed_m_s": round(speed, 4),
                        "anchor_view": anchor[0].view, "ik_residual_m": round(ik_rms, 5), "solver": solver})  # fmt: skip
