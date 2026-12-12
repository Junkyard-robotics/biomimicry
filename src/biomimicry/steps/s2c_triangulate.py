"""Step 2c: cameras and triangulation, then the canonical frame.

Output ``fused.npz``: the 3D cycle relative to the trunk centre in the canonical frame (x along
travel, y to the left, z up), phase zero at the touchdown of the reference end effector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.capture import cycle as cyc
from biomimicry.capture import fusion
from biomimicry.capture.cameras import Camera, look_rotation, triangulate, view_angles
from biomimicry.contracts import derived
from biomimicry.contracts.models import CameraRecord, Cameras
from biomimicry.fit import gait as gaitfit
from biomimicry.fit import rotations as rot
from biomimicry.project import Ctx, MissingData, Project, io
from biomimicry.subjects import load_subject


def reads(project: Project) -> list[Path]:
    cal = project.sources.calibration if project.path("sources.yaml").exists() else None
    return [project.media_dir / cal] if cal else []


def confidence_from(sigma: np.ndarray, weight: np.ndarray, L_ref: float) -> np.ndarray:
    return np.clip(weight, 0, 1) / (1.0 + (np.nan_to_num(sigma, nan=1e3) / (0.03 * L_ref)) ** 2)


def bone_ratio(
    cam: Camera, obs: np.ndarray, w: np.ndarray, X: np.ndarray, pairs: list[tuple[int, int]]
) -> float:
    """Mean relative disagreement between bone lengths seen in a view and those of the 3D cycle."""
    ratios = []
    proj = cam.project(np.nan_to_num(X))
    for a, b in pairs:
        po = np.linalg.norm(obs[:, a] - obs[:, b], axis=-1)
        pp = np.linalg.norm(proj[:, a] - proj[:, b], axis=-1)
        good = (pp > 0.5 * np.nanmax(pp)) & (w[:, a] > 0) & (w[:, b] > 0) & np.isfinite(po)
        if good.sum() >= max(4, len(X) // 8):
            ratios.append(np.median(po[good] / pp[good]))
    return float(np.mean(np.abs(np.array(ratios) - 1.0))) if ratios else float("nan")


def _mode_b(ctx: Ctx, capture, subject, names, K):
    project = ctx.project
    cal_path = project.media_dir / capture.calibration
    if not cal_path.exists():
        raise MissingData(f"calibration file {capture.calibration} is missing")
    cal = io.read_json(cal_path)
    cams, tracks, confs, fps_all, t0 = [], [], [], [], []
    for cv in capture.views:
        c = cal["views"].get(cv.view)
        if c is None:
            raise MissingData(f"no calibration for view {cv.view}")
        cams.append(Camera(cv.view, "pinhole", np.array(c["rotation"]), t=np.array(c["translation_m"]),
                           focal=float(c["focal_px"]), principal=np.array(c["principal_px"])))  # fmt: skip
        kp = project.load_arrays(f"keypoints/{cv.view}.npz")
        ok = kp["raw_confidence"] >= float(ctx.params["keypoints"]["min_confidence"])
        tracks.append(np.where(ok[..., None], kp["raw_xy"], np.nan))
        confs.append(np.where(ok, kp["raw_confidence"], 0.0))
        fps_all.append(float(kp["fps"]))
        t0.append(float(cv.t0_s or 0.0))
    # shared timeline: every view resampled at the rate of the first one
    fps = fps_all[0]
    start = max(t0)
    end = min(t + (len(x) - 1) / f for t, x, f in zip(t0, tracks, fps_all, strict=True))
    times = np.arange(start, end + 1e-9, 1.0 / fps)
    pts, w = [], []
    for t, x, c, f in zip(t0, tracks, confs, fps_all, strict=True):
        at = (times - t) * f
        i0 = np.clip(np.floor(at).astype(int), 0, len(x) - 2)
        fr = (at - i0)[:, None, None]
        exact = (
            np.abs(at - np.round(at)) < 1e-6
        )  # same frame grid: no interpolation, no lost points
        i1 = np.where(exact, i0, i0 + 1)
        pts.append(
            np.where(
                exact[:, None, None],
                x[np.clip(np.round(at).astype(int), 0, len(x) - 1)],
                x[i0] * (1 - fr) + x[i1] * fr,
            )
        )
        w.append(
            np.where(
                exact[:, None],
                c[np.clip(np.round(at).astype(int), 0, len(x) - 1)],
                np.minimum(c[i0], c[i1]),
            )
        )
    pts, w = np.stack(pts), np.stack(w)
    factors = np.array([cv.factor for cv in capture.views])
    X, _ = triangulate(cams, pts, np.sqrt(w * factors[:, None, None]))
    seen = (w > 0).sum(0)
    X[seen < 2] = np.nan
    conf3 = np.where(seen >= 2, np.sort(w, axis=0)[-2], 0.0)  # second-best view limits the point
    root_idx = [
        names.index(k)
        for k in subject.root.points
        if np.isfinite(X[:, names.index(k)]).mean() > 0.2
    ]
    signal_idx = [
        names.index(k)
        for k in subject.phase["signals"]
        if np.isfinite(X[:, names.index(k)]).mean() > 0.2
    ]
    first, _, _ = cyc.normalise(X, conf3, root_idx, rescale=False)
    period, _ = cyc.estimate_period(first[:, signal_idx].reshape(len(X), -1), min_frames=0.2 * fps)
    rel, centre, _ = cyc.normalise(X, conf3, root_idx, period, rescale=False)
    c = cyc.extract_cycle(
        rel,
        conf3,
        signal_idx,
        signal_idx[0],
        K,
        None,
        None,
        int(ctx.params["keypoints"]["max_gap_frames"]),
    )
    residual = np.zeros((len(cams), len(names)))
    for v, cam in enumerate(cams):
        err = (
            np.linalg.norm(cam.project(np.nan_to_num(X)) - pts[v], axis=-1)
            * np.abs(cam.depth(np.nan_to_num(X)))
            / cam.focal
        )
        ok = (w[v] > 0) & np.isfinite(X).all(-1)
        residual[v] = np.sqrt(np.sum(np.where(ok, err**2, 0), 0) / np.maximum(ok.sum(0), 1))
    contribution = (w * factors[:, None, None]).sum(1)
    contribution = contribution / np.maximum(contribution.sum(0, keepdims=True), 1e-12)
    pairs = [(names.index(a), names.index(b)) for _, a, b in subject.bones()]
    disagreement = np.array([bone_ratio(cam, pts[v], w[v], X, pairs) for v, cam in enumerate(cams)])
    fused = fusion.Fused(X=c.mean, sigma=np.nan_to_num(c.spread) / np.sqrt(max(len(c.stack), 1)), cameras=cams,
                         shifts=np.zeros(len(cams)), view_weight=np.ones(len(cams)), contribution=contribution,
                         residual=residual, bone_disagreement=disagreement, info={"reference_view": capture.views[0].view})  # fmt: skip
    extra = {"stack3d": c.stack, "stack3d_weight": c.stack_weight, "weight": c.weight,
             "series_positions": rel, "series_root": centre, "series_phase": c.phase, "series_time": times,
             "period_s": c.period_frames / fps, "how": cal.get("how", "given")}  # fmt: skip
    return fused, extra


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["fusion"]
    capture = project.load("capture")
    subject = load_subject(project.file.subject_class)
    names = subject.keypoints
    K = int(ctx.params["cycle"]["samples"])
    mode = capture.mode
    cycles = {cv.view: project.load_arrays(f"cycles/{cv.view}.npz") for cv in capture.views}
    views = [
        fusion.ViewCycle(
            cv.view,
            cycles[cv.view]["mean"],
            cycles[cv.view]["weight"],
            look_rotation(cv.azimuth_deg, cv.elevation_deg)
            if cv.azimuth_deg is not None
            else np.eye(3),
            cv.factor,
            cycles[cv.view]["spread"],
        )  # fmt: skip
        for cv in capture.views
    ]
    extra: dict = {}
    flags: dict[str, list[str]] = {cv.view: [] for cv in capture.views}
    pairs = [(names.index(a), names.index(b)) for _, a, b in subject.bones()]
    # One view, whatever the mode it was pooled under, cannot say anything about depth: the lift
    # keeps the template there. The multi-view refinement would be free to turn the trunk.
    single = mode == "A" or (mode == "C" and len(views) == 1)
    if single:
        fused = fusion.lift_single(views[0], subject, names)
        # uncertainty of the mean cycle, not the spread of single cycles
        fused.sigma = fused.sigma / np.sqrt(max(len(cycles[capture.views[0].view]["stack"]), 1))
        unit = "template"
    elif mode == "C":
        fused = fusion.fuse(views, subject, names, p, progress=ctx.progress)
        bad = [
            i
            for i, d in enumerate(fused.bone_disagreement)
            if np.isfinite(d) and d > float(p["bone_disagreement"])
        ]
        if bad:
            weights = np.ones(len(views))
            weights[bad] = float(p["downweight"])
            for i in bad:
                flags[views[i].view].append(
                    f"bone lengths disagree by {fused.bone_disagreement[i]:.0%}: down-weighted"
                )
            first = fused.bone_disagreement.copy()
            fused = fusion.fuse(views, subject, names, p, weights=weights, progress=ctx.progress)
            fused.bone_disagreement = first
        unit = "template"
    else:
        fused, extra = _mode_b(ctx, capture, subject, names, K)
        unit = "m"

    backbone_info = None
    if str(p.get("backbone", "none")) != "none":
        if mode == "B" or str(p["backbone"]) != "mocapanything":
            raise ValueError(
                "fusion.backbone: 'mocapanything' on uncalibrated side views, or 'none'"
            )
        from biomimicry.capture import backbone_cycle

        XB, _, backbone_info = backbone_cycle.cycle(
            project, capture, cycles, fused.shifts, subject, names, K, p,
            float(ctx.params["keypoints"]["min_confidence"]), ctx.progress,
        )  # fmt: skip
        have = np.isfinite(XB).all((0, 2)) & np.isfinite(fused.X).all((0, 2))
        fused.X[:, have] = XB[:, have]
        ctx.research_only.append("mocapanything")
        ctx.notes.append(
            "the 3D cycle is the motion backbone's (MoCapAnything, non-commercial; its dog reference skeleton "
            "cannot be redistributed), pulled towards the 2D keypoints; keypoints it has no stand-in for keep "
            "the single-view lift: "
            + (
                ", ".join(
                    n
                    for n, h in zip(names, have, strict=True)
                    if not h and np.isfinite(fused.X[:, names.index(n)]).all()
                )
                or "none"
            )
        )

    # -- phase zero and canonical frame from the gait itself ------------------------------
    present = np.isfinite(fused.X).all((0, 2))
    if (
        mode != "C" or single
    ):  # the same low-pass the multi-view refinement applies inside its solve
        fused.X[:, present] = rot.periodic_smooth(
            fused.X[:, present], float(p["smooth_cutoff_harmonic"])
        )
    effectors = [e for e in subject.end_effectors if present[names.index(e)]]
    if len(effectors) < 2:
        raise ValueError("fewer than two end effectors were reconstructed: no gait to analyse")
    feet = fused.X[:, [names.index(e) for e in effectors]]
    g = gaitfit.analyse(
        feet,
        float(ctx.params["cycle"]["stance_height_fraction"]),
        float(ctx.params["motion"]["stance_speed_fraction"]),
    )
    zero = subject.phase["zero"]["effector"]
    td = (
        float(g.touchdown[effectors.index(zero)])
        if zero in effectors and np.isfinite(g.touchdown[effectors.index(zero)])
        else 0.0
    )
    sym = [
        (names.index(a), names.index(b))
        for a, b in subject.symmetry
        if present[names.index(a)] and present[names.index(b)]
    ]
    C = gaitfit.canonical_rotation(g, gaitfit.lateral_axis(fused.X, sym))
    if single:  # one camera cannot refine the heading: keep the lateral axis of the view label
        heading = np.array([1.0, 0.0, 0.0]) - (np.array([1.0, 0.0, 0.0]) @ g.up) * g.up
        C = np.stack([rot.unit(heading), rot.unit(np.cross(g.up, heading)), g.up])
    phase = np.arange(K) / K + td
    X = rot.periodic_interp(np.nan_to_num(fused.X), phase) @ C.T
    X[:, ~present] = np.nan
    sigma = rot.periodic_interp(np.nan_to_num(fused.sigma, nan=0.0), phase)
    L_ref = float(np.nanmean(fusion.reference_length(X, subject, names)))

    arrays: dict[str, np.ndarray] = {}
    records, residual_share = [], {}
    weight_all = np.zeros((K, len(names)))
    for i, (cv, view) in enumerate(zip(capture.views, views, strict=True)):
        cam = fused.cameras[i]
        cam.R = cam.R @ C.T
        shift = float(fused.shifts[i] - td) if mode != "B" else float(-td)
        if mode != "B":
            stack, sw = (
                cycles[cv.view]["stack"].astype(float),
                cycles[cv.view]["stack_weight"].astype(float),
            )
            at = np.arange(K) / K - shift
            arrays[f"boot__{cv.view}"] = np.stack(
                [rot.periodic_interp(np.nan_to_num(s), at) for s in stack]
            ).astype(np.float32)
            arrays[f"bootw__{cv.view}"] = np.stack(
                [
                    rot.periodic_interp(np.where(np.isfinite(s).all(-1), w, 0.0), at)
                    for s, w in zip(stack, sw, strict=True)
                ]
            ).astype(np.float32)
            obs, w = fusion.shifted(view, shift)
            weight_all += w * cv.factor * fused.view_weight[i]
            if single:
                fused.bone_disagreement[i] = bone_ratio(cam, obs, w, X, pairs)
        share = float(np.sqrt(np.nanmean(fused.residual[i][present] ** 2)) / L_ref)
        residual_share[cv.view] = round(share, 4)
        az, el = view_angles(cam.R)
        how = "nominal" if single else {"C": "refined", "B": extra.get("how", "given")}[mode]
        records.append(CameraRecord(
            view=cv.view, model=cam.model, how=how, rotation=cam.R.tolist(),
            translation_m=cam.t.tolist() if cam.model == "pinhole" else None,
            focal_px=cam.focal if cam.model == "pinhole" else None,
            principal_px=cam.principal.tolist() if cam.model == "pinhole" else None,
            scale=cam.scale if cam.model != "pinhole" else None, offset=cam.offset.tolist() if cam.model != "pinhole" else None,
            azimuth_deg=az, elevation_deg=el, phase_shift_cycle=shift, weight=float(fused.view_weight[i] * cv.factor),
            provenance=cv.provenance if mode == "B" else derived(cv.provenance),
            confidence=float(1.0 / (1.0 + (share / 0.03) ** 2)), reprojection_rms=share, flags=flags[cv.view],
        ))  # fmt: skip
        if cam.model != "pinhole":
            arrays[f"kappa__{cv.view}"] = np.array(cam.kappa)
    if mode == "B":
        weight_all = rot.periodic_interp(extra["weight"], phase)
        arrays["boot3d"] = np.stack(
            [rot.periodic_interp(np.nan_to_num(s), phase) @ C.T for s in extra["stack3d"]]
        ).astype(np.float32)
        arrays["boot3d_weight"] = np.stack(
            [rot.periodic_interp(w, phase) for w in extra["stack3d_weight"]]
        ).astype(np.float32)
        arrays["series_positions"] = extra["series_positions"] @ C.T
        arrays["series_root"] = (extra["series_root"] - extra["series_root"][0]) @ C.T
        arrays["series_root_world"] = extra["series_root"]  # in the frame of the calibration
        arrays["canonical_rotation"] = C  # calibration frame -> canonical frame
        arrays["series_phase"] = extra["series_phase"] - td
        arrays["series_time"] = extra["series_time"]
        arrays["period_s"] = np.array(extra["period_s"])
    elif mode == "A":
        kp = project.load_arrays(f"keypoints/{capture.views[0].view}.npz")
        cyc_a = cycles[capture.views[0].view]
        tracks = (kp["xy"] - cyc_a["centre"][:, None]) / cyc_a["size"][:, None, None]
        cam = fused.cameras[0]
        prior = fusion.template_cycle(subject, names, len(tracks)) @ np.eye(3)
        series, _ = triangulate(
            [cam],
            tracks[None],
            np.sqrt(np.nan_to_num(kp["confidence"]))[None],
            prior=prior,
            prior_weight=1e-4,
        )
        series[:, ~present] = np.nan
        centre = (cyc_a["centre"] - cyc_a["centre"][0]) / (cyc_a["size"][:, None] * cam.scale)
        arrays["series_positions"] = series
        arrays["series_root"] = centre @ cam.R[:2]
        arrays["series_phase"] = cyc_a["phase"] + (fused.shifts[0] - td)
        arrays["series_time"] = np.arange(len(tracks)) / float(kp["fps"])
    weight_all = np.where(present[None], weight_all / max(np.nanmax(weight_all), 1e-12), 0.0)
    arrays |= {
        "positions": X, "sigma": sigma, "confidence": confidence_from(sigma, weight_all, L_ref),
        "contribution": fused.contribution, "residual": fused.residual, "names": np.array(names),
        "views": np.array([cv.view for cv in capture.views]), "unit": np.array(unit),
    }  # fmt: skip
    ctx.write_arrays("fused.npz", "fused", arrays)
    ctx.write_model(
        "cameras", Cameras(meta=project.meta("cameras"), mode=mode, unit=unit, cameras=records)
    )

    # -- gates ---------------------------------------------------------------------------
    worst = max(residual_share, key=residual_share.get)
    ctx.gate("reprojection", "Reprojection residual per view (share of body length)", True, value=residual_share[worst],
             unit="of body length", detail=f"per view: {residual_share}")  # fmt: skip
    dis = {
        cv.view: round(float(d), 4)
        for cv, d in zip(capture.views, fused.bone_disagreement, strict=True)
        if np.isfinite(d)
    }
    limit = float(p["bone_disagreement"])
    over = [v for v, d in dis.items() if d > limit]
    ctx.gate("bone_agreement", "Cross-view bone-length disagreement", not over, value=max(dis.values()) if dis else None,
             threshold=f"<= {limit}", detail=(f"down-weighted: {over}; " if over else "") + f"per view: {dis}")  # fmt: skip
    orphans = [
        names[j]
        for j in range(len(names))
        if present[j] and not (fused.contribution[:, j] > 0).any()
    ]
    ctx.gate("views_per_joint", "Every reconstructed joint states which views contributed", not orphans, blocking=True,
             detail=("no contributing view for " + ", ".join(orphans)) if orphans else None)  # fmt: skip
    if mode == "C":
        ctx.numbers["phase_shift_cycle"] = {r.view: round(r.phase_shift_cycle, 4) for r in records}
        ctx.numbers["reference_view"] = fused.info.get("reference_view")
        # stride seen by each view against the fused stride (period normalised by speed)
        ratios = {}
        for i, (cv, view) in enumerate(zip(capture.views, views, strict=True)):
            obs, w = fusion.shifted(view, float(fused.shifts[i] - td))
            proj = fused.cameras[i].project(np.nan_to_num(X))
            r = []
            for e, name in enumerate(effectors):
                j = names.index(name)
                if not (np.isfinite(g.touchdown[e]) and np.isfinite(g.liftoff[e])):
                    continue
                a, b = (
                    int(round(((t - td) % 1.0) * K)) % K for t in (g.touchdown[e], g.liftoff[e])
                )
                seen_sweep = np.linalg.norm(obs[b, j] - obs[a, j])
                model_sweep = np.linalg.norm(proj[b, j] - proj[a, j])
                if model_sweep > 0.3 * fused.cameras[i].scale * np.linalg.norm(
                    g.stride
                ) * np.nanmean(g.duty):
                    r.append(seen_sweep / model_sweep)
            if r:
                ratios[cv.view] = round(float(np.median(r)), 4)
        tol = float(ctx.params["cycle"]["period_tolerance"])
        off = [v for v, r in ratios.items() if abs(r - 1) > tol]
        blind = [cv.view for cv in capture.views if cv.view not in ratios]
        for v in off:
            flags[v].append("stride differs from the fused stride: flagged")
        ctx.gate("period_agreement", "Period agreement between views after normalising by speed (stride ratio)", not off,
                 value=max((abs(r - 1) for r in ratios.values()), default=None), threshold=f"<= {tol}",
                 detail=f"stride ratio per view: {ratios}" + (f"; cannot be judged from {blind}" if blind else ""))  # fmt: skip
    if backbone_info:
        ctx.numbers["backbone"] = backbone_info
    ctx.numbers.update({"unit": unit, "reference_length": round(L_ref, 5), "touchdown_shift_cycle": round(td, 4),
                        "contributing_views": {names[j]: [capture.views[i].view for i in range(len(views)) if fused.contribution[i, j] > 0.02]
                                               for j in range(len(names)) if present[j]}})  # fmt: skip
