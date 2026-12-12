# ruff: noqa
#!/usr/bin/env python3
"""Run MoCapAnything V2 (video -> joint positions -> joint rotations -> BVH) on one video.

Our own thin runner around the public functions of the MoCapAnything clone. It is meant
to be called by subprocess from another project:

    venv/bin/python run_clip.py --video clip.mp4 --species Dog --out out_dir --device mps

Outputs in --out (F frames, J joints of the reference skeleton):
    pose.npy     float32 [F, J, 3]  root-relative joint positions in the network's normalised
                                    units (BVH units = pose * global_scale / mesh_scale, see meta)
    rot6d.npy    float32 [F, J, 6]  local (parent-relative) joint rotations, first two
                                    rows of the rotation matrix
    motion.bvh                      reference rig hierarchy + ZYX Euler channels, root fixed
    meta.json                       joint names, parents, offsets, scale, fps, timings
    frames_used.json                index of the source frame behind each output frame

The network sees one frame per output frame. Training frames were rendered at 30 fps, so
by default the video is resampled to 30 fps (--fps 0 keeps every source frame).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_WINDOW = 301  # the clone truncates any longer sequence; we split instead


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--video", required=True, help="input video (mp4/mov/...)")
    p.add_argument(
        "--species", default="Dog", help="reference skeleton name in the zoo data (e.g. Dog)"
    )
    p.add_argument("--out", required=True, help="output directory (created)")
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="resample the video to this rate; 0 = keep all frames",
    )
    p.add_argument(
        "--max-frames", type=int, default=0, help="stop after this many output frames; 0 = all"
    )
    p.add_argument(
        "--window", type=int, default=MAX_WINDOW, help="frames per forward pass (<= 301)"
    )
    p.add_argument(
        "--boxes",
        default=None,
        help="JSON with one [x0,y0,x1,y1] box per source frame (a list, "
        "or an object holding it under --boxes-key); each frame is cropped to its box before matting",
    )
    p.add_argument("--boxes-key", default="dog_boxes")
    p.add_argument(
        "--box-margin",
        type=float,
        default=0.10,
        help="box enlargement on each side, fraction of box size",
    )
    p.add_argument("--repo", default=str(HERE / "repo"), help="path of the MoCapAnything clone")
    p.add_argument(
        "--zoo", default=None, help="reference data root (default <repo>/demo/data/zoo1030)"
    )
    p.add_argument(
        "--ckpt",
        default=None,
        help="checkpoint (default <repo>/checkpoints/video2pos2rot_epoch60.pt)",
    )
    p.add_argument(
        "--keep-frames", action="store_true", help="keep the extracted PNG frames in <out>/frames"
    )
    p.add_argument(
        "--offline", action="store_true", help="never contact Hugging Face (models must be cached)"
    )
    return p.parse_args()


def extract_frames(
    video: Path, frames_dir: Path, target_fps: float, max_frames: int, boxes=None, margin=0.1
):
    """Decode the video and write PNG frames, optionally resampled in time.

    Returns (source_indices, source_fps, output_fps).
    """
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 0:
        src_fps = 30.0
    out_fps = src_fps if target_fps <= 0 else float(target_fps)
    used = []
    src_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if boxes is not None:
            if src_idx >= len(boxes):
                break
            x0, y0, x1, y1 = boxes[src_idx]
            mx, my = margin * (x1 - x0), margin * (y1 - y0)
            h, w = frame.shape[:2]
            xa, xb = max(0, int(x0 - mx)), min(w, int(round(x1 + mx)))
            ya, yb = max(0, int(y0 - my)), min(h, int(round(y1 + my)))
            frame = frame[ya:yb, xa:xb]
        # output frame k sits at time k / out_fps; it takes the source frame shown then
        while len(used) / out_fps < (src_idx + 1) / src_fps - 1e-9:
            cv2.imwrite(str(frames_dir / f"{len(used):05d}.png"), frame)
            used.append(src_idx)
            if max_frames and len(used) >= max_frames:
                break
        if max_frames and len(used) >= max_frames:
            break
        src_idx += 1
    cap.release()
    if not used:
        raise SystemExit(f"no frames decoded from {video}")
    return used, src_fps, out_fps


def main() -> int:
    args = parse_args()
    t_start = time.time()

    repo = Path(args.repo).resolve()
    zoo = Path(args.zoo).resolve() if args.zoo else repo / "demo" / "data" / "zoo1030"
    ckpt = (
        Path(args.ckpt).resolve()
        if args.ckpt
        else repo / "checkpoints" / "video2pos2rot_epoch60.pt"
    )
    video = Path(args.video).resolve()
    out = Path(args.out).resolve()
    for path, what in [(repo, "repo"), (zoo, "zoo data"), (ckpt, "checkpoint"), (video, "video")]:
        if not path.exists():
            raise SystemExit(f"{what} not found: {path}")
    out.mkdir(parents=True, exist_ok=True)

    # Anonymous Hugging Face access only; no telemetry.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # The clone uses paths relative to its root and absolute-style imports.
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    import numpy as np
    import torch

    import inference.video2pose2rot as v2p2r  # the clone's entry-point module
    from preprocess.briarmbg import BriaRMBG
    from utils import bvh as BVH
    from utils.common import extract_and_compare_image_features_with_rmbg, set_seed
    from utils.config_utils import instantiate_from_config, load_yaml_config
    from utils.npy2bvh import convert_npy_to_bvh

    cfg = load_yaml_config(str(repo / "demo" / "configs" / "demo_wild.yaml"))
    cfg["runtime"]["device"] = args.device
    cfg["runtime"]["dtype"] = "float16" if args.device == "cuda" else "float32"
    cfg["data"]["base_dir"] = str(zoo)
    cfg["data"]["character_dir"] = str(zoo / "characters_fix_facezplus")
    cfg["data"]["bvh_roots"] = [str(zoo / "bvh")]
    cfg["data"]["wild_flag"] = True
    cfg["data"]["wild_mode"] = True
    cfg["output"]["blender_path"] = None

    ref_seq = v2p2r.derive_wild_ref(f"{args.species}#clip", str(zoo))
    if ref_seq is None:
        have = sorted({d.split("#")[0] for d in os.listdir(zoo / "bvh_pose")})
        raise SystemExit(f"no reference for species '{args.species}'. Available: {', '.join(have)}")
    cfg["data"]["retarget"]["ref_seq"] = ref_seq
    cfg["data"]["retarget"]["ref_idx"] = 0

    set_seed(cfg["runtime"]["seed"])
    device = v2p2r.resolve_device(cfg)
    if device.type != args.device:
        print(f"[run_clip] requested {args.device}, using {device.type}", file=sys.stderr)
    dtype_name = v2p2r.resolve_dtype_name(cfg, device)

    # ---- frames -------------------------------------------------------------------
    t0 = time.time()
    tmp_root = Path(tempfile.mkdtemp(prefix="run_clip_"))
    frames_dir = (out / "frames") if args.keep_frames else (tmp_root / "frames")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    boxes = None
    if args.boxes:
        boxes = json.loads(Path(args.boxes).read_text())
        if isinstance(boxes, dict):
            boxes = boxes[args.boxes_key]
    used, src_fps, out_fps = extract_frames(
        video, frames_dir, args.fps, args.max_frames, boxes, args.box_margin
    )
    n_frames = len(used)
    t_frames = time.time() - t0

    try:
        # ---- models -----------------------------------------------------------------
        t0 = time.time()
        rmbg = BriaRMBG.from_pretrained(cfg["weights"]["rmbg_weights_dir"]).to(device).eval()
        dino = v2p2r.DinoPipe(device, dtype=getattr(torch, dtype_name))
        model = instantiate_from_config(cfg["model"]).float().to(device).eval()
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        for key in ("model_state", "model", "model_state_dict", "state_dict"):
            if isinstance(state, dict) and key in state:
                state = state[key]
                break
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model.load_state_dict(state)
        t_load = time.time() - t0

        # ---- matting + crop + DINOv2 features ---------------------------------------
        t0 = time.time()
        feats = extract_and_compare_image_features_with_rmbg(
            image_folder=str(frames_dir), pipe=dino, rmbg_net=rmbg, device=device, dtype=dtype_name
        )
        if feats.shape[0] != n_frames:
            raise SystemExit(
                f"only {feats.shape[0]} of {n_frames} frames survived preprocessing "
                "(matting found no subject in the others); output would be misaligned"
            )
        t_feat = time.time() - t0

        # ---- video -> pose -> rotation, window by window ----------------------------
        t0 = time.time()
        window = max(1, min(args.window, MAX_WINDOW))
        pose_parts, rot_parts = [], []
        n_joints = None
        gscale = None
        with torch.no_grad():
            for start in range(0, n_frames, window):
                batch = v2p2r.build_inference_batch(
                    cfg=cfg, image_embed_np=feats[start : start + window]
                )
                res = model(batch, attention_kwargs=cfg["model"]["attention_kwargs"])
                n_joints = int(batch["J_valid"][0])
                gscale = float(batch["global_scale"][0])
                pose_parts.append(res["pred_position"][0, :, :n_joints].float().cpu().numpy())
                rot_parts.append(res["pred_rot6d"][0, :, :n_joints].float().cpu().numpy())
        if device.type == "mps":
            torch.mps.synchronize()
        pose = np.concatenate(pose_parts, 0).astype(np.float32)
        rot6d = np.concatenate(rot_parts, 0).astype(np.float32)
        t_model = time.time() - t0
        mps_peak = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0
    finally:
        if not args.keep_frames:
            shutil.rmtree(tmp_root, ignore_errors=True)

    # ---- write ----------------------------------------------------------------------
    np.save(out / "pose.npy", pose)
    np.save(out / "rot6d.npy", rot6d)

    species = ref_seq.split("/")[0].split("#")[0]
    bvh_path = Path(
        convert_npy_to_bvh(str(out / "rot6d.npy"), cfg["data"]["character_dir"], species)
    )
    final_bvh = out / "motion.bvh"
    text = bvh_path.read_text()
    # the clone always writes 30 fps; put the real frame time of our frames
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("Frame Time:"):
            lines[i] = f"Frame Time: {1.0 / out_fps:.6f}"
            break
    final_bvh.write_text("\n".join(lines))
    if bvh_path != final_bvh:
        bvh_path.unlink()

    tpl = [
        f
        for f in os.listdir(Path(cfg["data"]["character_dir"]) / species)
        if f.endswith("_ffs.bvh")
    ][0]
    anim, names, _ = BVH.load(str(Path(cfg["data"]["character_dir"]) / species / tpl))
    with np.load(zoo / "bvh_pose" / f"{ref_seq}.npz") as ref_npz:
        mesh_scale = float(ref_npz["scale"])
    rusage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rusage if sys.platform == "darwin" else rusage * 1024
    meta = {
        "video": str(video),
        "boxes": str(Path(args.boxes).resolve()) if args.boxes else None,
        "species": species,
        "reference_sequence": ref_seq,
        "device": device.type,
        "dtype": dtype_name,
        "frames": n_frames,
        "joints": n_joints,
        "source_fps": src_fps,
        "output_fps": out_fps,
        "joint_names": list(names),
        "parents": [int(p) for p in anim.parents],
        "rest_offsets_rig_units": np.asarray(anim.offsets, dtype=float).round(6).tolist(),
        "global_scale": gscale,
        "mesh_scale": mesh_scale,
        "pose_units": "root-relative; rig (BVH) units = pose * global_scale / mesh_scale",
        "rot6d_convention": "local rotation, rows 0 and 1 of the 3x3 matrix; BVH channels ZYX",
        "axes": "camera-aligned: x = image right, y = up, z = towards the camera; heading is in the root rotation",
        "root_translation": "not predicted (root fixed at the rest offset)",
        "seconds": {
            "frames": round(t_frames, 3),
            "load_models": round(t_load, 3),
            "matting_and_features": round(t_feat, 3),
            "pose_and_rotation": round(t_model, 3),
            "total": round(time.time() - t_start, 3),
            "per_frame_excluding_load": round((t_feat + t_model) / n_frames, 4),
        },
        "peak_rss_bytes": int(rss_bytes),
        "mps_driver_allocated_bytes_at_end": mps_peak,
        "outputs": {"pose": "pose.npy", "rot6d": "rot6d.npy", "bvh": "motion.bvh"},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "frames_used.json").write_text(json.dumps(used))
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("frames", "joints", "output_fps", "device", "seconds", "peak_rss_bytes")
            }
        )
    )
    print(f"[run_clip] wrote {out}/pose.npy {pose.shape}, rot6d.npy {rot6d.shape}, motion.bvh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
