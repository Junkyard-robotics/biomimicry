# Reuse inventory

Every algorithmic component of this package, as **reused** (a maintained library or project does the work)
or **own** (written here), with its size and the reason. Rule: before writing an algorithm, look for a
maintained implementation under a permissive licence and use it through `adapters/` or as a dependency;
own code needs a recorded reason (`docs/decisions/reuse.md`). Sizes are non-blank lines.

## State of the first release (v1), and what v1.1 does with each part

| Function | Where (v1) | Lines | v1 | v1.1 |
|---|---|---|---|---|
| Project folder, checked reads and writes, hashing | `project/store.py`, `project/io.py` | 225 | own | keep |
| Step graph, invalidation, run records | `project/runner.py`, `steps/registry.py` | 346 | own | keep |
| Reports and gates | `project/report.py`, `verify/gates.py`, `project/params.py` | 578 | own | keep; new gates |
| Data contracts, provenance, schemas | `contracts/` | 534 | own on pydantic | keep |
| Command line and Python API | `cli.py`, `api.py`, `e2e.py` | 817 | own on typer | keep |
| Subject class and template skeleton | `subjects/` | 184 + config | own (template CC0) | keep; joint priors used by step 3 |
| Subject and person boxes for clip cutting | `capture/clip_detection.py` | 196 | reused: torchvision SSDLite | keep |
| Pass tracking, scoring and cutting | `capture/clip_scoring.py`, `capture/clips.py`, `capture/pass_keypoints.py` | 964 | own | keep |
| 2D keypoints | `capture/detectors.py` | 293 | reused: DeepLabCut 3, SuperAnimal-Quadruped, in its own interpreter | keep; role reduced to contacts, reprojection checks and the baseline |
| Unseen joints placed from seen ones | `capture/unseen.py` | 109 | own | baseline only |
| Cycle extraction, phase alignment | `capture/cycle.py`, `steps/s2b_cycles.py` | 482 | own on SciPy | keep; applied to the backbone output too |
| Camera models, triangulation core | `capture/cameras.py` | 142 | own | keep (decision 2: aniposelib tried, not adopted) |
| Single-view lift, uncalibrated multi-view fusion | `capture/fusion.py`, `steps/s2c_triangulate.py` | 709 | own on SciPy least squares | baseline candidate A only |
| Silhouette widths | `capture/silhouette.py` | 78 | own on OpenCV | keep |
| Skeleton scaling | `steps/s1_skeleton.py` | 269 | own | keep; hand-given lengths first, held constant |
| Link orientations from positions (rotation fit) | `fit/frames.py`, `fit/rotations.py` | 334 | own | **replaced by mink** (inverse kinematics on MuJoCo); kept for the baseline |
| Contacts, root motion, gait | `fit/gait.py`, `steps/s2d_motion.py` | 387 | own | keep; stance feet become solver constraints |
| Joint-model fitting and selection | `fit/joints.py`, `steps/s3_kinematics.py` | 785 | own | keep; anatomy-first type rule, bootstrap and noise stability added |
| Kinematic model, forward kinematics | `fit/model.py` | 87 | own | keep for forward kinematics; its inverse kinematics is **replaced by mink** on the exported model |
| MJCF writer and replay | `export/mjcf.py` | 136 | own writer, replay reused: MuJoCo | keep |
| URDF writer and check | `export/urdf.py` | 96 | own writer, check reused: Pinocchio | keep |
| BVH writer | `export/bvh.py` | 53 | own | see decisions (format libraries) |
| glTF writer and reader | `export/glb.py` | 154 | own | see decisions (format libraries) |
| Parametric meshes | `export/mesh.py` | 88 | own | keep; used by the shell kit |
| Motion signatures | `export/signatures.py` | 53 | reused: Junkyard library | keep |
| Synthetic subject, renderer | `synth/` | 560 | own; rendering reused: three.js, Chromium, ffmpeg | keep |
| Shell step: placing kit parts, clearance | `steps/shell.py`, `shell/` | see files | own (designed parts; nothing to reuse) | the capsule generator of v1 is removed |
| Showcase builder, checks, contact sheet, film | `viewer/*.py` | 605 | own; three.js, Playwright, ffmpeg reused | rebuilt on the conventions of Teardown |
| Showcase page | `viewer/app.js`, `app.css`, `template.html` | see file | own on three.js | rebuilt |
| Privacy check | `privacy.py` | 74 | own | keep |

## Added by v1.1

| Function | Source | Licence | Where |
|---|---|---|---|
| Inverse kinematics with fixed bone lengths and stance feet | mink on MuJoCo | Apache-2.0 | `adapters/mink_ik/` |
| Monocular 3D motion (candidate backbone) | MoCapAnything V2, in its own interpreter | code and V2 weights MIT; parts under other terms, see `docs/rights_register.md` | `adapters/mocapanything/` |
| Restricted benchmark sets: fetch, readers, leak check | own (nothing to reuse: set-specific) | Apache-2.0 | `datasets/` |
| Benchmark scoring of backbone candidates | own on NumPy and SciPy | Apache-2.0 | `bench/` |
| Shell kit: designed parametric parts, clearance | own | Apache-2.0 | `shell/kit/` |
| Viewer conventions, tour, film capture | Teardown (conventions; no code bundled unless listed in `NOTICE`) | MIT | `viewer/` |

This table is updated in the pull request that adds or removes a component (V14).
