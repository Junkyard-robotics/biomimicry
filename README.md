# Junkyard Biomimicry

Turn a video of an animal into robot kinematics: skeleton, joints, motion signatures, MJCF/URDF and an
interactive page.

[![ci](https://github.com/Junkyard-robotics/biomimicry/actions/workflows/ci.yml/badge.svg)](https://github.com/Junkyard-robotics/biomimicry/actions/workflows/ci.yml)
[![code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![data and docs: CC BY 4.0](https://img.shields.io/badge/data%20and%20docs-CC%20BY%204.0-lightgrey)](LICENSE-DATA)
[![python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)

[![A rendered quadruped walking, the skeleton fitted to it, and the kinematic model of bars and bearings moving in sync](docs/assets/readme/hero.gif)](https://junkyard-robotics.github.io/biomimicry/synth_dog-c/)

<sub>One gait cycle of the synthetic example `synth_dog`, capture set c (four separate views, cameras
unknown). Left: one of the four rendered source clips. Middle: the skeleton moving as fitted in step 2d, seen from the
side. Right: the kinematic model of step 3. Middle and right are frames of the project's own offline page,
at the phase of each clip frame. Built with `uv run jy-bio view` and Playwright.</sub>

**Live showcase:** <https://junkyard-robotics.github.io/biomimicry/>, one offline page per project, built
from `main` by the `pages` workflow.

Give it one or several clips of an animal walking. It returns a project folder with a skeleton, the motion
over one gait cycle, a kinematic graph (joint types, axes, observed ranges, each with a confidence and a
provenance), simulation files (MJCF, URDF), motion signatures, a report of every check, and one offline
HTML page that shows the fitted model as bars and bearings, in sync with the source videos.

All numbers are **estimated, fitted or computed** from video. Nothing is a physical measurement unless its
provenance says `measured`, and observed ranges are not joint limits.

## Pipeline at a glance

The step numbers are the ones in the step graph (`src/biomimicry/steps/registry.py`). Steps run in the
order 0, 2a, 2b, 2c, 1, 2d, 3.

| Step | What it does | State |
|---|---|---|
| 0 | Requirements capture: check the clips and their rights, resolve the capture mode | ✅ |
| 2a | Keypoints per view | ✅ |
| 2b | Cycle extraction and phase alignment | ✅ |
| 2c | Cameras and triangulation | ✅ |
| 1 | Geometry and skeleton | ✅ |
| 2d | Motion on the skeleton | ✅ |
| 3 | Kinematic identification: joint types, axes, observed ranges; MJCF, URDF, motion signatures | ✅ |
| shell | Robot shell | ⏳ registered, the layer is empty |
| 4 | Mechanism selection and motor-count reduction | ⏳ answers `not_available` |
| 5 | Bricks and CAD | ⏳ answers `not_available` |
| 6 | Structural mechanics and dynamics | ⏳ answers `not_available` |
| 7 | Electronics and control | ⏳ answers `not_available` |
| 8 | Manufacturing | ⏳ answers `not_available` |

```mermaid
flowchart LR
  V[clips + sources.yaml] --> S0[0 requirements] --> S2a[2a keypoints] --> S2b[2b cycles] --> S2c[2c cameras, 3D]
  S2c --> S1[1 skeleton] --> S2d[2d motion] --> S3[3 kinematics]
  S3 --> OUT[MJCF, URDF, signatures, page]
  S3 -. signatures .-> LIB[(Junkyard-library)]
  LIB -. motion search .-> S4[4 mechanism selection ⏳]
```

**Where [Junkyard-library](https://github.com/Junkyard-robotics/Junkyard-library) plugs in.** Today: step 3
writes `signatures.json` (foot paths and joint profiles) with the library's own functions
(`junkyard.kin.signature`, pinned to a commit in `pyproject.toml`), so a path from an animal can be compared
with the library's mechanisms without conversion. Planned: step 4 selects mechanisms from these signatures
through the library's motion search (`docs/ROADMAP.md`). Step 4 is not built.

## Capture modes

From `docs/method.md` (section 2) and the mode resolution in `src/biomimicry/steps/s0_requirements.py`.

| Mode | You have | 3D comes from | What you get |
|---|---|---|---|
| A | one view | the view plane, plus the template for depth | sagittal motion; everything that depends on the template is tagged `synthetic`, and out-of-plane motion is listed as not observable |
| B | several synchronised views with a calibration file | triangulation frame by frame | 3D per frame |
| C | several views filmed or generated separately, cameras unknown (AI-generated clips included) | one shared cycle: phase alignment, then cameras and 3D solved together | one 3D gait cycle; views from AI-generated or rendered clips are tagged `synthetic` and weigh less |

With `--mode auto` (the default), one view gives A, several views with a calibration file give B, several
without give C. Walking passes cut from a longer recording (`jy-bio clips`) always run in mode C.

## Quickstart

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Checked on a fresh clone of `main` at `8c79e19`.

```sh
git clone https://github.com/Junkyard-robotics/biomimicry.git
cd biomimicry
uv sync
uv run playwright install chromium        # only for renders, viewer checks and films

uv run jy-bio init build/projects/demo --media examples/synth_dog --set c
uv run jy-bio run build/projects/demo
uv run jy-bio verify build/projects/demo
uv run jy-bio view build/projects/demo    # writes build/projects/demo/view/index.html
```

`run` ends with the step table:

```text
synth_dog-c  (.../build/projects/demo)
  s0     ok                 Requirements capture
  s2a    ok                 Keypoints per view
  s2b    ok                 Cycle extraction and phase alignment
  s2c    ok                 Cameras and triangulation
  s1     ok                 Geometry and skeleton
  s2d    ok                 Motion on the skeleton
  s3     ok                 Kinematic identification  missed: axis_stability
  shell  ok                 Robot shell (later stage, empty)
  s4     not_available      Mechanism selection and motor-count reduction
  ...
  s8     not_available      Manufacturing
```

`verify` ends with `status: ok   blocking gates missed: none   others missed: s3/axis_stability, verify/joint_axis`.

Files written to `build/projects/demo/` (listed from that run):

```text
project.yaml  requirements.yaml  sources.yaml  capture.json   init, step 0
skeleton.json  body.glb  export/body.obj                    step 1
keypoints/<view>.npz  cycles/<view>.npz                     steps 2a, 2b
cameras.json  fused.npz                                     step 2c
motion.npz  motion.json  gait.json                          step 2d
kinematic_graph.json  kinematics.npz  loops.json            step 3
robot.mjcf  robot.urdf  signatures.json                     step 3
export/motion.bvh  export/motion.glb  export/joint_angles.csv  step 3
shell.json                                                  empty shell layer
report.md  report.json  reports/  runs/                     every step
view/index.html  view/contact_sheet.jpg  view/media/        jy-bio view (one 1.3 MB HTML file)
```

Then ask it things (every command takes `--json`):

```sh
uv run jy-bio query build/projects/demo joints
uv run jy-bio query build/projects/demo ambiguities
uv run jy-bio compare build/projects/demo --alt shoulder_joint_l=hinge
uv run jy-bio ik build/projects/demo --foot fore_paw_l --target 0.15 0.08 0.02
uv run jy-bio export build/projects/demo mjcf
```

```text
$ uv run jy-bio query build/projects/demo joints        (first lines)
  neck_joint           hinge      conf 0.91  synthetic observed range [11.94] deg
  head_joint           fixed      conf 0.90  synthetic observed range [] deg
  tail_joint           hinge      conf 0.94  synthetic observed range [28.19] deg
  shoulder_joint_l     universal  conf 0.89  synthetic observed range [12.48, 47.34] deg

$ uv run jy-bio compare build/projects/demo --alt shoulder_joint_l=hinge
  shoulder_joint_l     current     universal  residual 1.01 deg  score 82.3  downstream 1.3 mm
  shoulder_joint_l     alternative hinge      residual 2.58 deg  score 102.9  downstream 14.9 mm
```

`make e2e` runs every example end to end; `make site` also builds the showcase folder.

## Outputs

From `docs/method.md`, section 1.

| File | Format | What it is for |
|---|---|---|
| `skeleton.json`, `body.glb`, `export/body.obj` | JSON, glTF, OBJ | joint graph, bone lengths, rest pose; body segments bound to link ids |
| `motion.npz`, `motion.json`, `gait.json` | NumPy, JSON | positions and link rotations over one cycle, with confidence and provenance; period, duty factors, contacts |
| `kinematic_graph.json`, `kinematics.npz` | JSON, NumPy | links and joints (type, axes, observed range, confidence), candidate models with residuals, ambiguities |
| `robot.mjcf` | MuJoCo XML | simulate or replay the fitted model in MuJoCo |
| `robot.urdf` | URDF | load the fitted model in ROS tools or Pinocchio |
| `signatures.json` | JSON, library format | foot paths and joint profiles, comparable with the mechanisms of Junkyard-library |
| `export/motion.bvh`, `export/motion.glb`, `export/joint_angles.csv` | BVH, glTF, CSV | the fitted cycle for animation tools and spreadsheets |
| `report.md`, `report.json` | Markdown, JSON | every gate with value, threshold, status; research-only components used |
| `view/index.html` | single HTML file | the offline page: the model as bars and bearings, the source videos, the numbers with the file they come from |

## Examples

Generated by `make site` on a fresh clone of `main` at `8c79e19` (`build/e2e/<project>/report.json`).
Each synthetic example has a known answer and runs in three capture sets: a (one side view), b (four
synchronised, calibrated views), c (four separate views, imitating AI-generated clips).

| Project | What it is | Mode | Blocking gates | Other gates missed | Showcase |
|---|---|---|---|---|---|
| `synth_dog-a` | rendered quadruped, template proportions, walk; one side view | A | 25 of 25 pass | none | [synth_dog-a](https://junkyard-robotics.github.io/biomimicry/synth_dog-a/) |
| `synth_dog-b` | same, four synchronised calibrated views | B | 26 of 26 pass | `verify/joint_axis` | [synth_dog-b](https://junkyard-robotics.github.io/biomimicry/synth_dog-b/) |
| `synth_dog-c` | same, four separate views, cameras unknown | C | 26 of 26 pass | `s3/axis_stability`, `verify/joint_axis` | [synth_dog-c](https://junkyard-robotics.github.io/biomimicry/synth_dog-c/) |
| `synth_longleg-a` | rendered quadruped, shorter trunk, longer legs, trot; one side view | A | 25 of 25 pass | `s3/axis_stability` | [synth_longleg-a](https://junkyard-robotics.github.io/biomimicry/synth_longleg-a/) |
| `synth_longleg-b` | same, four synchronised calibrated views | B | 26 of 26 pass | `verify/joint_axis` | [synth_longleg-b](https://junkyard-robotics.github.io/biomimicry/synth_longleg-b/) |
| `synth_longleg-c` | same, four separate views, cameras unknown | C | 26 of 26 pass | `s3/axis_stability`, `verify/joint_axis` | [synth_longleg-c](https://junkyard-robotics.github.io/biomimicry/synth_longleg-c/) |
| `dog-a` | filmed dog, work in progress (below) | C | 20 of 21 pass; **missed: `s3/foot_paths`** | `s2b/cycles_per_view`, `s2d/foot_slip`, `s3/axis_stability` | [dog-a](https://junkyard-robotics.github.io/biomimicry/dog-a/) |

The synthetic examples are scored against their known answer and must pass every blocking gate. The filmed
dog has no known answer: it runs to the end and every gate it misses is listed.

**The dog (`examples/dog`).** Work in progress. One complete gait cycle of one side so far: a single walking pass, right side to a phone standing on the floor (1.2 s). The other passes of the recording are shorter than a stride or hide the legs, and the left side gave nothing usable; new footage filmed from farther away is needed. The skeleton comes from a standing photo with a tape. Mode C because the clip is a walking pass cut from a longer
recording (`jy-bio clips`). Footage and photo: CC BY 4.0, filmed by the repository owner
(`examples/dog/sources.yaml`). Keypoints: DeepLabCut 3 with the research-only SuperAnimal-Quadruped
weights, stored in `examples/dog/keypoints_in/` so the example runs without the detector.

| Gate (dog-a) | Value | Threshold | Blocking | Result |
|---|---:|---|---|---|
| `s3/foot_paths` fitted model against step-2 foot paths (share of stride) | 0.057 | at most 0.05 | yes | **missed** |
| `s2b/cycles_per_view` complete cycles per view | 1 | at least 6 (flagship) | no | **missed** |
| `s2d/foot_slip` foot slip during stance (share of leg length) | 0.155 | at most 0.03 | no | **missed** |
| `s3/axis_stability` axes under input noise (multiple of their spread) | 22.6 | at most 3 | no | **missed** |
| `s2d/ik_residual` rigid-skeleton residual (share of body length) | 0.044 | at most 0.05 | yes | ok |
| `s1/standing_pose` standing skeleton against the photo | 0.0 | at most 0.03 | yes | ok (the rest pose is the photo) |
| `s3/mjcf_replay` MuJoCo replay against the fitted foot paths (m) | 0.00055 | at most 0.001 | yes | ok |

What the next footage needs: `docs/BLOCKED.md`, section 1, and `examples/dog/media/README.md`.

To add your own: a folder with the clips and a `sources.yaml` naming each clip's view, owner, licence and
origin. Nothing else is needed for a subject of an existing class.

## Gates

A gate that fails or has no data is reported with its status; a blocking gate that fails stops the run
(filmed footage with no known answer can be run past it with `--past-gates`, and the miss stays in every
report). Thresholds: `src/biomimicry/verify/thresholds.yaml` and the step parameters; full table and
reasons: `docs/verification.md`.

Blocking gates, as they appear in the reports of the e2e run above:

| Step | Gate | Checks | Threshold | Applies to |
|---|---|---|---|---|
| 0 | `files_validate`, `media_declared`, `views_present`, `views_unique` | project files validate; every clip has an owner, a licence and an origin; at least one view; repeated views are declared walking passes | exact | all |
| 0 | `media_present` | the clips are on disk | exact | when a detector must read the video (the dog) |
| 2a | `keypoint_confidence` | median keypoint confidence on feet and main leg joints | at least 0.6 | all |
| 2c | `views_per_joint` | every reconstructed joint states which views contributed | exact | all |
| 1 | `joints_accounted`, `scale_source` | every template joint present or marked absent; the scale source is recorded | exact | all |
| 1 | `standing_pose` | standing skeleton against the photo (shoulder height, hip height, body length) | at most 0.03 | when a standing photo is given (the dog) |
| 2d | `ik_residual` | rigid-skeleton residual, share of body length | at most 0.05 | all |
| 3 | `foot_paths` | fitted model against step-2 foot paths, share of stride length | at most 0.05 | all |
| 3 | `mjcf_loads`, `mjcf_replay`, `urdf_pinocchio` | MJCF loads in MuJoCo and replays the fitted foot paths; URDF loads in Pinocchio and reproduces the model | within 1 mm | all |
| 3 | `joints_complete`, `ambiguity_report`, `signatures` | every joint has a type, axes, a confidence and a provenance; weakly observed joints listed with reasons; signatures accepted by the library format | exact | all |
| 3 | `type_stability` | joint types unchanged under input noise (20 perturbed runs) | 0 joints change | all |
| verify | `contracts`, `bone_stability` | schemas validate, inputs hashed, statuses set; bone-length variation over the cycle | exact; at most 1 % | all |
| verify | `bone_length` | leg bone lengths against the known answer | 10 % (A), 5 % (B), 8 % (C) | synthetic |
| verify | `sagittal_angle` | sagittal joint-angle error, RMS | 10 degrees | synthetic |
| verify | `gait_period`, `contact_timing` | gait period; touchdown and lift-off timing | 5 %; 3 % of the cycle | synthetic |
| verify | `joint_type` | right joint type on leg joints | at least 90 % | synthetic |
| verify | `combined_rotation` | rotation produced by each two-axis joint, RMS | 5 (A), 3 (B), 4 (C) degrees | synthetic |
| verify | `position_error` | 3D joint position error, median, share of body length | 3 % | synthetic, mode B |
| verify | `phase_alignment` | phase alignment between views, share of the cycle | 3 % | synthetic, mode C |

Non-blocking gates (reported, never hidden) include foot slip, contact height, reprojection per view,
cross-view bone agreement, period agreement, abduction angle, camera azimuth, joint axis, axis stability
under noise and the scale check.

## Status and limits

- **The real dog is work in progress.** One complete gait cycle of one side so far: a single walking pass, right side to a phone standing on the floor (1.2 s). The other passes of the recording are shorter than a stride or hide the legs, and the left side gave nothing usable; new footage filmed from farther away is needed. The skeleton comes from a standing photo with a tape. In the e2e run it passes 20 of its 21 blocking gates and misses `s3/foot_paths` (0.057 against at most 0.05), plus three non-blocking gates (table under Examples). The mesh shell experiment for the dog has not started (`docs/BLOCKED.md`).
- **Steps 4 to 8 are not available.** Mechanism selection, CAD, structural mechanics, electronics and
  manufacturing are registered in the step graph and answer `not_available`.
- **No robot shell or embodiment.** The shell layer exists in the files and is empty; the pages draw the
  kinematic model itself.
- **No MCP server.** This repository has a command line, a Python API (`biomimicry.api`) and an agent skill
  (`skill/SKILL.md`). An MCP server is planned for v1.2 (`docs/ROADMAP.md`).
- Quadruped walking only; spine, neck and tail are single links.
- A single side view cannot see abduction; those joints are fitted as hinges and listed as ambiguous.
- The two axes of a two-axis joint are individually uncertain when the second motion is small. The
  joint-axis gate is missed on several synthetic projects; the model says so (confidence, spread,
  ambiguity list) instead of guessing silently (`docs/verification.md`, "Two-axis joints").
- Keypoints of the synthetic examples are projections of the known answer with pixel noise: they test the
  geometry, not a detector.

More: `docs/BLOCKED.md` (what needs a person), `docs/ROADMAP.md` (what comes next).

## How it works

`docs/method.md` describes each step; `docs/verification.md` the checks and thresholds;
`skill/SKILL.md` teaches an agent the loop of commands.

## Related work and credits

- [Teardown](https://github.com/elvarofficial/teardown) (MIT): the showcase page follows its interface
  conventions (full-bleed stage, floating panels, part list, staged explode, tour, film). No code copied.
- [three.js](https://threejs.org/) (MIT), bundled in `src/biomimicry/viewer/vendor/` and inlined in every page.
- [mink](https://github.com/kevinzakka/mink) (Apache-2.0), [MuJoCo](https://github.com/google-deepmind/mujoco)
  (Apache-2.0), [Pinocchio](https://github.com/stack-of-tasks/pinocchio) (BSD-2-Clause), OpenCV
  (Apache-2.0), SciPy and NumPy (BSD-3-Clause): called as dependencies.
- [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) 3 (LGPL-3.0, separate interpreter) with the
  SuperAnimal-Quadruped weights (research use only, downloaded by the user, never committed): the keypoints
  of the dog example (`examples/dog/keypoints_in/`). Reports built from them list it as research-only.
- MoCapAnything V2 (Kehong Gong and co-authors; MIT code and weights, with DINOv2 large, Apache-2.0, and
  RMBG-1.4, non-commercial; separate interpreter): a candidate motion backbone in the
  bake-off only (`docs/bakeoff.md`), not in the default pipeline.
- Benchmark scores in `docs/` were computed on MV-SyDog and 3DDogs (University of Surrey, CVSSP), used for
  non-commercial research and not redistributed (citations in `NOTICE`).

Full list with versions: `NOTICE`, `docs/licences.md`, `docs/rights_register.md`. No model weights are
stored in this repository.

## Contributing

Read `CLAUDE.md` first: it holds the hard rules (nothing private, no copied code, no weights, wording) and
the invariants. Before a pull request:

```sh
make lint && make test
uv run jy-bio schemas --check && uv run jy-bio privacy-check && uv run jy-bio data leak-check
make e2e            # then look at build/e2e/<project>/view/contact_sheet.jpg
```

Questions and bugs: [Issues](https://github.com/Junkyard-robotics/biomimicry/issues).

## Part of Junkyard

[Junkyard-robotics](https://github.com/Junkyard-robotics) builds open mechanical design data for robots.
[Junkyard-library](https://github.com/Junkyard-robotics/Junkyard-library) is the library of mechanisms
and computed motion this repository writes its signatures for.

## Licence

Code: Apache-2.0 (`LICENSE`). Data, examples and documentation: CC BY 4.0 (`LICENSE-DATA`). Third-party
components keep their own licences (`NOTICE`, `docs/licences.md`).

## Citation

See `CITATION.cff` (GitHub shows a "Cite this repository" button).
