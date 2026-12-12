# Licences

Code in this repository is Apache-2.0 (`LICENSE`). Data, examples and documentation are CC BY 4.0
(`LICENSE-DATA`). No model weights are stored here.

## Dependencies

| Package | Use | Licence |
|---|---|---|
| numpy | arrays | BSD-3-Clause |
| scipy | least squares, signal processing | BSD-3-Clause |
| pydantic | data contracts, JSON Schemas | MIT |
| pyyaml | YAML files | MIT |
| typer | command line | MIT |
| opencv-python-headless | reading video, silhouettes, contact sheets | Apache-2.0 |
| mujoco | loading and replaying the MJCF model | Apache-2.0 |
| pin (Pinocchio) | loading the URDF model | BSD-2-Clause / BSD-3-Clause |
| mink | inverse kinematics on the MuJoCo model (fixed bone lengths, stance feet) | Apache-2.0 |
| qpsolvers, daqp (through mink) | quadratic programs of the inverse kinematics | LGPL-3.0 (qpsolvers), MIT (daqp) |
| junkyard-robotics | motion-signature format and functions (pinned to a commit) | Apache-2.0 |
| playwright (optional, development) | headless browser for renders, viewer checks and films | Apache-2.0 |
| pytest, ruff, jsonschema (development) | tests, lint, schema checks | MIT |

Checked on 12 December 2026 against the licence metadata and licence files of the versions pinned in
`uv.lock` (numpy 2.4, scipy 1.17, pydantic 2.14, pyyaml 6.0, typer 0.29, opencv-python-headless 5.1,
mujoco 4.1, pin 4.1, mink 1.4, playwright 1.66, pytest 9.2, ruff 0.17, jsonschema 4.26).

## Bundled

| Item | Where | Licence |
|---|---|---|
| three.js 0.170.0 (minified module) | `src/biomimicry/viewer/vendor/` and inlined in every showcase page | MIT (`THREE-LICENSE` next to it) |

## Tools called, not bundled

| Tool | Use | Licence |
|---|---|---|
| [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) | optional SSDLite person and subject box detection with [COCO_V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) | BSD-3-Clause code. Weights are downloaded into the local model cache. |
| ffmpeg | encoding rendered clips, downscaling videos for the showcase, films | LGPL/GPL depending on the build; called as a program |
| Chromium (through Playwright) | headless rendering | BSD-style |

## Optional, research only

| Component | Use | Constraint |
|---|---|---|
| DeepLabCut 3 (code) | runs the keypoint detector in a separate interpreter | LGPL-3.0; not imported by this package, not a dependency |
| SuperAnimal-Quadruped weights | 2D keypoints on real video | research use only; downloaded by the user, never committed; every report that used them says so |
| MoCapAnything V2 (code and weights, MIT) with DINOv2 large (Apache-2.0) and RMBG-1.4 (non-commercial) | candidate backbone in the benchmark only, in a separate interpreter | downloaded by the user, never committed; the matting network makes every run research-only; its reference skeletons are not redistributable |

The synthetic examples do not use the detector: their keypoints are projections of the known answer.
See `docs/rights_register.md` for the plan to replace research-only components.
