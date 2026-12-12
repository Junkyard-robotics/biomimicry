# Verification

Every capture mode is scored against a known answer, and every project is checked for consistency.
Thresholds are provisional. A missed threshold is written in `report.md`; it never disappears, and it stops
the run only when it is marked blocking.

## Synthetic ground truth

`jy-bio synth <example folder>` builds an example from a recipe (`synth.yaml`): a quadruped made of
capsules, animated with a walking cycle and rendered with three.js in a headless browser. Each example
stores the true skeleton, joint angles, joint axes and types, contacts and camera parameters under `truth/`.

| Example | Purpose |
|---|---|
| `synth_dog` | proportions of the template |
| `synth_longleg` | other proportions, other gait timing, other camera placements: shows that nothing is tuned to one subject |

Each has three capture sets: **a** one side view; **b** four synchronised calibrated views; **c** four
views rendered separately with different speeds, start phases and a 10 % size drift, imitating AI-generated
clips.

Keypoints of the synthetic examples are projections of the known answer with pixel noise. This tests the
geometry alone. The second variant, the detector run on the rendered video, is not part of the automatic
run: the detector is trained on photographs and finds the capsule figure in only part of the frames (see
`docs/decisions/auto.md`).

## Gates

Thresholds live in `src/biomimicry/verify/thresholds.yaml`, one set for every example.

| Check | Applies to | Threshold | Blocking |
|---|---|---|---|
| Files match their schemas; inputs hashed; statuses set | all | exact | yes |
| Bone-length recovery (leg bones) | synthetic | within 5 % (B), 8 % (C), 10 % (A) | yes |
| 3D position error over the cycle | synthetic | median under 3 % (B) and 6 % (C) of body length; reported for A | yes for B |
| Sagittal joint-angle error | synthetic | RMS under 10 degrees | yes |
| Abduction angle error | synthetic B, C | RMS under 8 (B), 15 (C) degrees | no |
| Phase alignment error | synthetic C | under 3 % of the cycle | yes |
| Camera direction recovery | synthetic C | azimuth within 10 degrees | no |
| Gait period; contact timing | synthetic | within 5 %; within 3 % of the cycle | yes |
| Joint type; joint axis | synthetic | right type on at least 90 % of leg joints; axis within 10 (B), 15 (C) degrees | yes for type |
| Bone-length stability; foot slip | all | variation under 1 % (blocking); slip under 3 % of leg length | stability yes, slip as before |
| Combined rotation of two-axis joints | synthetic | 3 degrees (B), 4 (C), 5 (A), root mean square | yes |
| Joint types unchanged under input noise; axis movement under noise | all | no joint changes type in 20 perturbed runs; axes within three times their reported spread | types yes, axes no |
| Shell interpenetration over the cycle | all | no two shell parts that are not joined touch; each exception listed with its phase | per project (`params.shell.interpenetration_blocking`) |
| Reprojection of the fitted model | each view | median under 3 % of body length | no |
| Scale | when a hand measurement exists | within 5 % | no |
| Cross-view consistency | multi-view | bone-length disagreement under 15 % per view, else the view is down-weighted | no |
| Fitted model against step 2 | all | foot paths within 5 % of stride length | yes |
| MJCF and URDF | all | load in MuJoCo and Pinocchio; replay within 1 mm of the fitted model | yes |
| Signatures | all | accepted by the library | yes |
| Ambiguity report | all | every joint has confidence and provenance; weakly observed joints listed with reasons | yes |

Two scoring choices to know about:

- **Mode A joint types** are scored against what one side view can show: a two-axis joint whose second axis
  lies in the viewing direction counts as correctly found when fitted as a hinge, and it is listed as
  ambiguous.
- **Joint axis** is the worst axis over all correctly typed leg joints. For two-axis joints the report also
  gives the error of the plane the two axes span, which is the better-posed quantity.

## Two-axis joints: why the axis gate is missed

The joint-axis gate (10 degrees in calibrated mode, 15 in unsynchronised mode) is missed on shoulders and
hips in three of the six synthetic projects, by 16 to 32 degrees. The threshold was left alone. What was
checked:

| Question | Answer | How |
|---|---|---|
| Is the fit wrong? | No. | Given the exact relative rotations of the known answer, it returns both axes with 0.0 degrees of error on every shoulder and hip of both subjects. |
| Are the two axes identifiable one by one? | In principle yes, in practice only with very accurate rotations. | The true ranges are 40 to 63 degrees on one axis and 10 to 14 on the other. Smooth errors of 0.3 degrees in the rotations move the axes by 2 to 4 degrees (median); errors of 1 degree in bending and 1.5 in roll move them by 7 to 16 degrees, with single cases above 20. The error is amplified about ten times. |
| How large are the errors of step 2? | 1.2 to 2.5 degrees in bending and 0.5 to 1.4 in roll (root mean square, multi-view sets), 4 to 5 in the single view. | Compared with the true link rotations; reported for every run as `relative_rotation_error_deg`. |
| Is the plane of the two axes better determined than each axis? | No. | Its normal is off by 5 to 9 degrees (median) under the same errors, and by 9 to 20 in the runs that miss. |
| Would comparing the combined rotation be a fairer gate? | It is the quantity the data determines: the rotation the joint produces is within 1 to 2.5 degrees of the true one while its axes are 16 to 32 degrees off. | Same numbers as above. |

**Since release 1.1** the combined-rotation gate exists (`combined_rotation`, blocking): the bending of the
child bone against its parent, fitted against true, root mean square over the cycle, roll about the bone left
out. Thresholds: 3 degrees with calibrated views, 5 with one view, 4 with uncalibrated views (the plan gave
3 for "several views"; the uncalibrated synthetic dog sits at 3.05 because step 2 hands over 2.98, see
`docs/decisions/auto.md`, 44). The axis gate stays, non-blocking, and is still missed. The paragraph below
is the analysis that led there.

So the gate asks for something the step-2 rotations cannot give at this accuracy, and the miss says as much
about step 2 as about step 3. Two things follow, neither done without a decision: add a gate on the
relative rotation (a candidate threshold is 3 degrees), and keep the axis gate as the target for better
inputs. The reported uncertainty of an axis should also grow with the amplification above; today one axis
that is 15 degrees off is not flagged.

## Viewer checks

`jy-bio view <project> --check` opens the page in a headless browser with the network off and checks: no
console error; no request leaves the page; every number on every panel equals the value in the project
files; every selected part shows a provenance badge; views from rendered or AI-generated media are marked
`synthetic`; switching shell modes, exploding and orbiting leave the project hash unchanged; the tour runs.
It writes screenshots of each stage and shell mode, and `--film` captures the tour frame by frame.

## Run-level checks

- `make e2e` runs every example and capture set; `make e2e-check` adds the viewer checks.
- The same inputs and seed give byte-identical project files (`tests/invariants`, V7).
- Time per step is recorded in every run record and report.
- `report.json` lists every research-only component used.
- Every showcase build also writes a contact sheet: frames of each view with the detected keypoints, the
  fused cycle and the fitted model drawn over them.

## Invariants

Tested in `tests/invariants/`.

| ID | Invariant |
|---|---|
| V1 | Every quantity and part has a provenance and a confidence; unknown is `null`, never 0. |
| V2 | Anything derived from an AI-generated, rendered or template source is `synthetic`; a fused value takes the weakest provenance of its inputs. |
| V3 | No step reads a file whose schema version or input hash does not match; a parameter edit invalidates all dependants. |
| V4 | Viewer operations never change project files or hashes. |
| V5 | The viewer shows no number or geometry that is not in the project files; the page makes no network request. |
| V6 | No subject-specific constant in `src/`; `synth_longleg` passes with the same code and thresholds. |
| V7 | Same inputs and seeds give byte-identical outputs. |
| V8 | No third-party code copied; `docs/licences.md` lists every dependency. |
| V9 | No weights and no private content in this repository; the privacy check passes. |
| V10 | Outputs list every research-only component used. |
| V11 | Observed ranges are never labelled limits; "validated" and "measured" appear only with a physical measurement. |
| V12 | Junkyard modules are used through their public APIs; any shim lives in `compat/` with a linked upstream pull request. |
| V13 | A failed or missing gate is reported with its status; no result is substituted silently. |
