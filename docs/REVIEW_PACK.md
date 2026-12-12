# Review pack (v1.1)

> State of v1.1 as reviewed. The rework of 12 December 2026 changed the dog (photo skeleton, new footage),
> removed the shell from the pages and added the look-before-publishing rule: see `docs/diagnosis_v1_1.md`,
> `docs/ab_dog.md` and `docs/BLOCKED.md`, section 1. The images below show the pages as they were.

For the review session. Numbers come from `make e2e-check` on 12 December 2026 (`build/e2e/*/report.json`)
and from `docs/bakeoff.md`. All values are estimated, fitted or computed, except the hand measurements of
the dog, which are tagged `measured`.

## 1. What v1.1 did

| Step of the plan | State | Where |
|---|---|---|
| 0. Reuse inventory | done | `docs/reuse_inventory.md`, `docs/decisions/reuse.md` |
| 1. Standard solvers (mink on MuJoCo for fixed-length inverse kinematics) | done | `adapters/mink_ik/` |
| 2. Backbone bake-off | done; **no candidate meets the rule**, the pipeline stays on the current method | `docs/bakeoff.md` |
| 3. Robust joint identification (anatomy first, bootstrap, noise stability) | done | `fit/joints.py`, `steps/s3_kinematics.py` |
| 4. Designed shell kit with clearance by construction | done; parts still touch on four of six synthetic sets | `shell/` |
| 5. Showcase on Teardown's conventions | done | `viewer/` |
| 6. The dog as flagship | **not reached**: hand measurements are in, the footage is the old one, four blocking gates are missed | `docs/BLOCKED.md`, section 1 |
| 7. This pack | done | |

- Six synthetic projects (two subjects, three capture modes): every blocking gate passes on all six, with
  one code base and one set of thresholds.
- 75 tests, including the invariants; lint, privacy check and restricted-data leak check pass.
- One offline page per project (2.2 to 2.4 MB); the eight headless checks pass on all seven pages.

## 2. Look first

| | |
|---|---|
| ![shell on](review/step5_stage3_shell_on.jpg) | ![taken apart](review/step5_stage3_shell_exploded.jpg) |
| Synthetic dog, four separate views: the designed shell on the fitted model | The same, taken apart: covers, housings, skeleton |
| ![dog](review/dog_stage3_shell_on.jpg) | ![dog taken apart](review/dog_stage3_shell_exploded.jpg) |
| The filmed dog, with its missed gates in the status panel | The filmed dog, taken apart |

The tour of the dog page as a film (28 s): [`review/dog_tour.mp4`](review/dog_tour.mp4). Contact sheet of
the dog: [`review/dog_contact_sheet.jpg`](review/dog_contact_sheet.jpg).

By eye: the synthetic model walks like its source and the shell reads as a robot. The filmed dog's trunk
and proportions are plausible, but its far-side legs and the head and tail are not trustworthy, and its
gait numbers (stride 0.96 m, speed 1.8 m/s for a walk) look too large for a dog of this size.

## 3. Results on the synthetic projects

Columns are `<subject>-<capture set>`: a = one side view, b = four calibrated views, c = four separate
unsynchronised views. Shares are of body length, stride or cycle as the gate says; angles in degrees.

| Gate | dog-a | dog-b | dog-c | longleg-a | longleg-b | longleg-c | Threshold | Blocking |
|---|---|---|---|---|---|---|---|---|
| Rigid-skeleton residual | 0.00581 | 0.00319 | 0.00414 | 0.00655 | 0.00439 | 0.00368 | at most 0.05 | yes |
| Foot slip during stance | 0 | 0 | 0 | 0 | 0 | 0 | at most 0.03 | no |
| Contacts consistent with foot height | 1 | 1 | 1 | 1 | 1 | 1 | at least 0.9 | no |
| Fitted model against Step 2 foot paths | 0.03 | 0.0106 | 0.00993 | 0.0156 | 0.0104 | 0.00731 | at most 0.05 | yes |
| MJCF loads in MuJoCo and reproduces the fitted model | 0 | 0 | 0 | 0 | 0 | 0 | at most 0.001 | yes |
| MuJoCo position-control replay against the fitted foot paths | 0.00028 | 0.00028 | 0.00019 | 0.00061 | 0.00053 | 0.00054 | at most 0.001 | yes |
| URDF loads in Pinocchio and reproduces the fitted model | 0 | 0 | 0 | 0 | 0 | 0 | at most 0.001 | yes |
| Joint types unchanged under input noise | 0 | 0 | 0 | 0 | 0 | 0 | 0 joints | yes |
| Axes under input noise stay within their reported spread | 2.41 | 2 | **3.94 missed** | **4.75 missed** | 1.53 | **3.54 missed** | at most 3 x spread | no |
| Shell parts that touch over the fitted motion | **2 missed** | **2 missed** | **2 missed** | **1 missed** | 0 | 0 | 0 | no |
| Bone-length variation over the cycle | 0 | 0 | 0 | 0 | 0 | 0 | at most 0.01 | yes |
| Bone-length recovery, leg bones | 0.0191 | 0.00527 | 0.0243 | 0.0252 | 0.00407 | 0.0367 | at most 0.05 / at most 0.08 / at most 0.1 | yes |
| 3D joint position error over the cycle | 0.0341 | 0.00795 | 0.0153 | 0.0752 | 0.00635 | 0.0113 | at most 0.03 / at most 0.06 / reported | no / yes |
| Sagittal joint-angle error | 4.31 | 2.57 | 5.13 | 1.75 | 1.01 | 3.34 | at most 10.0 | yes |
| Out-of-plane | 4.42 | 1.18 | 0.64 | 2.79 | 0.92 | 0.49 | at most 15.0 / at most 8.0 / reported | no |
| Gait period | 0.00086 | 0.00501 | 0.00141 | 0.00205 | 0.0156 | 0.00066 | at most 0.05 | yes |
| Contact timing | 0.0277 | 0.0251 | 0.0169 | 0.0231 | 0.0256 | 0.0111 | at most 0.03 | yes |
| Joint type recovery | 1 | 1 | 1 | 1 | 1 | 1 | at least 0.9 | yes |
| Joint axis recovery | 7.88 | **24.2 missed** | **17.8 missed** | 11.7 | **28.5 missed** | **19.5 missed** | at most 10.0 / at most 15.0 / reported | no |
| Combined rotation of two-axis joints | 4.84 | 2.3 | 3.05 | 3.02 | 1.22 | 2.64 | at most 3.0 / at most 4.0 / at most 5.0 | yes |
| Scale against the known body_length | – | 0.001 | – | – | 0.0017 | – | at most 0.05 | no |
| Phase alignment between views | – | – | 0.00102 | – | – | 0.00233 | at most 0.03 | yes |
| Camera pose recovery | – | – | 0.212 | – | – | 0.581 | at most 10.0 | no |

## 4. Missed

- **Joint axis (not blocking)**: missed in sets b and c of both subjects (17.8 to 28.5 degrees). Only
  two-axis joints miss. The combined rotation of the same joints, which is what the motion needs, passes
  everywhere (1.2 to 4.8 degrees). Cause and discussion in `docs/verification.md`.
- **Axes under input noise (not blocking)**: missed on three sets (3.5 to 4.8 times the reported spread
  against 3): the reported spread is too narrow.
- **Shell parts that touch (not blocking on synthetic sets)**: 1 or 2 pairs left on four sets, a knee
  housing against the chassis by 5 to 28 mm when the leg folds under the body. Listed on the page.
- **Bake-off thresholds**: 10 degrees on real dogs and 7 on synthetic ones are missed by every candidate
  (best 16.0 and 12.9).
- **The dog**: `docs/BLOCKED.md`, section 1.

## 5. Decisions waiting for a person

1. **Backbone.** MoCapAnything with fixed bone lengths is 29.4 % better than the current method on six
   real-dog clips, against a bar of 30 %. Keep the current method, adopt it anyway, or score the rest of
   the reference set first (`docs/BLOCKED.md`, section 5).
2. **Footage for the dog.** The two recordings give two complete gait cycles of one side. The flagship
   needs passes with three cycles in frame, both sides (`docs/BLOCKED.md`, section 1).
3. **Where the hand measurements were taken.** With the scale set by the four limb lengths, the model's
   shoulder height is 0.55 m against 0.63 m by hand and its body length 0.46 m against 0.58 m.
4. **Joint-axis gate**: keep as is with the combined-rotation gate beside it (current state), or drop it.

## 6. Thin margins

1. Contact timing 0.023 to 0.028 against 0.03 in sets a and b.
2. Combined rotation 4.84 against 5 on `dog-a`, 3.05 against 4 on `dog-c`, 3.02 against 5 on `longleg-a`.
3. Mode A position error 3.4 % and 7.5 % of body length: depth comes from the template.
4. Fitted model against step-2 foot paths 0.030 against 0.05 on `dog-a`.

## 7. Not done

- Candidate D of the bake-off (a 4D reconstruction route); foot slip and contact timing on the reference
  sets; the rest of the 3DDogs archive (13 % was read).
- Comparison videos per bake-off candidate: every frame of the reference sets is restricted, so none is
  published; angle-curve sheets per clip are kept outside this repository.
- From Teardown's page: callouts with leader lines, the animated pointer, a fixed sheet (list in decision
  47).
- A rented GPU was not needed: MoCapAnything runs on the Mac at 0.2 to 0.5 s per frame.
- Similarity scan (V8): not run.

## 8. Automatic decisions

All 51 are in `docs/decisions/auto.md` with how to undo each. From v1.1, the ones most worth a second
opinion: 43 (joint types start from the anatomy), 44 (combined-rotation thresholds), 45 and 46 (how the
shell reaches clearance, and when touching parts block), 48 (measured limb lengths set the scale), 49 (the
bake-off outcome), 51 (the dog still runs past its gates).
