# Blocked

What could not be done without a human, and what was done instead. Everything not listed here was built.

## 1. The dog (flagship) is work in progress: the new footage holds one gait cycle

**State (12 December 2026, rework after v1.1).** The skeleton now comes from the standing photo and passes
its blocking gate. The new recording was cut with `jy-bio clips`: it yields one walking pass with one
complete cycle, right side to the camera. The dog is shown from that pass, labelled "work in progress" and
listed after the synthetic examples. `docs/diagnosis_v1_1.md` explains what was wrong with v1.1 and
`docs/ab_dog.md` compares the two motion methods.

| Step | Gate | v1.1 | Now | Threshold | Blocking | Result |
|---|---|---:|---:|---|---|---|
| 2a | Median keypoint confidence | 0.833 | 0.819 | at least 0.6 | yes | ok |
| 2b | Complete cycles per view | 2 | 1 | at least 6 (flagship) | no | **missed** |
| 1 | Standing pose against the photo (withers height, hip joint height, chest to rump) | | 0.0 | at most 0.03 | yes | ok, by construction: the rest pose is the photo |
| 1 | Scale source | hand-measured lengths of 8 links | standing photo, 14 links | | yes | ok |
| 2d | Rigid-skeleton residual (share of body length) | 0.060 | 0.044 | at most 0.05 | yes | ok |
| 2d | Foot slip during stance (share of leg length) | 0.00002 | 0.155 | at most 0.03 | no | **missed** (pinning is no longer forced where contact is uncertain) |
| 2d | Contacts consistent with foot height | 1.0 | 0.98 | at least 0.9 | no | ok |
| 2d | Reprojection of the fitted model onto the detected keypoints | | 0.051 | reported | no | |
| 3 | Fitted model against step-2 foot paths (share of stride) | 0.090 | 0.057 | at most 0.05 | yes | **missed** |
| 3 | MuJoCo position-control replay | 0.0009 | 0.0006 | at most 0.001 | yes | ok |
| 3 | Joint types unchanged under input noise | 7 joints change | 0 | 0 joints | yes | ok, by construction: types are the anatomical priors |
| 3 | Axes under input noise within their reported spread | 15.2 | 22.6 | at most 3 | no | **missed** |

**What the footage gives.** The phone stood on the floor about two body lengths from the dog's path, so
the dog is fully in frame for 0.5 to 1.4 s per crossing. Under the clip rules as written (three cycles,
0.4 s dropped at each end) no pass qualifies. With the recorded fallback, one crossing is kept (frames 322
to 393, a slow walk, one complete cycle); nine other candidates are rejected: four are steady and in frame
but shorter than a stride, five have the legs hidden or the body turning. Left side: nothing usable. Six
pooled cycles per side are out of reach with this recording. See `examples/dog/media/clips_report.md`.

**Needs: footage filmed from farther away.** Camera 4 to 5 m from a straight path of 6 m or more, at the
height of the dog's back, landscape, 60 frames per second; the dog walking at a steady pace across the
whole frame; at least three passes in each direction; nobody between the camera and the legs. A second
camera from the front would give depth. Then `jy-bio clips examples/dog --raw <file>` and a rerun.

**Needs: a check of the annotated photo.** `examples/dog/measurement/standing_photo_annotated.jpg` shows
where each landmark was placed. Hip joint and stifle are under the coat and uncertain by about 3 cm.
Corrections go into `landmarks.yaml` next to it, then `jy-bio measure-photo`.

**Decision open to the owner.** `docs/ab_dog.md` recommends keeping the current method over MoCapAnything
on this clip; the renders are in `docs/review/look/`.

**Not started: the mesh shell experiment.** It was to begin only after the dog passes its blocking gates
and the look check. One blocking gate is missed, so it was not begun.

## 2. The detector's other point names

Only the leg points were checked against the frames. `neck_base` sits at the collar and `neck_end` is
unreliable on this footage (median confidence 0.41); our mapping of those two to the head base and neck
base is doubtful and was left as it was.

## 3. Not built from the architecture document

See `docs/ROADMAP.md`, "Open against the architecture".

## 4. Byte-identical reruns (closed)

Closed on 12 December 2026. The last-digit differences came from the step computation inside the
library optimiser used for the joint fit (its linear algebra runs on the platform's BLAS and LAPACK, which
on Apple's Accelerate rounded differently from one process to the next: identical residuals, next iterate
1e-14 apart). The joint fit and the model's inverse kinematics now use `fit/lm.py`, a small
Levenberg-Marquardt whose sums are exactly rounded. Twenty fresh runs over the three capture modes gave
identical bytes, and the invariant test asks for byte identity on every file again, with no tolerance.

## 5. Backbone choice after the bake-off (a decision for a person)

**State.** `docs/bakeoff.md`: no candidate meets the rule set before scoring. MoCapAnything with fixed bone
lengths (candidate C) is 29.4 % better than the current method on real dogs, against a bar of 30 %, on six
clips; it is better on every one of them. The pipeline stays on the current method with hand-measured link
lengths, as the rule says.

**What is needed.** One of:

- keep the current method (nothing to do);
- adopt C for single-view captures, accepting a model whose matting network is non-commercial and whose
  reference skeleton cannot be redistributed;
- score the rest of the 3DDogs archive first (87 % of it was not read; several hours of download) and apply the rule
  again.

