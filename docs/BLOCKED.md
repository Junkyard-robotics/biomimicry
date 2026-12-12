# Blocked

What could not be done without a human, and what was done instead. Everything not listed here was built.

## 1. The dog (flagship) misses its gates: it needs new footage

**State.** `examples/dog` holds three short left-side walking passes cut from two recordings (owner and
licence declared, consent of the person in frame recorded in `sources.yaml`), the keypoints the detector
returned for them, and since v1.1 the hand measurements of the dog (four limb lengths, shoulder height,
body length, mass). The plan asks for the dog to pass without `--past-gates`. It does not: the run stops at
the first blocking gate it misses (step 2d), so the example is still run past its gates to show what there
is, every miss stays in the report and on the page, and the overall status is `failed_validation`.

| Step | Gate | v1 | v1.1 | Threshold | Blocking | Result |
|---|---|---:|---:|---|---|---|
| 2a | Median keypoint confidence | 0.833 | 0.833 | at least 0.6 | yes | ok |
| 2b | Complete cycles per view (pooled over passes) | 2 | 2 | at least 6 (flagship) | no | **missed** |
| 2c | Reprojection residual (share of body length) | 0.024 | 0.024 | | no | ok |
| 1 | Left/right bone-length symmetry | 0.138 | 0.114 | at most 0.10 | no | **missed** |
| 1 | Scale source | template default | hand-measured lengths of 8 links | | yes | ok |
| 2d | Rigid-skeleton residual (share of body length) | 0.055 | 0.060 | at most 0.05 | yes | **missed** |
| 2d | Foot slip during stance (share of leg length) | 0.140 | 0.00002 | at most 0.03 | no | ok |
| 2d | Contacts consistent with foot height | 0.974 | 1.0 | at least 0.9 | no | ok |
| 3 | Fitted model against step-2 foot paths (share of stride) | 0.105 | 0.090 | at most 0.05 | yes | **missed** |
| 3 | MuJoCo position-control replay | 0.0042 | 0.0009 | at most 0.001 | yes | ok |
| 3 | Joint types unchanged under input noise | | 7 joints change | 0 joints | yes | **missed** |
| 3 | Axes under input noise within their reported spread | | 15.2 | at most 3 | no | **missed** |
| shell | Shell parts that touch over the fitted motion | 6 | 1 | 0 | yes (flagship) | **missed** |
| verify | Bone-length variation over the cycle, worst bone | 0.261 | 0.0 | at most 0.01 | yes | ok |
| verify | Reprojection of the fused cycle | 0.024 | 0.024 | at most 0.03 | no | ok |

What v1.1 changed for the dog: bone lengths are constant, feet no longer slide in stance, the MuJoCo replay
passes, the size comes from hand measurements, and the shell is the designed kit. What it did not change:
the motion still comes from two cycles of one side.

**The measurements against the estimate.** With the scale set by the four limb lengths, the model's
shoulder height is 0.55 m against 0.63 m measured and its body length (shoulder joints to hip joints) is
0.46 m against 0.58 m measured. Either the limbs are reconstructed too long relative to the trunk (the
shoulder and hip are not marked by the detector and are placed by rule), or the hand measurements of the
limbs and of the body do not run between the same points as the model's joints. Both figures are in the
report of the skeleton step.

**Why it misses, in order of weight.**

1. **Two cycles, one side.** `jy-bio clips` was run again on both recordings (148 s in all): every other
   candidate pass is rejected for fewer than two gait cycles in frame or for the legs being hidden. No
   spread across cycles, no bootstrap, and joint types that change under input noise.
2. **Shoulders and hips are not seen.** The detector marks three points per leg; the shoulder and hip are
   placed from the trunk frame, tagged `inferred`.
3. **Depth is a guess.** One view; the out-of-plane part comes from the template. The bake-off
   (`docs/bakeoff.md`) did not give a backbone that qualifies to replace it.

**Needs.** New footage: passes with at least three gait cycles in frame, both sides, the handler not
between the camera and the legs, ideally a second camera. Then `jy-bio clips examples/dog --raw <files>`,
a look at the passes, and a rerun. A word on where the hand measurements were taken (joint to joint, or
along the coat) would settle the size question.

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

