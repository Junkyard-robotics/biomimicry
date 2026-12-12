# Backbone bake-off

Which method should turn one video of a walking dog into 3D joint motion? Three candidates were scored
against reference motion on three sets. The rule for choosing was fixed before any score was computed.

**Result.** No candidate meets the rule. The pipeline keeps candidate A with link lengths fixed from hand
measurements where they exist, and the choice between A and C is left to a person (see "Decision").

## Candidates

| | Method | Bone lengths |
|---|---|---|
| A | The current pipeline: 2D keypoints from the SuperAnimal-Quadruped detector, lifted frame by frame with the single-view lift of `capture/fusion.py` | free |
| B | MoCapAnything V2 on the clip, with its dog reference skeleton; joint positions as it returns them | free |
| C | B's joint positions pulled towards the 2D keypoints of A in the image plane (weight 0.7, one scale per clip, one shift per frame), smoothed, then fitted by mink inverse kinematics on a skeleton whose link lengths are the clip medians | constant by construction |

Candidate D (a 4D reconstruction route) was not built; it is first in the cut order of the plan.

All three ran on a Mac (MPS for the networks). No rented GPU was used.

## Sets

| Set | What it is | Reference | Clips scored |
|---|---|---|---|
| 3DDogs-Lab | Real dogs on a walkway | Optical motion capture (skin markers) | 6 clips, 4 dogs, 206 frames |
| MV-SyDog | One rendered dog, walk, three of its six cameras | Joint positions of the render | 24 clips (8 sequences), 1200 frames |
| Own synthetic examples | `synth_dog`, `synth_longleg`, side view | The known answer of the example | 2 clips |

3DDogs and MV-SyDog are used under their terms (non-commercial research, no redistribution): no frame,
file or picture made from them is in this repository, only the aggregate scores below
(`docs/rights_register.md`, `jy-bio data leak-check`).

How the 3DDogs clips were chosen: 40 trials were on disk when the scoring ran (the first 13 % of the
archive). A clip is the longest run of frames in which a dog detector sees the whole dog in the colour
camera, at least 16 frames; 8 trials have one. Two of those were left out because the reference lacks the
leg markers on most frames. No clip was removed after its score was seen.

## Scores

For each leg, four points make a chain (for the fore leg: shoulder, elbow, carpus, paw). The score is the
angle at the two middle points, so it does not depend on the frame, the scale or the skeleton of a method.

- **Joint-angle error**: median over frames and joints of the absolute difference with the reference,
  then the median over clips.
- **Movement error**: the same after removing the mean of each angle over the clip. A constant offset, such
  as the one between a skin marker and a joint centre, does not count here.
- **Position error**: mean distance between chain points after the best rigid fit with scale, as a share
  of body length.
- **Bone-length variation**: spread of each segment's length over the clip, as a share of its length.

### 3DDogs-Lab (real dogs)

| Candidate | Clips scored | Joint-angle error | 90th percentile | Movement error | Position error | Bone-length variation | Seconds per frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 6 of 6 | 23.7° | 58.4° | 11.6° | 17.4 % | 18.9 % | 3.19 |
| B | 6 of 6 | 16.0° | 39.8° | 12.2° | 13.4 % | 14.3 % | 0.42 |
| C | 6 of 6 | 16.7° | 47.2° | 8.9° | 14.1 % | 0.0 % | 0.03 (after A and B) |

Against A: B is 32.3 % lower (resampling the clips, 5th to 95th percentile: 17 to 56 %) and better on 5 of
6 clips; C is 29.4 % lower (17 to 45 %) and better on 6 of 6.

### MV-SyDog (rendered dog)

| Candidate | Clips scored | Joint-angle error | 90th percentile | Movement error | Position error | Bone-length variation | Seconds per frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 23 of 24 | 18.6° | 46.6° | 8.1° | 23.8 % | 12.6 % | 2.92 |
| B | 24 of 24 | 12.9° | 30.8° | 8.2° | 25.7 % | 12.5 % | 0.30 |
| C | 24 of 24 | 14.5° | 36.2° | 7.2° | 24.2 % | 0.0 % | 0.03 (after A and B) |

On the 23 clips A also scored: B is 29.2 % lower than A (resampling the clips: 16 to 37 %), C is 19.1 %
lower (11 to 30 %). The 24 clips are eight sequences of one rendered dog seen by three cameras each, 50
frames at 10 frames per second, so they are not independent.

### Own synthetic examples

| Clip | A | B | C |
|---|---:|---:|---:|
| `synth_dog`, joint-angle error | 7.8° | 13.0° | 12.0° |
| `synth_longleg`, joint-angle error | no result | 12.6° | 16.6° |

On `synth_longleg` the detector of A marks too few trunk points on the rendered long-legged body, so A
returns nothing; the pipeline itself reads this example from its own projected keypoints, not from the
detector. On `synth_dog` A is the best: a clean side view is the case the single-view lift was written for.

Timings are medians per frame on the Mac while other jobs were running. A is dominated by the keypoint
detector (about 1 s per frame when the machine is idle). B takes 0.2 to 0.5 s per frame. Cost: none.

## Decision

The rule (set in the plan before scoring): take the candidate with the lowest median joint-angle error on
the real-dog clips, provided its bone lengths vary by less than 5 % and it beats A by at least 30 %. If
none qualifies, keep A with fixed measured bone lengths, report, and leave the decision to a person.

| Candidate | Beats A by 30 % on real dogs | Bone lengths within 5 % | Qualifies |
|---|---|---|---|
| B | yes (32.3 %) | no (14.3 %) | no |
| C | no (29.4 %) | yes (0 %) | no |

So no candidate qualifies, and the rule's fallback applies:

- the pipeline stays on A;
- link lengths that were measured by hand are fixed in the skeleton and set its scale
  (`steps/s1_skeleton.py`, decision 48 in `docs/decisions/auto.md`);
- candidates B and C stay available through `jy-bio bench run`, behind `adapters/mocapanything`.

**What a person should weigh.** C misses the 30 % bar by 0.6 points on six clips; the resampling interval
(17 to 45 %) says six clips cannot tell 29 % from 31 %. C is better than A on every real clip and on the
rendered dog, has constant bone lengths, and has the lowest movement error. Against it: on our own clean
synthetic side view A is better than C (7.8° against 12.0°); C depends on a model whose matting network is
non-commercial and whose reference skeleton cannot be redistributed; and no candidate comes near the 10°
the plan hoped for on real dogs. Scoring the rest of the 3DDogs archive (87 % was not read) would settle
whether C clears the bar.

## Thresholds after the bake-off

The plan sets a joint-angle error below 10° on real dogs and below 7° on synthetic ones, to be fixed once
from these results. They are kept as written, and both are **missed** by every candidate on the reference
sets (best: 16.0° real, 12.9° rendered). Part of the real-dog figure is the offset between skin markers
and joint centres: the movement error, which removes it, is 8.9° for C and 11.6° for A.

## What was not done

- Foot slip and contact timing were not scored on the reference sets (the pipeline reports both for its
  own projects).
- C uses B's joint positions, not B's joint rotations.
- A lifts frame by frame here; in the pipeline it lifts a cycle averaged over several strides, which is
  less noisy. The benchmark clips are too short for that (16 to 49 frames).
- One comparison video per candidate was not rendered for the public repository, because every frame of
  the reference sets is restricted. Angle-curve sheets per clip are in the private data folder.

## Reproduce

```sh
uv run jy-bio data fetch 3ddogs --accept-terms      # to a folder outside the repository
uv run jy-bio data fetch mvsydog --accept-terms
uv run jy-bio bench run --sets 3ddogs,mvsydog,synthetic --out scores.json
```

The detector and MoCapAnything run in their own interpreters (`JY_BIO_DLC_PYTHON`,
`JY_BIO_MOCAPANYTHING`); see `src/biomimicry/adapters/mocapanything/__init__.py`.

## Acknowledgement

- Shooter, Malleson, Hilton. MV-SyDog: A Multi-View 3D Dog Pose Dataset for Advancing 3D Pose Estimation.
  CVMP 2023.
- Shooter, Malleson, Hilton. Benchmarking Monocular 3D Dog Pose Estimation Using In-The-Wild Motion Capture
  Data. CVPR Workshops (CV4Animals) 2024.
- MoCapAnything V2 (Kehong Gong and co-authors), MIT.
