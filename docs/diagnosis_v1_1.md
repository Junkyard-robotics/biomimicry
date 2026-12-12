# Why the v1.1 dog looked worse than v1

Seven points were put to the pipeline on 12 December 2026. Each is confirmed or corrected below from the
files of the v1.1 run (commit `a24ca9a`, the dog project of `make e2e`) and of the bake-off. "Sample" means
one of the 64 samples of the mean gait cycle.

| # | Point | Verdict |
|---|---|---|
| 1 | Same footage as v1: 2 cycles, 3 short passes, one side, handler in frame | Confirmed |
| 2 | Errors moved from bones to joints | Confirmed, and one cause was missed: a forearm 30 % too long |
| 3 | Shoulder and hip never detected; front legs worst | Confirmed |
| 4 | Skeleton does not match the dog | Confirmed; the cause is mostly landmark definitions, partly missing segments |
| 5 | Tail, neck fitted and animated; 7 joint types change under noise | Confirmed |
| 6 | MoCapAnything with fixed lengths better on 6 of 6, missed a 30 % bar by 0.6 points | Confirmed |
| 7 | Bone-length and foot-slip gates pass by construction; nobody compared the renders | Confirmed |

## 1. Footage

Confirmed. The v1.1 run used the three passes of 11 December: 61, 67 and 35 frames at 60 fps (1.0, 1.1 and
0.6 s), all `side_left`. The cycle step found one complete cycle in each of the first two and none in the
third ("no periodic motion found in the phase signals"): two pooled cycles, against three asked by default
and six by the flagship setting. A person box is present in every frame of all three passes; the lower half
of the dog is overlapped by it in 0 %, 10 % and 17 % of the frames.

## 2. Errors moved from bones to joints

Confirmed. The points the v1.1 solver was asked to follow (the lifted mean cycle, before any skeleton) change
the distance between neighbouring joints by 9 to 38 % over the cycle: 26 % from knee to hock on the right,
38 % from carpus to paw on the left. In v1 the links simply took those lengths, sample by sample. v1.1 holds
every length constant and pins stance feet with a cost 100 times that of a keypoint, so the same errors can
only go into joint angles: the carpus sweeps 120° (left) and 160° (right), the elbows 80°, with steps of up to
19° between two samples (1/64 of a cycle). The hind joints stay calm: 28 to 57° of range, steps under 6°.

One cause was not on the list. The tape value used for the forearm, 24 cm, is 30 % longer than the same
segment in the standing photo (18.6 cm, joint centre to joint centre) and 35 to 47 % longer than the length
the motion data gave before it was replaced (16.3 and 17.8 cm). A tape from the point of the elbow to the
carpus includes the olecranon; the kinematic link does not. A front leg whose forearm is a third too long
cannot reach the detected carpus and paw without folding at every sample. That alone explains much of the
front-leg movement.

## 3. Shoulder and hip

Confirmed. The detector marks three points per leg (elbow, carpus, paw; stifle, hock, paw). Shoulder and hip
were placed by a rule: a fixed point of a trunk frame that ran from the tail base to the base of the skull,
chosen so that the bone below keeps its length. The base of the skull moves with the head, so that frame is
not rigid with the trunk. The result, per pass: with the shoulder placed this way the upper arm changes
length by 20 to 44 % over a pass (38 %, 44 % on the left side of the first two passes); the thigh by 7 to
10 %. The mean confidence of both shoulder joints is 0.34 and of the hips 0.34, against 0.52 to 0.69 for the
joints below them. Front legs are the worst, as stated.

## 4. Skeleton against the dog

Confirmed, with a correction on the cause.

- **Landmark definitions (main cause).** The template's "shoulder height" was the height of the shoulder
  joint, and its "body length" the distance from the shoulder joints to the hip joints. The tape values are
  ground to withers and chest to rump. In the standing photo the shoulder joint is 42 cm above the ground
  and the withers 59 cm; shoulder joints to hip joints is 58 cm and chest to rump 68 cm. The 55 against 63 cm
  and 46 against 58 cm of the v1.1 report compared different things.
- **Missing segments.** The shoulder blade (withers to shoulder joint, 18 cm in the photo) and the pelvis
  were missing, so nothing tied the shoulder and hip joints to the back. The lower leg segments were not
  missing: carpus to paw and hock to paw were already links of the template.
- **Tape values of the limb segments.** Upper arm 19 cm against 16 in the photo, forearm 24 against 18.6,
  thigh 21 against 18, shank 18 against 23: all four differ by more than 10 % (see point 2 for the forearm).

## 5. Poorly observed joints

Confirmed. Neck, head and tail were fitted and animated with mean confidences of 0.39 and 0.13 (tail) and
ranges of 67° and 63°. The type-stability gate failed on 7 joints: in 20 runs with the input perturbed by its
own noise, the selection rule gave another type for neck, head, tail, the left elbow and carpus, and two
more. With two pooled cycles the bootstrap that may replace an anatomical prior was skipped (it needs three),
but the stability test still applied the rule to the perturbed runs.

## 6. Bake-off

Confirmed. On the six real-dog clips MoCapAnything followed by a fixed-length fit (candidate C) had a median
joint-angle error of 16.7° against 23.7° for the current method, 29.4 % lower, better on 6 of 6 clips, and
the lowest movement error (8.9° against 11.6°). The rule written before the scores asked for 30 %. The bar
was arbitrary, and six clips cannot tell 29.4 from 30: resampling the clips gives 17 to 45 %.

## 7. Gates that no longer measure, and nobody looked

Confirmed. With a rigid skeleton "bone-length variation" is zero by construction, and with stance feet pinned
at cost 100 "foot slip" is 2e-05 by construction. Both gates read "ok" on a walk that was visibly worse. The
errors were in the rigid-skeleton residual (6.0 % of body length, threshold 5 %, a miss that was reported)
and in the joint angles, which no gate reads. No render of the walk was compared with the previous version or
with the clip before the page went out.

## What changes

| Point | Change | Where |
|---|---|---|
| 1 | New footage processed; see `examples/dog/media/clips_report.md` for what it yields | `jy-bio clips` |
| 2 | Stance feet pinned only where the contact is sure; a smoothness term; residual per keypoint and in the image reported | motion step |
| 3, 4 | Withers, shoulder blade and pelvis in the template; shoulder and hip are fixed points of a trunk frame that runs along the back; skeleton built from the standing photo; a blocking gate compares the standing skeleton with the photo | template, keypoint and skeleton steps |
| 5 | Neck, head, tail and low-confidence links are held in the standing pose and drawn ghosted; joint types are the priors until six pooled cycles | motion and kinematics steps, showcase |
| 6 | The 30 % bar is withdrawn; both methods are rendered and compared by eye and by reprojection | `docs/ab_dog.md` |
| 7 | Renders from the side, front and top are compared with the previous version and the clip before any page is published | `docs/method.md`, section 11; `jy-bio look` |
