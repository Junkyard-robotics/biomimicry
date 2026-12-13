# Dog: current method (A) against MoCapAnything with fixed bone lengths (B)

12 December 2026. Both runs use the one walking pass of the new recording (71 frames, 1.18 s, right side to
the camera, one complete gait cycle), the skeleton built from the standing photo, the same softened fit
(stance pinned only where contact confidence is at least 0.5, smoothness cost 0.05) and neck, head and tail
held as not observed. B replaces the lifted cycle with MoCapAnything's 3D output (19 s on the Mac, MPS),
pulled 0.7 of the way toward the detected 2D keypoints. All values are estimated, fitted or computed.

Renders: `docs/review/look/dog_A_B_v11.mp4` (source clip, then A, B and the v1.1 published walk from the
side, front and top; normal speed, then four times slower) and `docs/review/look/dog_A_B_v11.jpg` (eight
phases of the cycle). Made with `jy-bio look`.

## Numbers

| | A | B | Threshold | Blocking |
|---|---:|---:|---|---|
| Reprojection of the fitted model onto the detected keypoints (share of body length) | **0.051** | 0.069 | lower is better | |
| The same after removing each keypoint's constant offset | **0.045** | 0.052 | | |
| Rigid-skeleton residual (share of body length) | 0.044 | 0.046 | at most 0.05 | yes |
| Fitted model against step-2 foot paths (share of stride) | 0.057 **missed** | 0.039 | at most 0.05 | yes |
| Foot slip in stance, worst foot (share of leg length) | 0.155 **missed** | 0.132 **missed** | at most 0.03 | no |
| Stance samples pinned | 88 % | 94 % | | |
| Contacts consistent with foot height | 0.98 | 1.0 | at least 0.9 | no |
| MuJoCo position-control replay | 0.0006 | 0.0005 | at most 0.001 | yes |
| Axes under input noise over reported spread | 22.6 **missed** | 15.2 **missed** | at most 3 | no |
| Complete cycles | 1 **missed** | 1 **missed** | at least 6 | no |

Foot slip is no longer zero by construction: the right fore paw is pinned only where its contact is
confident, and where it is not, the slide of the data shows.

## What the renders show

Looked at the eight-phase sheet and at frames of the film, against the clip.

- **Side.** A and B both read as a walk: trunk level, legs under the body, diagonal pairs alternating as in
  the clip, the hind leg keeps its zigzag (stifle forward, hock back), no joint snaps between neighbouring
  phases. They are hard to tell apart. In B two paws dip under the ground line in mid-cycle; in A they do
  not.
- **Front.** A: the legs stay in two parallel planes, close together, slightly tilted as a whole. That is
  the template's guess for depth, drawn honestly: nothing moves sideways because nothing was seen. B: the
  body leans to one side and the legs fan out and back over the cycle.
- **Top.** A: the trunk stays on the line of travel; the near-side legs sit about 10 cm outside the trunk
  and the far-side legs under it, which is a constant offset of the one-view lift, not motion. B: the
  trunk swings by roughly 20 degrees about the vertical over the cycle and returns. The clip shows a dog
  walking straight, so this swing is not in the footage.
- **Against v1.1 published.** In v1.1 the head and tail float detached and move, the legs cross in the
  front view and the top view has no readable body. A and B are both clearly better in all three views.

## Recommendation

> Owner's verdict, 13 December 2026: A is the best; B is second and does not keep good contact with the
> ground; v1.1 is wrong. A is kept.

**Keep A. B is not adopted.** The rule is: adopt B if it looks at least as good as A and its reprojection
onto the detected keypoints is not worse. B's reprojection is worse (0.069 against 0.051) and it looks
worse from the front and from the top (a heading swing the clip does not show).

What speaks for B, so that the owner can overrule: it passes every blocking gate where A misses one
(foot paths, 0.057 against 0.05), and from the side it is as good. That is the case the new rule was
written for: the gates prefer B and the eyes prefer A. With one cycle of one side neither result is
strong; the comparison should be repeated on footage that has several cycles.

B stays available as `fusion.backbone: mocapanything`, flagged research-only: MoCapAnything is
non-commercial and its dog reference skeleton cannot be redistributed. Nothing of it is in this
repository.

## Shoulder and hip: remaining uncertainty

The detector marks neither joint. They are now fixed points of the trunk frame (tail base to withers),
taken from the standing photo, with the shoulder blade and pelvis as rigid bars. What remains:

- **Photo placement.** Hip joint and stifle are the least certain landmarks, about 3 cm each; the shoulder
  joint about 2 cm.
- **Rigid shoulder blade.** With the joints fixed to the trunk, the apparent length of the bone below
  still changes over the pass: upper arm by 12 % (right) and 19 % (left), thigh by 14 % (left) and 22 %
  (right). In v1.1, where the joints were fitted, the figures were 20 to 44 % for the upper arm and 7 to
  10 % for the thigh. The front is better, the hind is worse. Part of what remains is real: a dog's
  shoulder blade slides on the rib cage, and the model has no joint for it.
- **In the fit**, the residual at the shoulders is 3.0 and 3.7 cm, at the hips 2.2 and 2.6 cm, against
  0.6 to 3.5 cm at the marked points.
