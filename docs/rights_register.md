# Rights register

Four things are tracked for every third-party component: the licence of its code, the licence of its
weights, the terms of the data it was trained on, and known patents. Writing our own code addresses only
the first. Research-only components are used for now, flagged in every report, and are replaced before any
commercial use. This file is not legal advice; a legal review of it comes before any commercial release.

## Protocol

1. **Study.** Read the paper, the documentation and the code; run it; trace inputs, outputs and failure
   cases. Study notes are kept privately and never enter this repository.
2. **Specification.** Write `docs/specs/<component>.md` in our own words: purpose, inputs and outputs, the
   algorithm as mathematics and pseudocode, data needs, test cases. No code and no text from the source.
3. **Implementation.** A separate session implements from the specification only, without the studied
   repository at hand. Our own architecture, names and structure.
4. **Checks.** Behavioural tests from the specification; a token-level similarity scan of our code against
   the studied repository, with any flagged passage rewritten; an entry below.
5. **Weights are separate from code.** A rebuilt model is trained by us on data we may use (own footage,
   synthetic renders, permissively licensed sets). Until then the original weights stay flagged
   `research_only`.

Methods and ideas are free to reuse; code expression is not. A legal review of this register comes before
any commercial switch.

## Register

| Component | Code | Weights | Training data | Status now | Before commercial use |
|---|---|---|---|---|---|
| DeepLabCut 3, SuperAnimal-Quadruped | LGPL-3.0 | Research-only | Not reviewed | Used behind an adapter, flagged; independent evidence for contacts and reprojection, and the baseline | Own keypoint model trained on data we may use |
| MoCapAnything V2 | MIT | MIT (as stated by the authors) | Truebones Zoo (bought by the authors, under its own terms, no redistribution) and an object set | Candidate backbone behind an adapter, in its own interpreter | Confirm with the authors that weights trained on Truebones data may be used commercially |
| Reference skeletons shipped with the MoCapAnything demo data | - | - | Derived from Truebones Zoo, under its terms | Used locally as the reference input; never copied here | Own reference rig, or a licence |
| RMBG-1.4 (background removal inside MoCapAnything) | Under BRIA's terms | Non-commercial | - | Used by the backbone on every frame, so every run of the backbone is flagged research-only | Replace with a permissive segmenter (the backbone accepts any mask) |
| DINOv2 large (image features inside MoCapAnything) | Apache-2.0 | Apache-2.0 | Not reviewed | Used with the backbone, downloaded by the user | None expected |
| mink, MuJoCo, OpenCV, SciPy, NumPy, Pinocchio | Permissive (see `docs/licences.md`) | - | - | Used | None expected |
| Teardown | MIT | - | - | Conventions reused with attribution | None expected |
| MV-SyDog, 3DDogs | - | - | Non-commercial research, no redistribution, acknowledgement | Private scoring only; aggregate scores published | Remove from the workflow or obtain a licence; build an own benchmark from own footage |
| 3D-Fauna / MagicPony weights | - | Licence not stated | - | Not used | Ask the authors |
| UniRig weights | - | Licence not stated | - | Not used | Ask the authors |
| BANMo | CC-BY-NC, archived | - | - | Not used; study only | - |
| AI video generator outputs | - | - | Terms of the generating tool | Accepted as input media, recorded in `sources.yaml` | Replace with filmed multi-view |

**Patents.** None searched. A patent notice found in a studied paper or repository is recorded here; none
has been found so far. A patent review is part of the legal check before commercial use.

**Restricted data.** Files of MV-SyDog and 3DDogs, and anything made from them (clips, keypoints, model
outputs, comparison videos), stay in a folder outside every repository. Only aggregate scores appear here,
in `docs/bakeoff.md` and `docs/benchmark.md`, with the acknowledgement each set asks for. `jy-bio data
leak-check` (also in CI) fails when a file of this repository matches the hash of a restricted file.

## Written by Junkyard from the start


Nothing to rebuild: cycle extraction and phase alignment, camera estimation and triangulation, template
scaling, link frames, joint-model fitting and selection, inverse kinematics, ambiguity analysis, the MJCF,
URDF, BVH and GLB writers, the synthetic renderer, the project runner, the concept shell and the viewer.
No third-party repository was studied to write them, so there is nothing for a similarity scan to compare
against yet (V8); the scan becomes part of the checks with the first rebuilt component.
