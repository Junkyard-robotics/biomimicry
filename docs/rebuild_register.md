# Rebuild register

Junkyard uses a few research-only components for now and will replace each with its own
implementation before any commercial use.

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

| Component | Role | Status in v1 | Constraint | Rebuild plan |
|---|---|---|---|---|
| DeepLabCut SuperAnimal-Quadruped weights | 2D keypoints | Optional adapter (default detector for real video); runs in its own interpreter | Weights research-only; code LGPL-3.0 | Own keypoint model, trained on own footage, synthetic renders and permissive images |
| BRIA RMBG-1.4 (inside MoCapAnything) | Background removal | Not used | Weights non-commercial | Use a permissive segmenter when that adapter is added |
| MoCapAnything | Monocular 3D rotations | Not used (roadmap) | Code and V2 weights MIT; training data purchased | Adapter first, own variant if needed |
| 3D-Fauna / MagicPony weights | Single-image mesh | Not used (roadmap) | Weights licence not stated | Ask the authors; else own reconstruction or the template route |
| UniRig weights | Rig for non-template subjects | Not used (roadmap) | Weights licence not stated | Ask the authors; else own skeleton fitting |
| BANMo | 4D reconstruction | Not used | CC-BY-NC, archived | Study only |
| AI video generator outputs | Extra views of a subject | Accepted as input media | Terms of the generating tool | Tool and terms recorded in `sources.yaml`; replaced by filmed multi-view when available |

## Written by Junkyard from the start

Nothing to rebuild: cycle extraction and phase alignment, camera estimation and triangulation, template
scaling, link frames, joint-model fitting and selection, inverse kinematics, ambiguity analysis, the MJCF,
URDF, BVH and GLB writers, the synthetic renderer, the project runner, the concept shell and the viewer.
No third-party repository was studied to write them, so there is nothing for a similarity scan to compare
against yet (V8); the scan becomes part of the checks with the first rebuilt component.
