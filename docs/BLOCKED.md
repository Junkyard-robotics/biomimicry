# Blocked

What could not be done without a human, and what was done instead. Everything not listed here was built.

## 1. The dog example has no publishable media

**State:** raw footage of the dog arrived on the working machine while this version was being finished. It
shows people, its owner and licence are not declared yet, and it is being prepared separately (steady
passes cut out, people masked). None of it is in this repository, and none of that preparation is part of
this version.

**Needs:** the prepared clips with owner and licence declared in `sources.yaml`, the hand measurements in
`requirements.yaml`, and extra views if any (with tool, version, terms and prompt when AI-generated).
Instructions: `examples/dog/media/README.md`.

**Effect:** `examples/dog` runs and ends with status `missing_data` at step 0. No dog result exists: no
kinematic graph, no showcase page, and the gates that apply only to real footage (scale against the hand
measurement, reprojection on filmed views) have not been exercised on real data. The site index shows the
example as waiting for media.

**Not affected:** both synthetic examples in all three capture modes, the viewer, the tests.

**When the clips are ready:** fill `sources.yaml` and `requirements.yaml`, set `JY_BIO_DLC_PYTHON` to an
interpreter with DeepLabCut 3 (the smoke test passed on this machine, see `docs/decisions/auto.md`), then
`make e2e`. Expect to look at the contact sheet first: real detections on a real dog have not been through
this pipeline yet.

## 2. The detector has not been tried on a real animal

**Needs:** any real clip. **Effect:** the mapping from the detector's point names to ours
(`detectors.superanimal_quadruped.map` in `subjects/quadruped.yaml`) has been checked against the names the
detector really returns (all 17 mapped names exist among its 39), but not against anatomy on a real animal:
whether its "thigh" point sits where our hip joint centre is, for example, can only be judged on footage.
