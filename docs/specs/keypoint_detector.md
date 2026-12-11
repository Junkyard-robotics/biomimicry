# Keypoint detector: the contract a replacement must meet

Status: interface specification. No third-party code was studied to write it; it describes what the
pipeline needs from any detector, and it is the starting point for our own keypoint model.

## Purpose

Given one video of one subject, return the image position of each named body point in every frame, with a
confidence.

## Inputs

- A video file. Constant frame rate. One subject, mostly in frame.
- The detector's own list of point names. The subject config maps them to canonical names
  (`detectors.<detector>.map` in `subjects/<class>.yaml`); points with no mapping are dropped.

## Outputs

- `xy`: array (frames, points, 2), pixels, origin top-left, x right, y down. `NaN` where nothing was found.
- `confidence`: array (frames, points) in [0, 1]. 0 means "not found". A confidence must rank errors: among
  detections of one point, higher confidence must mean smaller expected error.
- `names`, `fps`, `image_size`, and an identifier of the detector and its weights.

## Behaviour required

1. **No identity swaps reported as confident.** Left and right limbs may be confused; when they are, the
   confidence of both must drop. The pipeline down-weights but cannot un-swap.
2. **No invention.** An occluded point is returned with low confidence, not a guess at full confidence.
3. **Determinism.** The same video and weights give the same output. The pipeline caches by the hash of the
   video and the detector identifier.
4. **Device.** Runs on Apple Silicon (MPS or CPU) at a rate that makes a 30 s clip practical.

## Test cases

| Case | Expected |
|---|---|
| Rendered synthetic clip with known projections | Median error under 2 % of body length on visible points |
| Point hidden behind the trunk for half a cycle | Confidence falls below the pipeline's threshold while hidden |
| Mirrored clip | Left and right names swap, positions mirror |
| Same clip twice | Byte-identical output |

## What the pipeline does with the output

Points under the confidence threshold are dropped, short gaps are interpolated, tracks are smoothed with a
short window, and everything downstream is weighted by confidence (see `docs/method.md`).
