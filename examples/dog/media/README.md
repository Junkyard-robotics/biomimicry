# Dog walking footage

`public/` holds three walking passes cut from two recordings made with a hand-held phone: the dog walks on
a lead past the camera, left side to it. Owner and licence are in `../sources.yaml` and
`../requirements.yaml` (CC BY 4.0). The person in frame owns the footage and agreed to appear; the consent
is recorded with each pass. Anyone else who becomes visible in a future clip must be masked in the
published file.

`sidecars/` holds, for each pass, the frame range in the recording and a box per frame around the dog and
around the person. The person box is blacked out on a private copy before the keypoint detector reads the
clip, and keypoints that fall inside it are dropped: the detector never sees the person.

`../keypoints_in/` holds what the detector returned, so the example runs without it.

## Adding footage

```sh
uv sync --extra clips
uv run --extra clips jy-bio clips examples/dog --raw /path/to/first.mp4 /path/to/second.mp4
```

The command copies the recordings into `raw/` and its cuts into `clips/` (both ignored by git), scores every
candidate pass and reports why each was kept or rejected. A pass goes into `public/` and `sources.yaml` once
it has been looked at. Longer passes (three gait cycles in frame) and the other side are what the example
needs most; see `docs/BLOCKED.md`.

Hand measurements are in `../requirements.yaml` under `known_dimensions` with provenance `measured`:
`upper_arm_length_m`, `forearm_length_m`, `thigh_length_m` and `shank_length_m` fix the lengths of those
links, set the scale of the skeleton and replace the template ratios used to place the shoulder and hip;
`shoulder_height_m` and `body_length_m` are compared with the estimate in the report of the skeleton step.

```sh
uv run jy-bio init build/projects/dog --media examples/dog
uv run jy-bio run build/projects/dog --past-gates
uv run jy-bio view build/projects/dog --check
```
