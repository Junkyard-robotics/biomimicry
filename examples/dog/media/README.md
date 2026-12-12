# Dog walking footage

`public/` holds the walking passes cut from a recording made on 12 December 2026 with a phone standing on
the floor: the dog crosses the frame side-on, in both directions. Owner and licence are in
`../sources.yaml` and `../requirements.yaml` (CC BY 4.0). The owner appears at the edge of some frames and
agreed to be shown, so the clips are published as filmed; the consent is recorded with each pass. Anyone
else who becomes visible in a future clip must be masked in the published file.

`sidecars/` holds, for each pass, the frame range in the recording, a box per frame around the dog and
around the person, flags and scores. The person box is blacked out on a private copy before the keypoint
detector reads the clip: the detector never sees the person.

`clips_report.md` lists every candidate pass with the reason it was kept or rejected, and
`contact_sheets/` shows each kept pass.

`../keypoints_in/` holds what the detector returned, so the example runs without it.
`../measurement/` holds the landmarks marked on the standing photo and the annotated copy.

## What this footage can and cannot give

The camera stood about two body lengths from the path, so the dog is fully in frame for 0.5 to 1.4 s per
crossing. One crossing holds a complete walking cycle; the others are shorter than a stride and are
reported, not used. The example therefore runs on one cycle of one side and stays "work in progress".

Footage that would pass: camera 4 to 5 m from a straight path of 6 m or more, at the height of the dog's
back, the dog walking at a steady pace across the whole frame, three passes in each direction, nobody
between the camera and the legs.

## Adding footage

```sh
uv sync --extra clips
uv run --extra clips jy-bio clips examples/dog --raw /path/to/recording.mp4
```

The command copies the recordings into `raw/` and its private cuts into `clips/` (both ignored by git),
scores every candidate pass and writes the report.
