# Detected keypoints of the dog passes

One file per pass: the points returned by DeepLabCut 3 with the SuperAnimal-Quadruped model, run on a copy
of the clip in which the person box is blacked out. The model weights are research-only, so every report
built from these files lists `superanimal_quadruped` under research-only components.

They are kept here so that the example runs without the detector installed. To recompute them, delete this
folder, set `JY_BIO_DLC_PYTHON` to an interpreter with DeepLabCut 3 and run the example.

Arrays: `xy` (frames, points, 2) in pixels of the upright clip, `confidence` (frames, points), `names` (the
detector's own point names), `detector`, `canonical` (false: the names are mapped by the subject config).
