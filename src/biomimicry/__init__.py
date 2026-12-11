"""Junkyard Biomimicry: from videos of a moving subject to a kinematic model."""

import os

# Same inputs must give the same bytes (V7). Threaded linear algebra may add numbers in a different
# order from one run to the next, which changes the last digits; the arrays here are small, so one
# thread costs nothing. Set before numpy loads; a value chosen by the user is left alone.
for _name in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

__version__ = "1.0.0.dev0"
