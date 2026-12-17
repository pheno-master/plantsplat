"""
split.py - Which photos are held out for testing.

PIPELINE ROLE
-------------
dataset.py calls `split_test_names(names, test_every)` once. The names it
returns are never trained on; main.py measures PSNR / SSIM on them.

WHY BY FRAME NUMBER
-------------------
If the split used each photo's position in the list, a photo that COLMAP fails
to register would shift every later position, and two runs on the same scan
(e.g. COLMAP poses vs. robot poses) would be tested on different photos. Their
scores could then not be compared. So when every file name is a frame number
(000000.png, 000001.png, ...), the frame number decides: frames 0, 8, 16, ...
are test frames, whatever else COLMAP dropped. Other names fall back to the
position in the sorted list.
"""

from __future__ import annotations

import os


def frame_number(name: str) -> int | None:
    """000012.png -> 12; None if the file name (without extension) is not a number."""
    stem = os.path.splitext(os.path.basename(name))[0]
    return int(stem) if stem.isdigit() else None


def split_test_names(names: list[str], test_every: int) -> set[str]:
    """Names of the test photos: every `test_every`-th frame (0 disables the split)."""
    if test_every <= 0 or len(names) <= test_every:
        return set()

    numbers = [frame_number(n) for n in names]
    if all(n is not None for n in numbers):
        return {name for name, number in zip(names, numbers) if number % test_every == 0}

    return {name for i, name in enumerate(sorted(names)) if i % test_every == 0}
