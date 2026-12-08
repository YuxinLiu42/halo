"""Voice turns cut from the input track alone (J8): no spec, no segment list.

J7c takes where a line starts and ends from the spec (one segment, one clip). A system that only hears has to cut the
track itself. Here a turn is a stretch of frames (80 ms) at or above ON_DB, ended by HANG quiet frames; a stretch
shorter than MIN frames is dropped. The cut is causal: at frame f only frames up to f are read, and a turn's end is
known HANG frames after its last loud frame.

This is a level detector, not a speech detector: it fits tracks that are silent between lines (this benchmark's are:
99% of the frames outside a line are below -88 dB, and lines are 0.48 s or more apart in 99% of cases). A sound is a
turn too; telling it from a voice is the caller's job. A room with noise or a television that never stops needs a
trained detector in its place.
"""

import numpy as np

FRAME_S = 0.08
ON_DB = -45.0  # lines peak at -16 dB (far talk at gain 0.3: -25 dB); the tracks' floor is digital silence
HANG = 5  # frames of quiet that end a turn (0.40 s): on 470 development runs 1,158 of 1,193 lines are one turn each (sounds with pauses split)
MIN = 2  # frames; a shorter burst is not a turn


def levels(pcm: np.ndarray, rate: int) -> np.ndarray:
    """dB of each whole 80 ms frame of a mono track."""
    hop = int(rate * FRAME_S)
    n = len(pcm) // hop
    return 20 * np.log10(np.sqrt((pcm[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)) + 1e-9)


def turns(db: np.ndarray, upto: int | None = None, on_db: float = ON_DB, hang: int = HANG) -> list[tuple[int, int | None]]:
    """(first frame, frame after the last loud frame) of every turn heard by frame `upto` (default: the whole track).

    A turn whose end is not known yet at `upto` (fewer than `hang` quiet frames after it) has end None.
    """
    n = len(db) if upto is None else min(upto, len(db))
    out: list[tuple[int, int | None]] = []
    start, last = None, None
    for f in range(n):
        if db[f] >= on_db:
            if start is None:
                start = f
            last = f
        elif start is not None and f - last >= hang:
            if last + 1 - start >= MIN:
                out.append((start, last + 1))
            start = None
    if start is not None:
        out.append((start, None))
    return out
