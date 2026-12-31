"""Training-crop policy ``crop-v2`` (#162).

``crop-v1`` (every run up to Phase 1) seeded the crop with ``default_rng(run_seed + idx)``,
``idx`` being the clip's place in the training list. It never changed between epochs, and
run seeds that differ by one shared a stream shifted by one clip.

``crop-v2`` seeds it from the run seed, the clip ID and the epoch (counted from 0, as in
``train_cnn``): the first 16 hex digits of ``sha256(f"{run_seed}|crop|{clip_id}|{epoch}")``.
Imports only the standard library and numpy, so serving and the tests can load it.
"""

from __future__ import annotations

import hashlib

import numpy as np

CROP_POLICY_VERSION = "crop-v2"
# A finished training window that augmentation shortened by up to one 20 ms frame is
# padded back; a larger loss is refused.
MAX_WINDOW_SHORTFALL = 320


def crop_seed(run_seed: int, clip_id: str, epoch: int) -> int:
    """The seed of one clip's crop in one epoch. Same construction as ``derive_clip_seed``."""

    digest = hashlib.sha256(f"{run_seed}|crop|{clip_id}|{epoch}".encode()).hexdigest()
    return int(digest[:16], 16)


def crop_rng(run_seed: int, clip_id: str, epoch: int) -> np.random.Generator:
    """A fresh generator for one clip in one epoch. Its first draw is the crop start."""

    return np.random.default_rng(crop_seed(run_seed, clip_id, epoch))
