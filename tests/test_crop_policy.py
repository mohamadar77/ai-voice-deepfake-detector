"""The training-crop policy ``crop-v2`` (#162). No PyTorch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from voice_detector import crop_policy
from voice_detector.augmentation import derive_clip_seed
from voice_detector.crop_policy import CROP_POLICY_VERSION, crop_rng, crop_seed

CLIP = "LA_T_0000001"
LENGTH, WINDOW = 160_000, 64_000
CLIPS = [f"LA_T_{i:07d}" for i in range(200)]


def start(run_seed: int, clip_id: str, epoch: int, *, length: int = LENGTH) -> int:
    """Where a clip of ``length`` samples is cut: the first draw, as ``_random_crop`` makes it."""

    return int(crop_rng(run_seed, clip_id, epoch).integers(0, length - WINDOW + 1))


@pytest.mark.parametrize(
    ("run_seed", "epoch", "seed"),
    [
        (20261004, 0, 14779944412233113500),
        (20261004, 1, 13221070401294765758),
        (20261004, 2, 17340651624624913885),
        (20261005, 0, 1000062209168836542),
        (20261005, 1, 15032707857065417240),
        (20261005, 2, 2051871629959918938),
    ],
)
def test_the_seed_of_a_crop_is_fixed(run_seed: int, epoch: int, seed: int) -> None:
    assert crop_seed(run_seed, CLIP, epoch) == seed
    assert crop_seed(run_seed, CLIP, epoch) == derive_clip_seed(f"crop|{CLIP}|{epoch}", run_seed)


@pytest.mark.parametrize(
    ("run_seed", "starts"),
    [(20261004, [3530, 88671, 46482]), (20261005, [21484, 78535, 9592])],
)
def test_the_start_positions_are_fixed(run_seed: int, starts: list[int]) -> None:
    # These follow the locked numpy's stream. If a numpy upgrade changes them, that is a
    # reproducibility event to record, not only a test to update.
    assert [start(run_seed, CLIP, epoch) for epoch in range(3)] == starts


def test_the_same_arguments_give_the_same_start() -> None:
    assert len({start(20261004, CLIP, 4) for _ in range(5)}) == 1


def test_every_clip_moves_between_epochs() -> None:
    for clip_id in CLIPS[:50]:
        assert len({start(20261004, clip_id, epoch) for epoch in range(10)}) > 1, clip_id


def test_neighbouring_run_seeds_do_not_share_a_shifted_stream() -> None:
    first = [start(20261004, clip_id, 0) for clip_id in CLIPS]
    second = [start(20261005, clip_id, 0) for clip_id in CLIPS]
    assert sum(a == b for a, b in zip(first[1:], second[:-1], strict=True)) <= 2
    assert sum(a == b for a, b in zip(first, second, strict=True)) <= 2


def test_the_starts_cover_the_whole_clip() -> None:
    last = LENGTH - WINDOW
    starts = [start(20261004, f"clip{i}", i % 7) for i in range(4000)]
    assert min(starts) >= 0 and max(starts) <= last
    assert 0.47 <= np.mean(starts) / last <= 0.53


def test_the_order_of_the_clips_does_not_matter() -> None:
    forward = {clip_id: start(20261004, clip_id, 1) for clip_id in CLIPS}
    backward = {clip_id: start(20261004, clip_id, 1) for clip_id in reversed(CLIPS)}
    assert forward == backward


def test_the_policy_loads_without_torch_or_other_package_code() -> None:
    package_parent = str(Path(crop_policy.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {package_parent!r})\n"
        "import voice_detector.crop_policy\n"
        "allowed = {'voice_detector', 'voice_detector.crop_policy'}\n"
        "print(','.join(sorted(m for m in sys.modules\n"
        "    if m == 'torch' or (m.split('.')[0] == 'voice_detector' and m not in allowed))))\n"
    )
    loaded = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert loaded.stdout.strip() == ""


def test_the_policy_has_its_version() -> None:
    assert CROP_POLICY_VERSION == "crop-v2"
