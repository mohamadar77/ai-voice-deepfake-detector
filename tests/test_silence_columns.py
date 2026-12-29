"""The column split of probe-dev (design 5.1): edge-column masks, edge shares and
the edges-left-out score. Torch-free; the model side is in test_cnn_columns.py."""

from __future__ import annotations

import numpy as np
import pytest

from voice_detector import silence_probes as sp
from voice_detector.preprocessing import window_spans

PROBES_GEOMETRY = sp.ColumnGeometry(window_samples=64000, n_fft=400, hop_length=160)
SMALL = sp.ColumnGeometry(window_samples=1600, n_fft=40, hop_length=16)


def brute_mask(n_samples, core, geometry):
    """Every window position mapped to its clip sample, one by one."""

    spans = window_spans(n_samples, window_samples=geometry.window_samples, n_fft=geometry.n_fft)
    a, b = core
    mask = np.zeros((len(spans), geometry.n_columns), dtype=bool)
    shares = []
    for w, (start, stop) in enumerate(spans):
        length = stop - start
        positions = np.arange(geometry.window_samples)
        clip = start + (positions if length >= geometry.window_samples else positions % length)
        edge = (clip < a) | (clip >= b)
        shares.append(edge.mean())
        for t in range(geometry.n_columns):
            lo, hi = geometry.frames(t)
            first = max(0, geometry.hop_length * lo - geometry.n_fft // 2)
            last = min(geometry.window_samples, geometry.hop_length * hi + geometry.n_fft // 2)
            mask[w, t] = edge[first:last].any()
    return spans, mask, shares


def test_the_geometry_of_a_4_s_window():
    assert PROBES_GEOMETRY.n_frames == 401
    assert PROBES_GEOMETRY.n_columns == 100
    assert PROBES_GEOMETRY.frames(0) == (0, 10)
    assert PROBES_GEOMETRY.frames(50) == (193, 210)
    assert PROBES_GEOMETRY.frames(99) == (389, 400)
    assert PROBES_GEOMETRY.samples(0) == (0, 1800)
    assert PROBES_GEOMETRY.samples(99) == (62040, 64000)
    assert (
        sp.ColumnGeometry.from_mel(
            {"window_seconds": 4.0, "sample_rate_hz": 16000, "n_fft": 400, "hop_length": 160}
        )
        == PROBES_GEOMETRY
    )


@pytest.mark.parametrize(
    "n_samples",
    [40, 41, 700, 1599, 1600, 1601, 1639, 1640, 1641, 2000, 3200, 3239, 3240, 5000],
)
def test_masks_and_shares_equal_a_sample_by_sample_mapping(n_samples):
    rng = np.random.default_rng(n_samples)
    cores = [(0, n_samples)] + [
        tuple(sorted(rng.choice(n_samples + 1, size=2, replace=False))) for _ in range(6)
    ]
    for core in cores:
        spans, mask, shares = brute_mask(n_samples, core, SMALL)
        assert np.array_equal(sp.edge_column_mask(spans, core, SMALL), mask), core
        assert np.allclose(sp.window_edge_shares(spans, core, SMALL.window_samples), shares)


def test_a_tiled_window_reads_its_wrapped_start():
    """A 1,000-sample clip tiled to 1,600: the core's start shows in later columns too."""

    spans = ((0, 1000),)
    mask = sp.edge_column_mask(spans, (100, 1000), SMALL)
    _, brute, _ = brute_mask(1000, (100, 1000), SMALL)
    assert np.array_equal(mask, brute)
    # The wrap at position 1000 reads samples 0..99 again: some column past it is an edge.
    wrap_column = 1000 // (4 * SMALL.hop_length)
    assert mask[0, 0] and mask[0, wrap_column]


def test_a_folded_tail_is_not_read():
    """window_spans folds a sub-frame tail into the last window; repeat_pad drops it."""

    n = 1600 + 30
    spans = window_spans(n, window_samples=1600, n_fft=40)
    assert spans == ((0, 1630),)
    mask = sp.edge_column_mask(spans, (0, 1600), SMALL)
    assert not mask.any()


def test_a_clip_without_edges_keeps_its_natural_score():
    window_scores = np.array([0.3, -1.2])
    columns = np.array([[0.1, 0.5, 0.2], [-1.0, -1.5, -1.1]])
    result = sp.edges_left_out(window_scores, columns, np.zeros((2, 3), dtype=bool))
    assert result.score == pytest.approx(np.mean(window_scores), abs=0)
    assert result.n_windows_dropped == 0


def test_edge_columns_are_left_out_and_empty_windows_dropped():
    window_scores = np.array([0.3, -1.2, 9.0])
    columns = np.array([[1.0, 2.0, 6.0], [-1.0, -1.5, -1.1], [9.0, 9.0, 9.0]])
    mask = np.array([[False, False, True], [False, False, False], [True, True, True]])
    result = sp.edges_left_out(window_scores, columns, mask)
    assert result.score == pytest.approx((1.5 + -1.2) / 2)  # not / 3
    assert result.n_windows_dropped == 1
    none = sp.edges_left_out(window_scores[:1], columns[:1], np.ones((1, 3), dtype=bool))
    assert none.score is None and none.n_windows_dropped == 1


def test_the_silent_last_window_rule():
    settings = sp.load_probe_settings(sp_path(), sample_rate_hz=16000)
    assert sp.is_silent_last_window([0.2, 0.9], settings)
    assert not sp.is_silent_last_window([0.2, 0.89], settings)
    assert not sp.is_silent_last_window([0.95], settings)  # one window is never "last"


def sp_path():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "configs" / "silence" / "probes.yaml"


def test_the_frozen_core_is_the_silence_trim_cut():
    from voice_detector.augmentation import silence_trim

    rng = np.random.default_rng(1)
    wave = rng.normal(0, 1e-3, 32000).astype(np.float32)
    wave[8000:20000] += 0.3 * np.sin(np.arange(12000) / 5).astype(np.float32)
    rule = {"top_db": 30.0, "min_duration_seconds": 0.3}
    (a, b), kept = sp.frozen_core(wave, rule, sample_rate_hz=16000)
    frozen = silence_trim(wave, sample_rate=16000, top_db=30.0, min_duration_seconds=0.3)
    assert not kept and np.array_equal(wave[a:b], frozen.waveform)
    short = wave[8000:9000].copy()
    core, kept = sp.frozen_core(short, rule, sample_rate_hz=16000)
    assert kept and core == (0, short.size)
