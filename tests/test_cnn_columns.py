"""Per-column CNN scores for the probe-dev column split (design 5.1). Needs torch.

Random-weight models with randomised batch-norm statistics, in ``eval()`` mode,
on the study's 4 s, 64-band mel windows.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from voice_detector.cnn_dataset import MelSpec  # noqa: E402
from voice_detector.cnn_pilot import CompactMelCNN  # noqa: E402
from voice_detector.cnn_scoring import CnnClipScorer  # noqa: E402
from voice_detector.preprocessing import window_spans  # noqa: E402
from voice_detector.silence_probes import ColumnGeometry  # noqa: E402

MEL = MelSpec()
GEOMETRY = ColumnGeometry(MEL.window_samples, MEL.n_fft, MEL.hop_length)


def model(seed: int = 0) -> CompactMelCNN:
    torch.manual_seed(seed)
    net = CompactMelCNN(n_mels=MEL.n_mels, n_frames=MEL.n_frames)
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.normal_()
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.normal_()
    return net.eval()


def scorer(seed: int = 0) -> CnnClipScorer:
    generator = torch.Generator().manual_seed(seed + 1)
    mean = torch.randn(MEL.n_mels, generator=generator)
    std = torch.rand(MEL.n_mels, generator=generator) + 0.5
    return CnnClipScorer(
        model(seed), MEL, mean, std, 0.0, model_version="unit", preprocessing_version="mel-v1"
    )


def wave(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, n).astype(np.float32)


@pytest.mark.parametrize(
    "n",
    [
        MEL.n_fft,
        MEL.window_samples,
        MEL.window_samples + MEL.n_fft - 1,
        MEL.window_samples + MEL.n_fft,
        3 * MEL.window_samples + 5000,
    ],
)
def test_column_means_are_the_window_scores_and_window_scores_are_unchanged(n):
    s = scorer()
    clip = wave(n)
    result = s.score_with_columns(clip)
    assert result.column_scores.shape == (len(result.spans), GEOMETRY.n_columns)
    assert result.spans == window_spans(n, window_samples=MEL.window_samples, n_fft=MEL.n_fft)
    # Window scores from the new path equal the existing path exactly.
    assert np.array_equal(result.window_scores, s.window_scores(clip))
    np.testing.assert_allclose(
        result.column_scores.mean(axis=1), result.window_scores, rtol=1e-5, atol=1e-5
    )
    assert not s._model.training


def test_forward_with_columns_leaves_forward_alone():
    net = model(1)
    x = torch.randn(3, 1, MEL.n_mels, GEOMETRY.n_frames, generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        logits, columns = net.forward_with_columns(x)
        assert torch.equal(logits, net(x))
        torch.testing.assert_close(columns.mean(1), logits, rtol=1e-5, atol=1e-5)
    assert columns.shape == (3, GEOMETRY.n_columns, 2)


def test_eval_mode_matters_so_the_scorer_must_be_in_it():
    """In train mode batch norm uses batch statistics and the identity fails."""

    net = model(3).train()
    x = torch.randn(2, 1, MEL.n_mels, GEOMETRY.n_frames, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        trained, _ = net.forward_with_columns(x)
        net.eval()
        evaluated, _ = net.forward_with_columns(x)
    assert not torch.allclose(trained, evaluated)


@pytest.mark.parametrize("frame", [0, 3, 7, 8, 11, 200, 203, 389, 392, 399, 400])
def test_a_frame_changes_exactly_the_columns_that_read_it(frame):
    net = model(5)
    x = torch.randn(1, 1, MEL.n_mels, GEOMETRY.n_frames, generator=torch.Generator().manual_seed(6))
    y = x.clone()
    y[..., frame] += 10.0 * torch.randn(MEL.n_mels, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        _, before = net.forward_with_columns(x)
        _, after = net.forward_with_columns(y)
    changed = {int(t) for t in torch.nonzero((before != after).any(-1)[0]).flatten()}
    expected = {
        t
        for t in range(GEOMETRY.n_columns)
        if GEOMETRY.frames(t)[0] <= frame <= GEOMETRY.frames(t)[1]
    }
    assert changed == expected
