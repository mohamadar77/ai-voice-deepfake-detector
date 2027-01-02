"""Tests for the CNN clip scorer used by eval-score (#35).

Uses tiny random-weight bundles built with the production ``save_cnn_bundle``;
no datasets and no trained checkpoints. Requires torch and torchaudio.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
sf = pytest.importorskip("soundfile")

from voice_detector.cnn_dataset import (  # noqa: E402
    EvalWindowDataset,
    MelSpec,
    repeat_pad,
    segment_to_spectrogram,
)
from voice_detector.cnn_pilot import CompactMelCNN  # noqa: E402
from voice_detector.cnn_scoring import (  # noqa: E402
    CNN_SCHEMA_VERSION,
    CnnBundleError,
    load_cnn_scorer,
)
from voice_detector.cnn_train import (  # noqa: E402
    CNN_STUDY_VERSION,
    _score_eval_dataset,
    save_cnn_bundle,
)
from voice_detector.evaluation import hash_directory  # noqa: E402
from voice_detector.metrics import METRICS_VERSION  # noqa: E402
from voice_detector.preprocessing import AudioConfig, load_waveform, window_spans  # noqa: E402
from voice_detector.scoring import (  # noqa: E402
    CNN_AGGREGATION_RULE,
    DECISION_RULE,
    SCORE_DIRECTION,
)

_MEL = MelSpec(n_mels=16, window_seconds=1.0)
_WINDOW = _MEL.window_samples
_THRESHOLD = 0.125


def _make_model(seed: int = 0) -> CompactMelCNN:
    torch.manual_seed(seed)
    model = CompactMelCNN(n_mels=_MEL.n_mels, n_frames=_MEL.n_frames)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.normal_()
            module.running_var.uniform_(0.5, 2.0)
    return model.eval()


def _run_record(model: CompactMelCNN, mean: torch.Tensor, std: torch.Tensor) -> dict[str, Any]:
    return {
        "schema_version": CNN_STUDY_VERSION,
        "run_label": "unit",
        "seed": 1,
        "metrics_version": METRICS_VERSION,
        "score_direction": SCORE_DIRECTION,
        "mel_config": {
            "mel_version": "mel-v1",
            "sample_rate_hz": _MEL.sample_rate_hz,
            "n_fft": _MEL.n_fft,
            "hop_length": _MEL.hop_length,
            "n_mels": _MEL.n_mels,
            "fmin": _MEL.fmin,
            "fmax": _MEL.fmax,
            "window_seconds": _MEL.window_seconds,
        },
        "model": {"class": "CompactMelCNN", "n_params": sum(p.numel() for p in model.parameters())},
        "input_policy": {
            "short_clip_handling": "repeat_pad",
            "eval_windowing": "option_d_deterministic",
            "eval_aggregation": CNN_AGGREGATION_RULE,
        },
        "normalization": {
            "method": "per_channel_standardize",
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        "threshold": {"value": _THRESHOLD, "decision_rule": DECISION_RULE},
    }


@pytest.fixture
def bundle(tmp_path: Path) -> tuple[Path, CompactMelCNN, tuple[torch.Tensor, torch.Tensor]]:
    model = _make_model()
    generator = torch.Generator().manual_seed(3)
    mean = torch.randn(_MEL.n_mels, generator=generator)
    std = torch.rand(_MEL.n_mels, generator=generator) + 0.5
    directory = tmp_path / "cnn_unit"
    save_cnn_bundle(model, _run_record(model, mean, std), (mean, std), directory)
    return directory, model, (mean, std)


def _wave(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32) * 0.1


_LENGTHS = [100, 4800, _WINDOW, _WINDOW + 399, _WINDOW + 400, int(2.5 * _WINDOW)]


def test_schema_constant_matches_training():
    assert CNN_SCHEMA_VERSION == CNN_STUDY_VERSION


def test_clip_scores_match_training_scoring_path(bundle, tmp_path: Path):
    directory, model, (mean, std) = bundle
    scorer = load_cnn_scorer(directory)
    rows = []
    for i, n in enumerate(_LENGTHS):
        path = tmp_path / f"clip_{i}.wav"
        sf.write(str(path), _wave(n, seed=i), 16000)
        rows.append({"clip_id": f"c{i}", "label": "bonafide", "local_path": str(path)})

    dataset = EvalWindowDataset(rows, _MEL, mean=mean, std=std)
    ids, _, expected = _score_eval_dataset(model, dataset, batch_size=4)

    audio = AudioConfig(sample_rate_hz=16000)
    for clip_id, want, row in zip(ids, expected, rows, strict=True):
        got = scorer.score_waveform(load_waveform(Path(row["local_path"]), audio))
        assert got.clip_score == pytest.approx(want, abs=1e-5), clip_id
        spans = window_spans(
            load_waveform(Path(row["local_path"]), audio).size,
            window_samples=_WINDOW,
            n_fft=_MEL.n_fft,
        )
        assert got.n_windows == len(spans)


def test_clip_score_is_float64_mean_of_window_scores(bundle):
    scorer = load_cnn_scorer(bundle[0])
    wave = _wave(int(2.5 * _WINDOW))
    windows = scorer.window_scores(wave)
    assert windows.dtype == np.float64
    assert scorer.score_waveform(wave).clip_score == float(np.mean(windows))


def test_folded_tail_is_dropped_like_training(bundle):
    scorer = load_cnn_scorer(bundle[0])
    wave = _wave(_WINDOW + 100)
    assert scorer.score_waveform(wave) == scorer.score_waveform(wave[:_WINDOW])


def test_score_direction_is_spoof_minus_bonafide(bundle, tmp_path: Path):
    _, model, (mean, std) = bundle
    directory = tmp_path / "cnn_direction"  # a saved bundle cannot be overwritten
    with torch.no_grad():
        for p in model.classifier.parameters():
            p.zero_()
        model.classifier.bias.copy_(torch.tensor([0.0, 2.5]))
    save_cnn_bundle(model, _run_record(model, mean, std), (mean, std), directory)
    scorer = load_cnn_scorer(directory)
    assert scorer.score_waveform(_wave(_WINDOW)).clip_score == pytest.approx(2.5)


def test_scoring_is_repeatable_and_does_not_mutate_input(bundle):
    scorer = load_cnn_scorer(bundle[0])
    wave = _wave(_WINDOW + 5000)
    wave.flags.writeable = False
    first = scorer.score_waveform(wave)
    assert scorer.score_waveform(wave) == first


def test_clip_score_does_not_depend_on_other_clips(bundle):
    scorer = load_cnn_scorer(bundle[0])
    a, b = _wave(3 * _WINDOW, 1), _wave(_WINDOW, 2)
    alone = scorer.score_waveform(a)
    scorer.score_waveform(b)
    assert scorer.score_waveform(a) == alone


@pytest.mark.parametrize(
    "bad",
    [np.zeros(0, dtype=np.float32), np.zeros((2, 10), dtype=np.float32),
     np.array([0.0, np.nan, 0.1], dtype=np.float32)],
)
def test_invalid_waveform_is_rejected(bundle, bad):
    scorer = load_cnn_scorer(bundle[0])
    with pytest.raises(ValueError):
        scorer.score_waveform(bad)


def test_float64_input_is_coerced(bundle):
    scorer = load_cnn_scorer(bundle[0])
    wave = _wave(_WINDOW)
    assert scorer.score_waveform(wave.astype(np.float64)) == scorer.score_waveform(wave)


def test_segment_to_spectrogram_matches_manual_ops():
    mel = _MEL.transform()
    mean, std = torch.randn(_MEL.n_mels), torch.rand(_MEL.n_mels) + 0.5
    seg = repeat_pad(_wave(5000), _WINDOW)
    expected = torch.log(mel(torch.from_numpy(seg)).clamp(min=1e-9))
    expected = (expected - mean.unsqueeze(-1)) / std.unsqueeze(-1).clamp(min=1e-6)
    out = segment_to_spectrogram(seg, mel, mean, std)
    # torchaudio centers frames, so the width is 1 + window // hop, not MelSpec.n_frames
    assert out.shape == (1, _MEL.n_mels, 1 + _WINDOW // _MEL.hop_length)
    assert torch.equal(out[0], expected)


# --- loader integrity -------------------------------------------------------


def test_loader_accepts_matching_hash_and_threshold(bundle):
    directory = bundle[0]
    scorer = load_cnn_scorer(
        directory, expected_bundle_hash=hash_directory(directory), expected_threshold=_THRESHOLD
    )
    assert scorer.threshold == _THRESHOLD
    assert scorer.model_family == "cnn"
    assert scorer.aggregation_rule == CNN_AGGREGATION_RULE


def test_wrong_bundle_hash_fails_before_deserializing(bundle, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("torch.load must not run")

    monkeypatch.setattr(torch, "load", boom)
    with pytest.raises(CnnBundleError, match="hash"):
        load_cnn_scorer(bundle[0], expected_bundle_hash="0" * 64)


def test_threshold_mismatch_is_refused(bundle):
    with pytest.raises(CnnBundleError, match="threshold"):
        load_cnn_scorer(bundle[0], expected_threshold=_THRESHOLD + 1e-9)


def test_loads_use_weights_only(bundle, monkeypatch):
    seen: list[bool] = []
    real = torch.load

    def spy(*args, **kwargs):
        seen.append(kwargs.get("weights_only"))
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    load_cnn_scorer(bundle[0])
    assert seen == [True, True]


class _Payload:
    """Module-level so torch.save can pickle it; weights_only loads must reject it."""


def _drop_artifacts(directory: Path) -> None:
    """Make the bundle look like an older one, so a later check is the one that runs."""

    path = directory / "cnn_run_record.json"
    record = json.loads(path.read_text())
    del record["artifacts"]
    path.write_text(json.dumps(record))


def test_pickled_objects_are_rejected(bundle):
    directory = bundle[0]
    _drop_artifacts(directory)

    torch.save(_Payload(), directory / "cnn_checkpoint.pt")
    with pytest.raises(Exception, match="(?i)weights|unpickl|Payload"):
        load_cnn_scorer(directory)


def test_norm_stats_must_match_run_record(bundle):
    directory = bundle[0]
    _drop_artifacts(directory)
    mean, std = bundle[2]
    torch.save({"mean": mean + 1.0, "std": std}, directory / "cnn_norm_stats.pt")
    with pytest.raises(CnnBundleError, match="normalization"):
        load_cnn_scorer(directory)


def test_norm_stats_shape_is_checked(bundle):
    directory = bundle[0]
    _drop_artifacts(directory)
    torch.save(
        {"mean": torch.zeros(3), "std": torch.ones(3)}, directory / "cnn_norm_stats.pt"
    )
    with pytest.raises(CnnBundleError, match="shape"):
        load_cnn_scorer(directory)


def test_strict_state_dict_mismatch_is_refused(bundle):
    directory = bundle[0]
    _drop_artifacts(directory)
    state = torch.load(directory / "cnn_checkpoint.pt", weights_only=True)
    state.pop("classifier.bias")
    torch.save(state, directory / "cnn_checkpoint.pt")
    with pytest.raises(CnnBundleError, match="checkpoint"):
        load_cnn_scorer(directory)


@pytest.mark.parametrize("name", ["cnn_checkpoint.pt", "cnn_norm_stats.pt"])
def test_a_swapped_file_is_refused_before_deserializing(bundle, monkeypatch, name):
    directory, _, (mean, std) = bundle
    if name == "cnn_checkpoint.pt":
        torch.save(_make_model(seed=1).state_dict(), directory / name)
    else:
        torch.save({"mean": mean + 1.0, "std": std}, directory / name)

    def boom(*a, **k):
        raise AssertionError("torch.load must not run")

    monkeypatch.setattr(torch, "load", boom)
    with pytest.raises(CnnBundleError, match=f"{name} does not match the checksum"):
        load_cnn_scorer(directory)


@pytest.mark.parametrize("artifacts", [None, {}, {"cnn_checkpoint.pt": "0" * 64}])
def test_incomplete_artifacts_are_refused(bundle, artifacts):
    path = bundle[0] / "cnn_run_record.json"
    record = json.loads(path.read_text())
    record["artifacts"] = artifacts
    path.write_text(json.dumps(record))
    with pytest.raises(CnnBundleError, match="artifacts"):
        load_cnn_scorer(bundle[0])


def test_a_bundle_without_artifacts_loads_and_scores_the_same(bundle):
    directory = bundle[0]
    wave = _wave(_WINDOW + 5000)
    with_checksums = load_cnn_scorer(directory).score_waveform(wave)
    _drop_artifacts(directory)
    assert load_cnn_scorer(directory).score_waveform(wave) == with_checksums


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(schema_version="cnn-study-v0"),
        lambda r: r["input_policy"].update(eval_aggregation="max_window"),
        lambda r: r["input_policy"].update(eval_windowing="random_crop"),
        lambda r: r.update(score_direction="higher_more_human"),
        lambda r: r["model"].update(n_params=1),
    ],
)
def test_inconsistent_run_record_is_refused(bundle, mutate):
    directory = bundle[0]
    path = directory / "cnn_run_record.json"
    record = json.loads(path.read_text())
    mutate(record)
    path.write_text(json.dumps(record))
    with pytest.raises(CnnBundleError):
        load_cnn_scorer(directory)


# --- worker context (the factory each worker process runs) -------------------


def test_production_worker_context_builds_verified_scorers(bundle, tmp_path: Path):
    from test_evaluation import _draft_record

    from voice_detector.eval_scoring import RobustnessSpec, production_worker_context
    from voice_detector.evaluation import CandidateDeclaration
    from voice_detector.preprocessing import PreprocessingConfig

    directory = bundle[0]
    candidate = CandidateDeclaration(
        candidate_id=directory.name,
        model_family="cnn",
        bundle_hash=hash_directory(directory),
        threshold=_THRESHOLD,
        seed=1,
        run_label="unit",
        aggregation_rule=CNN_AGGREGATION_RULE,
    )
    record = _draft_record([candidate])
    spec = RobustnessSpec(version="robustness-v1", global_seed=1, conditions={"clean": {}})

    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    try:
        ctx = production_worker_context(record, directory.parent, PreprocessingConfig(), spec)
        assert torch.get_num_threads() == 1  # workers score on one thread
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)

    wave = _wave(_WINDOW + 5000)
    expected = load_cnn_scorer(directory).score_waveform(wave)
    assert ctx.candidate_ids == [directory.name]
    assert ctx.sample_rate == 16000
    assert ctx.scorers[directory.name].score_waveform(wave) == expected


def test_score_decoded_keeps_window_evidence_and_matches_score_waveform(bundle):
    directory, _, _ = bundle
    scorer = load_cnn_scorer(directory)
    wave = _wave(int(2.5 * _WINDOW), seed=9)
    decoded = scorer.score_decoded(wave)
    plain = scorer.score_waveform(wave)
    assert decoded.clip.score == plain.clip_score
    assert decoded.clip.n_windows == plain.n_windows
    assert decoded.window_scores == tuple(float(v) for v in scorer.window_scores(wave))
    spans = window_spans(wave.size, window_samples=_WINDOW, n_fft=_MEL.n_fft)
    assert decoded.window_real_samples == tuple(stop - start for start, stop in spans)


def test_bundle_hash_is_retained_only_when_it_was_verified(bundle):
    directory, _, _ = bundle
    pinned = hash_directory(directory)
    assert load_cnn_scorer(directory, expected_bundle_hash=pinned).bundle_hash == pinned
    assert load_cnn_scorer(directory).bundle_hash is None


def test_describe_is_an_allowlisted_summary_without_paths(bundle, tmp_path: Path):
    directory, _, _ = bundle
    info = load_cnn_scorer(directory).describe()
    assert info["candidate_id"] == directory.name
    assert info["run_label"] == "unit"
    assert info["threshold_basis"]["value"] == _THRESHOLD
    assert str(tmp_path) not in str(info)
    # The full Mel contract, fmin and fmax included, so /model can publish what the
    # model saw (#137) -- and nothing outside that allowlist.
    assert set(info["mel"]) == {
        "sample_rate_hz",
        "n_fft",
        "hop_length",
        "n_mels",
        "fmin",
        "fmax",
        "window_seconds",
    }
    assert info["mel"]["fmin"] == 20.0
    assert info["mel"]["fmax"] == 8000.0
    assert not {"mean", "std", "mel_version"} & set(info["mel"])


def test_a_record_with_the_crop_policy_and_codec_keys_loads_and_scores_alike(
    bundle, tmp_path: Path
):
    directory, model, (mean, std) = bundle
    record = _run_record(model, mean, std)
    record["crop_policy"] = "crop-v2"
    record["augmentation"] = {
        "enabled": True,
        "global_seed": 20261004,
        "global_seed_source": "robustness_config",
        "codec_tool": {
            "ffmpeg": "ffmpeg version 9",
            "libavcodec": "libavcodec 63. 1.102 / 63. 1.102",
            "encoder": "libopus",
            "round_trip_sha256": "0" * 64,
        },
    }
    newer = tmp_path / "cnn_newer"
    save_cnn_bundle(model, record, (mean, std), newer)

    wave = _wave(3 * _WINDOW + 4321, seed=7)
    old = load_cnn_scorer(directory).score_waveform(wave)
    new = load_cnn_scorer(newer).score_waveform(wave)
    assert new.clip_score == old.clip_score and new.n_windows == old.n_windows
