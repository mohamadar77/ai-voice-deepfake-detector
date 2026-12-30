"""Tests for robustness transformations (#34).

All tests are dataset-free: they use synthetic waveforms and don't require
ffmpeg, ASVspoof audio, or GPU. Codec tests are marked with ``requires_ffmpeg``
and skipped when ffmpeg is unavailable.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from voice_detector import augmentation
from voice_detector.augmentation import (
    AUGMENTATION_VERSION,
    CodecResult,
    NoiseResult,
    TrainingAugmentor,
    TransformationError,
    TrimResult,
    check_ffmpeg,
    codec_transform,
    derive_clip_seed,
    noise_transform,
    silence_trim,
)

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not available",
)


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------

def test_augmentation_version() -> None:
    assert AUGMENTATION_VERSION == "robustness-v1"


# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------

def test_derive_clip_seed_deterministic() -> None:
    s1 = derive_clip_seed("LA_E_1234567", 20261004)
    s2 = derive_clip_seed("LA_E_1234567", 20261004)
    assert s1 == s2


def test_derive_clip_seed_differs_by_clip() -> None:
    s1 = derive_clip_seed("clip_a", 20261004)
    s2 = derive_clip_seed("clip_b", 20261004)
    assert s1 != s2


def test_derive_clip_seed_differs_by_global_seed() -> None:
    s1 = derive_clip_seed("clip_a", 20261004)
    s2 = derive_clip_seed("clip_a", 99999)
    assert s1 != s2


def test_derive_clip_seed_is_positive_int() -> None:
    s = derive_clip_seed("test", 42)
    assert isinstance(s, int)
    assert s >= 0


# ---------------------------------------------------------------------------
# Noise transform
# ---------------------------------------------------------------------------

def _sine_wave(duration_s: float = 1.0, freq: float = 440.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * duration_s)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_noise_determinism() -> None:
    wav = _sine_wave()
    r1 = noise_transform(wav, snr_db=20, clip_id="c1", global_seed=42)
    r2 = noise_transform(wav, snr_db=20, clip_id="c1", global_seed=42)
    np.testing.assert_array_equal(r1.waveform, r2.waveform)


def test_noise_different_clips_differ() -> None:
    wav = _sine_wave()
    r1 = noise_transform(wav, snr_db=20, clip_id="c1", global_seed=42)
    r2 = noise_transform(wav, snr_db=20, clip_id="c2", global_seed=42)
    assert not np.array_equal(r1.waveform, r2.waveform)


def test_noise_epoch_changes_output() -> None:
    wav = _sine_wave()
    r1 = noise_transform(wav, snr_db=20, clip_id="c1", global_seed=42, epoch=0)
    r2 = noise_transform(wav, snr_db=20, clip_id="c1", global_seed=42, epoch=1)
    assert not np.array_equal(r1.waveform, r2.waveform)


def test_noise_snr_approximately_correct() -> None:
    wav = _sine_wave(duration_s=5.0)
    result = noise_transform(wav, snr_db=20, clip_id="test", global_seed=42)
    noise = result.waveform - wav
    signal_power = np.mean(wav.astype(np.float64) ** 2)
    noise_power = np.mean(noise.astype(np.float64) ** 2)
    measured_snr = 10 * np.log10(signal_power / noise_power)
    assert abs(measured_snr - 20) < 1.0, f"Expected ~20 dB, got {measured_snr:.1f}"


def test_noise_result_type() -> None:
    wav = _sine_wave()
    result = noise_transform(wav, snr_db=10, clip_id="c1", global_seed=42)
    assert isinstance(result, NoiseResult)
    assert result.waveform.shape == wav.shape
    assert result.snr_db == 10
    assert result.reference_rms > 0
    assert result.noise_rms > 0


def test_noise_clips_to_range() -> None:
    wav = np.ones(1000, dtype=np.float32) * 0.9
    result = noise_transform(wav, snr_db=0, clip_id="loud", global_seed=42)
    assert np.all(result.waveform >= -1.0)
    assert np.all(result.waveform <= 1.0)


def test_noise_reports_clipping() -> None:
    wav = np.ones(1000, dtype=np.float32) * 0.99
    result = noise_transform(wav, snr_db=0, clip_id="test", global_seed=42)
    assert result.n_clipped >= 0
    assert result.max_abs_before_clip >= 0


def test_noise_zero_rms_returns_unchanged() -> None:
    wav = np.zeros(1000, dtype=np.float32)
    result = noise_transform(wav, snr_db=20, clip_id="silent", global_seed=42)
    np.testing.assert_array_equal(result.waveform, wav)
    assert result.noise_rms == 0.0
    assert result.n_clipped == 0


def test_noise_class_symmetry() -> None:
    """Transform signature does not accept a label — class is never an input."""
    import inspect

    sig = inspect.signature(noise_transform)
    param_names = set(sig.parameters)
    assert "label" not in param_names
    assert "class_label" not in param_names


# ---------------------------------------------------------------------------
# Silence trim
# ---------------------------------------------------------------------------

def test_silence_trim_removes_silence() -> None:
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    tone = _sine_wave(duration_s=1.0, sr=sr)
    wav = np.concatenate([silence, tone, silence])
    result = silence_trim(wav, sample_rate=sr, top_db=30)
    assert isinstance(result, TrimResult)
    assert result.trimmed_length < result.original_length
    assert result.samples_removed > 0
    assert not result.kept_original


def test_silence_trim_short_keeps_original() -> None:
    sr = 16000
    silence = np.zeros(int(sr * 0.9), dtype=np.float32)
    tiny_tone = _sine_wave(duration_s=0.1, sr=sr)
    wav = np.concatenate([silence, tiny_tone, silence])
    result = silence_trim(wav, sample_rate=sr, top_db=20, min_duration_seconds=0.5)
    assert result.kept_original
    assert result.trimmed_length == result.original_length
    assert result.samples_removed == 0


def test_silence_trim_all_silence() -> None:
    wav = np.zeros(16000, dtype=np.float32)
    result = silence_trim(wav, sample_rate=16000, top_db=30, min_duration_seconds=0.3)
    assert result.waveform.size == wav.size
    assert result.samples_removed == 0


def test_silence_trim_no_silence() -> None:
    wav = _sine_wave(duration_s=1.0)
    result = silence_trim(wav, sample_rate=16000, top_db=30)
    assert result.trimmed_length > 0
    assert not result.kept_original or result.trimmed_length == result.original_length


def test_silence_trim_result_fields() -> None:
    wav = _sine_wave(duration_s=1.0)
    result = silence_trim(wav, sample_rate=16000, top_db=30, min_duration_seconds=0.3)
    assert result.top_db == 30
    assert result.min_duration_seconds == 0.3


# ---------------------------------------------------------------------------
# Codec transform (requires ffmpeg)
# ---------------------------------------------------------------------------

@requires_ffmpeg
def test_codec_determinism() -> None:
    wav = _sine_wave(duration_s=1.0)
    r1 = codec_transform(wav)
    r2 = codec_transform(wav)
    np.testing.assert_array_equal(r1.waveform, r2.waveform)


@requires_ffmpeg
def test_codec_result_type() -> None:
    wav = _sine_wave(duration_s=1.0)
    result = codec_transform(wav)
    assert isinstance(result, CodecResult)
    assert result.codec == "libopus"
    assert result.bitrate_kbps == 24
    assert result.container == "ogg"
    assert len(result.ffmpeg_version) > 0


@requires_ffmpeg
def test_codec_truncates_to_original_length() -> None:
    wav = _sine_wave(duration_s=1.0)
    result = codec_transform(wav)
    assert result.waveform.size == wav.size
    assert result.samples_delta == 0


@requires_ffmpeg
def test_codec_modifies_waveform() -> None:
    wav = _sine_wave(duration_s=1.0)
    result = codec_transform(wav)
    assert not np.array_equal(result.waveform, wav)


@requires_ffmpeg
def test_codec_short_clip() -> None:
    wav = _sine_wave(duration_s=0.1)
    result = codec_transform(wav)
    assert result.waveform.size == wav.size


# ---------------------------------------------------------------------------
# check_ffmpeg
# ---------------------------------------------------------------------------

def test_check_ffmpeg_or_error() -> None:
    if shutil.which("ffmpeg") is not None:
        version = check_ffmpeg()
        assert "ffmpeg" in version.lower()
    else:
        with pytest.raises(TransformationError, match="ffmpeg not found"):
            check_ffmpeg()


# ---------------------------------------------------------------------------
# TrainingAugmentor
# ---------------------------------------------------------------------------

def test_augmentor_no_ffmpeg_noise_only() -> None:
    """Without codec, augmentor still applies noise."""
    aug = TrainingAugmentor(
        global_seed=42,
        probability=1.0,
        codec_probability=0.0,
        noise_probability=1.0,
        noise_snr_range=(15.0, 25.0),
    )
    wav = _sine_wave()
    result = aug(wav, "clip_1")
    assert result.shape == wav.shape


def test_augmentor_epoch_changes_output() -> None:
    aug = TrainingAugmentor(
        global_seed=42,
        probability=1.0,
        codec_probability=0.0,
        noise_probability=1.0,
    )
    wav = _sine_wave()
    aug.set_epoch(0)
    r0 = aug(wav, "clip_1")
    aug.set_epoch(1)
    r1 = aug(wav, "clip_1")
    assert not np.array_equal(r0, r1)


def test_augmentor_deterministic() -> None:
    aug = TrainingAugmentor(
        global_seed=42,
        probability=1.0,
        codec_probability=0.0,
        noise_probability=1.0,
    )
    wav = _sine_wave()
    r1 = aug(wav, "clip_1")
    r2 = aug(wav, "clip_1")
    np.testing.assert_array_equal(r1, r2)


def test_augmentor_probability_zero_returns_original() -> None:
    aug = TrainingAugmentor(probability=0.0)
    wav = _sine_wave()
    result = aug(wav, "clip_1")
    np.testing.assert_array_equal(result, wav)


def test_augmentor_set_epoch() -> None:
    aug = TrainingAugmentor()
    assert aug.epoch == 0
    aug.set_epoch(5)
    assert aug.epoch == 5


# ---------------------------------------------------------------------------
# codec_tool_record (#153)
# ---------------------------------------------------------------------------

_VERSION_OUTPUT = (
    "ffmpeg version 9.9 Copyright\n"
    "libavutil      60.  1.100 / 60.  1.100\n"
    "libavcodec     63.  1.102 / 63.  1.102\n"
)


def _canned_ffmpeg(monkeypatch: pytest.MonkeyPatch, *, encoders: str = " A..... libopus") -> None:
    """Answer the two ffmpeg queries without ffmpeg."""

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        out = encoders if "-encoders" in command else _VERSION_OUTPUT
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: "/fake/ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)


def test_the_codec_tool_record_describes_the_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    _canned_ffmpeg(monkeypatch)
    decoded = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
    sent: list[tuple[int, int, int]] = []

    def round_trip(waveform: np.ndarray, *, sample_rate: int, bitrate_kbps: int) -> CodecResult:
        sent.append((waveform.size, sample_rate, bitrate_kbps))
        return CodecResult(
            waveform=decoded, original_length=waveform.size, output_length=decoded.size,
            samples_delta=0, codec="libopus", bitrate_kbps=bitrate_kbps, container="ogg",
            ffmpeg_version="ffmpeg version 9.9 Copyright",
        )

    monkeypatch.setattr(augmentation, "codec_transform", round_trip)
    record = augmentation.codec_tool_record(sample_rate=8000, bitrate_kbps=12)
    assert record == {
        "ffmpeg": augmentation.check_ffmpeg(),
        "libavcodec": "libavcodec 63. 1.102 / 63. 1.102",
        "encoder": "libopus",
        "round_trip_sha256": hashlib.sha256(decoded.tobytes()).hexdigest(),
    }
    assert sent == [(3 * 8000, 8000, 12)]


def test_a_tool_without_the_libopus_encoder_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _canned_ffmpeg(monkeypatch, encoders=" A..... aac")
    with pytest.raises(TransformationError, match="libopus"):
        augmentation.codec_tool_record()


def test_a_missing_ffmpeg_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(TransformationError, match="ffmpeg not found"):
        augmentation.codec_tool_record()


@pytest.mark.parametrize("printed", ["", "something else 1.0\n"])
def test_a_tool_that_prints_no_version_is_refused(
    monkeypatch: pytest.MonkeyPatch, printed: str
) -> None:
    _canned_ffmpeg(monkeypatch)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=printed),
    )
    with pytest.raises(TransformationError, match="no version"):
        augmentation.codec_tool_record()


def test_a_tool_that_does_not_answer_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(command, 10)

    monkeypatch.setattr(shutil, "which", lambda name: "/fake/ffmpeg")
    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(TransformationError, match="did not answer"):
        augmentation.codec_tool_record()


def test_the_probe_signal_is_fixed() -> None:
    signal = augmentation._probe_signal(16000)
    assert signal.dtype == np.float32 and signal.size == 3 * 16000
    assert signal[:4].tolist() == [
        0.1695556640625, 0.208740234375, -0.253387451171875, 0.17071533203125,
    ]
    # The chord: three square waves of periods 40, 50 and 61 samples, all high at first.
    assert signal[16000] == 6000 / 32768
    assert signal[16000 + 20] == 2000 / 32768
    assert hashlib.sha256(signal.tobytes()).hexdigest() == (
        "bc77ceb4fe0ddbf27bc0a936c7654449c18d95d2eb1b50aa5965a18714fbe256"
    )


@requires_ffmpeg
def test_the_real_tool_gives_the_same_record_twice() -> None:
    first, second = augmentation.codec_tool_record(), augmentation.codec_tool_record()
    assert first == second
    assert first["encoder"] == "libopus"
    assert first["ffmpeg"] == augmentation.check_ffmpeg()
    assert len(first["round_trip_sha256"]) == 64 and int(first["round_trip_sha256"], 16) >= 0


# ---------------------------------------------------------------------------
# ffmpeg and the caller's terminal (#177)
# ---------------------------------------------------------------------------

# Logs each call and whether its stdin is the null device. A transcode copies its input.
_FAKE_FFMPEG = """
import os, shutil, sys
args = sys.argv[1:]
is_null = os.path.samestat(os.fstat(0), os.stat(os.devnull))
with open(os.environ["FAKE_FFMPEG_LOG"], "a", encoding="utf-8") as log:
    kind = "transcode" if "-i" in args else args[-1]
    log.write(f"{kind} {'null' if is_null else 'inherited'}\\n")
if "-i" in args:
    shutil.copyfile(args[args.index("-i") + 1], args[-1])
else:
    print("ffmpeg version 9.9 Copyright\\n A..... libopus")
"""


def test_no_ffmpeg_call_inherits_the_callers_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ffmpeg reads the terminal it inherits, which stops a job run in the background."""

    from voice_detector.cli import _check_codec_tooling

    program = tmp_path / "fake_ffmpeg.py"
    program.write_text(_FAKE_FFMPEG, encoding="utf-8")
    exe = tmp_path / "bin" / "ffmpeg"
    exe.parent.mkdir()
    command = shlex.join([sys.executable, "-I", str(program)])
    exe.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    exe.chmod(0o755)
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_FFMPEG_LOG", str(log))
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    # Set, so that the fake's version does not stay cached for other tests.
    monkeypatch.setattr(
        augmentation._ffmpeg_version_cached, "_value", "ffmpeg version 9.9", raising=False
    )

    # pytest points stdin at the null device, which would hide the fault.
    saved = os.dup(0)
    try:
        with program.open("rb") as not_null:
            os.dup2(not_null.fileno(), 0)
        augmentation.codec_tool_record()
        _check_codec_tooling()
    finally:
        os.dup2(saved, 0)
        os.close(saved)

    assert log.read_text(encoding="utf-8").splitlines() == [
        "-version null",  # codec_tool_record: check_ffmpeg
        "-version null",  # its libavcodec line
        "-encoders null",
        "transcode null",  # encode
        "transcode null",  # decode
        "-version null",  # _check_codec_tooling: check_ffmpeg
        "-encoders null",
    ]
