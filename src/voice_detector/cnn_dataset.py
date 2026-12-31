"""PyTorch Dataset for log-Mel spectrogram CNN training (#33).

Loads waveforms from the manifest, computes log-Mel spectrograms on the fly,
and applies the declared input policy: repeat-pad short clips, random crop
long clips during training, deterministic option-D windows during evaluation.

Normalization statistics (per-channel mean/std) are fitted on training data
only and applied identically to all splits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

from voice_detector.crop_policy import MAX_WINDOW_SHORTFALL, crop_rng
from voice_detector.manifest import resolve_local_path
from voice_detector.preprocessing import AudioConfig, load_waveform, window_spans


@dataclass(frozen=True)
class MelSpec:
    """Log-Mel spectrogram transform, matching cnn_study.yaml mel section."""

    sample_rate_hz: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    n_mels: int = 64
    fmin: float = 20.0
    fmax: float = 8000.0
    window_seconds: float = 4.0

    @property
    def window_samples(self) -> int:
        return int(round(self.sample_rate_hz * self.window_seconds))

    @property
    def n_frames(self) -> int:
        """Nominal non-centered frame count, ``(window - n_fft) // hop + 1``.

        The transform uses torchaudio's default ``center=True`` and emits
        ``1 + window // hop`` frames, so this is not the real spectrogram width.
        ``CompactMelCNN`` ignores it (adaptive pooling); do not size tensors from it.
        """

        return (self.window_samples - self.n_fft) // self.hop_length + 1

    def transform(self) -> torchaudio.transforms.MelSpectrogram:
        return torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate_hz,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=self.fmin,
            f_max=self.fmax,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> MelSpec:
        mel_raw = dict(raw.get("mel") or {})
        return cls(
            sample_rate_hz=int(mel_raw.get("sample_rate_hz", cls.sample_rate_hz)),
            n_fft=int(mel_raw.get("n_fft", cls.n_fft)),
            hop_length=int(mel_raw.get("hop_length", cls.hop_length)),
            n_mels=int(mel_raw.get("n_mels", cls.n_mels)),
            fmin=float(mel_raw.get("fmin", cls.fmin)),
            fmax=float(mel_raw.get("fmax", cls.fmax)),
            window_seconds=float(mel_raw.get("window_seconds", cls.window_seconds)),
        )


LABEL_MAP = {"bonafide": 0, "spoof": 1}


def repeat_pad(waveform: np.ndarray, target_len: int) -> np.ndarray:
    """Repeat-pad a waveform to target_len samples (no zero-padding).

    Longer input is truncated to ``target_len``; this drops the folded tail
    that ``window_spans`` may append to the last window.
    """

    if waveform.size >= target_len:
        return waveform[:target_len]
    repeats = (target_len // waveform.size) + 1
    return np.tile(waveform, repeats)[:target_len]


_repeat_pad = repeat_pad


def segment_to_spectrogram(
    segment: np.ndarray,
    mel_transform: torch.nn.Module,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> torch.Tensor:
    """One fixed-length segment to a normalized log-Mel tensor ``(1, n_mels, n_frames)``.

    The single definition of the numerics shared by training evaluation and
    ``eval-score``. Keep the operation order: mel, log of the clamped mel, then
    per-channel standardization with ``std`` clamped at 1e-6.
    """

    mel = mel_transform(torch.from_numpy(segment))
    log_mel = torch.log(mel.clamp(min=1e-9))
    if mean is not None and std is not None:
        log_mel = (log_mel - mean.unsqueeze(-1)) / std.unsqueeze(-1).clamp(min=1e-6)
    return log_mel.unsqueeze(0)


def _random_crop(waveform: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop a waveform to target_len samples."""

    if waveform.size <= target_len:
        return _repeat_pad(waveform, target_len)
    start = rng.integers(0, waveform.size - target_len + 1)
    return waveform[start : start + target_len]


def _fit_window(waveform: np.ndarray, target_len: int, clip_id: str) -> tuple[np.ndarray, bool]:
    """A finished window at exactly ``target_len``, and whether it had to be changed."""

    if waveform.size == target_len:
        return waveform, False
    if target_len - waveform.size > MAX_WINDOW_SHORTFALL:
        raise ValueError(
            f"clip {clip_id!r}: augmentation returned {waveform.size} of {target_len} samples"
        )
    return repeat_pad(waveform, target_len), True


class MelDataset(Dataset):
    """Per-clip dataset: one log-Mel spectrogram per clip.

    In training mode, long clips are randomly cropped and short clips are
    repeat-padded. Where a long clip is cut depends on the run ``seed``, its
    ``clip_id`` and the epoch (``crop-v2``, see :mod:`voice_detector.crop_policy`).
    With ``training=False`` only the first ``window_seconds`` of each clip is used;
    it is not a scoring path. Use ``EvalWindowDataset`` for option-D deterministic
    windows.

    ``window_fn(waveform, clip_id, epoch) -> (window, short_core)`` replaces the crop
    in training (the treated arm, #84). Augmentation then runs on the window it made,
    not on the clip, and each item also says ``short_core`` and ``length_fixed``.
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        mel_spec: MelSpec,
        *,
        training: bool = True,
        seed: int = 20261004,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        augment_fn: Callable[[np.ndarray, str], np.ndarray] | None = None,
        window_fn: Callable[[np.ndarray, str, int], tuple[np.ndarray, bool]] | None = None,
    ) -> None:
        if window_fn is not None and not training:
            raise ValueError("window_fn makes training windows; it needs training=True")
        self.rows = list(rows)
        self.mel_spec = mel_spec
        self.training = training
        self.seed = seed
        self._mel_transform = mel_spec.transform()
        self._audio_config = AudioConfig(
            sample_rate_hz=mel_spec.sample_rate_hz,
            window_seconds=mel_spec.window_seconds,
        )
        self.mean = mean
        self.std = std
        self.augment_fn = augment_fn
        self.window_fn = window_fn
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch: it seeds the crop, and it is forwarded to the augmentor.

        ``train_cnn`` calls this before it creates each epoch's iterator, and its DataLoader
        does not keep workers alive (no ``persistent_workers``), so the workers see the new
        value. Do not enable persistent workers without passing the epoch another way.
        """
        self.epoch = int(epoch)
        if self.augment_fn is not None and hasattr(self.augment_fn, "set_epoch"):
            self.augment_fn.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        clip_id = str(row["clip_id"])
        label = LABEL_MAP[str(row["label"])]
        local_path = row.get("local_path")
        if not local_path:
            raise ValueError(f"clip {clip_id!r} has no local_path")

        waveform = load_waveform(resolve_local_path(local_path), self._audio_config)
        target_len = self.mel_spec.window_samples
        extra: dict[str, Any] = {}

        if self.window_fn is not None:
            segment, short_core = self.window_fn(waveform, clip_id, self.epoch)
            if self.augment_fn is not None:
                segment = self.augment_fn(segment, clip_id)
            segment, length_fixed = _fit_window(segment, target_len, clip_id)
            extra = {"short_core": short_core, "length_fixed": length_fixed}
        elif self.training:
            if self.augment_fn is not None:
                waveform = self.augment_fn(waveform, clip_id)
            rng = crop_rng(self.seed, clip_id, self.epoch)
            segment = _random_crop(waveform, target_len, rng)
        else:
            segment = _repeat_pad(waveform, target_len)

        tensor = torch.from_numpy(segment)
        mel = self._mel_transform(tensor)
        log_mel = torch.log(mel.clamp(min=1e-9))

        if self.mean is not None and self.std is not None:
            log_mel = (log_mel - self.mean.unsqueeze(-1)) / self.std.unsqueeze(-1).clamp(min=1e-6)

        return {
            "spectrogram": log_mel.unsqueeze(0),  # (1, n_mels, n_frames)
            "label": label,
            "clip_id": clip_id,
            **extra,
        }


class EvalWindowDataset(Dataset):
    """Per-window dataset for deterministic evaluation.

    Each item is one option-D window of one clip, repeat-padded to
    window_samples if needed. Window scores are aggregated to clip scores
    downstream. ``load(row)`` supplies the waveforms instead of the rows' files,
    for audio that was edited in memory.
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        mel_spec: MelSpec,
        *,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        load: Callable[[Mapping[str, Any]], np.ndarray] | None = None,
    ) -> None:
        self.mel_spec = mel_spec
        self._mel_transform = mel_spec.transform()
        self._audio_config = AudioConfig(
            sample_rate_hz=mel_spec.sample_rate_hz,
            window_seconds=mel_spec.window_seconds,
        )
        self.mean = mean
        self.std = std

        self._items: list[tuple[str, int, int, int, str]] = []
        self._waveform_cache: dict[str, np.ndarray] = {}
        for row in rows:
            clip_id = str(row["clip_id"])
            label = LABEL_MAP[str(row["label"])]
            if load is None:
                local_path = str(row.get("local_path", ""))
                waveform = load_waveform(resolve_local_path(local_path), self._audio_config)
            else:  # cached now under the clip ID, so no file is ever read for it
                local_path = clip_id
                waveform = self._waveform_cache[local_path] = load(row)
            spans = window_spans(
                waveform.size,
                window_samples=mel_spec.window_samples,
                n_fft=mel_spec.n_fft,
            )
            for start, stop in spans:
                self._items.append((clip_id, label, start, stop, local_path))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        clip_id, label, start, stop, local_path = self._items[idx]

        if local_path not in self._waveform_cache:
            self._waveform_cache[local_path] = load_waveform(
                resolve_local_path(local_path), self._audio_config
            )
        waveform = self._waveform_cache[local_path]
        segment = waveform[start:stop]
        segment = repeat_pad(segment, self.mel_spec.window_samples)

        return {
            "spectrogram": segment_to_spectrogram(
                segment, self._mel_transform, self.mean, self.std
            ),
            "label": label,
            "clip_id": clip_id,
        }


def compute_norm_stats(
    rows: Sequence[Mapping[str, Any]],
    mel_spec: MelSpec,
    *,
    max_clips: int = 2000,
    seed: int = 20261004,
    window_fn: Callable[[np.ndarray, str, int], tuple[np.ndarray, bool]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel mean and std from a subset of training clips.

    Each clip gives its first window, or with ``window_fn`` its training window of
    epoch 0, without augmentation. Returns (mean, std) tensors of shape (n_mels,).
    """

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(rows), size=min(max_clips, len(rows)), replace=False)
    audio_config = AudioConfig(
        sample_rate_hz=mel_spec.sample_rate_hz,
        window_seconds=mel_spec.window_seconds,
    )
    mel_transform = mel_spec.transform()

    channel_sum = torch.zeros(mel_spec.n_mels, dtype=torch.float64)
    channel_sq_sum = torch.zeros(mel_spec.n_mels, dtype=torch.float64)
    total_frames = 0

    for i in indices:
        row = rows[int(i)]
        local_path = row.get("local_path")
        if not local_path:
            continue
        waveform = load_waveform(resolve_local_path(local_path), audio_config)
        if window_fn is None:
            segment = _repeat_pad(waveform, mel_spec.window_samples)
        else:
            segment, _ = window_fn(waveform, str(row["clip_id"]), 0)
        tensor = torch.from_numpy(segment)
        mel = mel_transform(tensor)
        log_mel = torch.log(mel.clamp(min=1e-9)).to(torch.float64)

        channel_sum += log_mel.sum(dim=-1)
        channel_sq_sum += (log_mel ** 2).sum(dim=-1)
        total_frames += log_mel.shape[-1]

    mean = (channel_sum / total_frames).float()
    variance = (channel_sq_sum / total_frames - (channel_sum / total_frames) ** 2).clamp(min=0)
    std = variance.sqrt().float()
    return mean, std
