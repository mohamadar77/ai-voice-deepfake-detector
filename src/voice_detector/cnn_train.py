"""CNN training loop, checkpoint selection, and run record (#33).

Trains the CompactMelCNN on log-Mel spectrograms, selects the best epoch
checkpoint on dev_select by clip-level EER, picks the operating threshold on
dev_threshold at target FPR 0.05, and produces a versioned run record.

An E1 or E2 study run (#84, :mod:`voice_detector.training_study`) trains by the
same loop and keeps two checkpoints, natural-best and shuffle-best, each in its
own bundle.

Nothing here touches the evaluation partition.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from voice_detector.cnn_dataset import (
    LABEL_MAP,
    EvalWindowDataset,
    MelDataset,
    MelSpec,
    compute_norm_stats,
)
from voice_detector.cnn_pilot import CompactMelCNN
from voice_detector.crop_policy import CROP_POLICY_VERSION
from voice_detector.hashing import hash_directory, hash_file, is_occupied, make_staging_dir
from voice_detector.manifest import git_commit, package_version
from voice_detector.metrics import (
    METRICS_VERSION,
    evaluate_clip_scores,
    threshold_at_target_fpr,
)
from voice_detector.reservation import (
    DEVELOPMENT_SPLIT,
    ROLE_SELECT,
    ROLE_THRESHOLD,
    validate_frozen_record,
)
from voice_detector.scoring import SCORE_DIRECTION
from voice_detector.silence_probes import verified_decoder
from voice_detector.training_study import (
    CHECKPOINTS,
    EPOCHS_DIR,
    NORM_NAME,
    RESULT_DIR,
    STUDY_RUN_NAME,
    STUDY_VERSION,
    EpochChoices,
    ShuffleSet,
    StudyRun,
    build_shuffle_set,
    build_treatment,
    select_rows_of,
)

CNN_STUDY_VERSION = "cnn-study-v1"
STUDY_RUN_SCHEMA_VERSION = "cnn-study-run-v1"


def _split_development_rows(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    assignment: Mapping[str, str],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split development rows into select and threshold by speaker, or raise.

    Every development clip lands in exactly one role. A clip that fits neither is
    refused rather than dropped, and so are repeated clips, rows from another
    partition, and roles that disagree with the frozen record.
    """

    all_rows = [*train_rows, *dev_rows]
    clip_counts = Counter(str(row["clip_id"]) for row in all_rows)
    problems = (
        (
            sum(row["official_split"] != "train" for row in train_rows),
            "training row(s) are not from the train partition",
        ),
        (
            sum(row["official_split"] != DEVELOPMENT_SPLIT for row in dev_rows),
            "development row(s) are not from the development partition",
        ),
        (
            sum(n for n in clip_counts.values() if n > 1),
            "row(s) share a clip_id with another row",
        ),
        (
            sum(str(row.get("speaker_id")) not in assignment for row in dev_rows),
            "development clip(s) belong to a speaker with no role in the frozen record",
        ),
        (
            sum(
                bool(row.get("development_role"))
                and str(row.get("speaker_id")) in assignment
                and row["development_role"] != assignment[str(row.get("speaker_id"))]
                for row in dev_rows
            )
            + sum(bool(row.get("development_role")) for row in train_rows),
            "row(s) carry a development_role that disagrees with the frozen record",
        ),
    )
    found = [f"{n} {what}" for n, what in problems if n]
    if found:
        raise ValueError("refusing to train: " + "; ".join(found))

    by_role: dict[str, list[Mapping[str, Any]]] = {ROLE_SELECT: [], ROLE_THRESHOLD: []}
    for row in dev_rows:
        by_role[assignment[str(row["speaker_id"])]].append(row)
    empty = [role for role, rows in by_role.items() if not rows]
    if empty:
        raise ValueError(f"refusing to train: no development clips for role(s) {empty}")
    return by_role[ROLE_SELECT], by_role[ROLE_THRESHOLD]


def _class_weights(rows: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    """Compute inverse-frequency class weights for balanced training."""

    counts = np.zeros(2, dtype=np.int64)
    for row in rows:
        counts[LABEL_MAP[str(row["label"])]] += 1
    total = counts.sum()
    weights = total / (2.0 * counts.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32)


def _aggregate_window_scores(
    clip_ids: list[str],
    scores: list[float],
) -> tuple[list[str], list[float]]:
    """Mean of per-window scores, one score per clip."""

    from collections import defaultdict
    clip_scores: dict[str, list[float]] = defaultdict(list)
    for cid, s in zip(clip_ids, scores, strict=True):
        clip_scores[cid].append(s)
    unique_ids = list(dict.fromkeys(clip_ids))
    return unique_ids, [float(np.mean(clip_scores[cid])) for cid in unique_ids]


@torch.no_grad()
def _score_eval_dataset(
    model: nn.Module,
    dataset: EvalWindowDataset,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[list[str], list[str], np.ndarray]:
    """Score an eval dataset, aggregate windows to clips.

    Returns (clip_ids, labels, clip_scores). Scores follow SCORE_DIRECTION:
    the spoof logit (index 1) minus the bonafide logit (index 0), so higher
    means more synthetic.
    """

    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    all_clip_ids: list[str] = []
    all_labels: list[int] = []
    all_scores: list[float] = []

    for batch in loader:
        logits = model(batch["spectrogram"])
        scores = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        all_clip_ids.extend(batch["clip_id"])
        all_labels.extend(batch["label"].numpy().tolist())
        all_scores.extend(scores.tolist())

    agg_ids, agg_scores = _aggregate_window_scores(all_clip_ids, all_scores)

    label_map_inv = {v: k for k, v in LABEL_MAP.items()}
    id_to_label: dict[str, str] = {}
    for cid, lbl in zip(all_clip_ids, all_labels, strict=True):
        id_to_label[cid] = label_map_inv[lbl]
    agg_labels = [id_to_label[cid] for cid in agg_ids]

    return agg_ids, agg_labels, np.array(agg_scores, dtype=np.float64)


def _augmentor(
    robustness_config: Mapping[str, Any] | None, *, seed: int, sample_rate_hz: int
) -> tuple[Any, str | None, dict[str, Any] | None]:
    """``(augment_fn, where its seed came from, the codec tool)``; all None when clean."""

    if robustness_config is None:
        return None, None, None
    from voice_detector.augmentation import TrainingAugmentor, codec_tool_record

    aug_cfg = robustness_config.get("training_augmentation", {})
    transforms = aug_cfg.get("transforms", {})
    noise_cfg = transforms.get("noise", {})
    snr_range = noise_cfg.get("snr_db_range", [10, 30])
    codec_cfg = transforms.get("codec", {})

    augment_fn = TrainingAugmentor(
        global_seed=int(robustness_config.get("global_seed", seed)),
        probability=float(aug_cfg.get("probability", 0.5)),
        codec_probability=float(codec_cfg.get("probability", 0.5)),
        noise_probability=float(noise_cfg.get("probability", 0.5)),
        noise_snr_range=(float(snr_range[0]), float(snr_range[1])),
        codec_bitrate_kbps=int(codec_cfg.get("bitrate_kbps", 24)),
        sample_rate=sample_rate_hz,
    )
    print(
        f"Augmentation enabled: p={augment_fn.probability}, "
        f"codec_p={augment_fn.codec_probability}, "
        f"noise_p={augment_fn.noise_probability}, "
        f"snr_range={augment_fn.noise_snr_range}"
    )
    global_seed_source = "robustness_config" if "global_seed" in robustness_config else "run_seed"
    codec_tool = None
    if augment_fn.codec_probability > 0:
        # Stop now, not hours into training, and record what encodes the audio.
        codec_tool = codec_tool_record(
            sample_rate=sample_rate_hz, bitrate_kbps=augment_fn.codec_bitrate_kbps
        )
        digest = codec_tool["round_trip_sha256"][:12]
        print(f"Codec tool: {codec_tool['ffmpeg']} (round trip {digest})")
    return augment_fn, global_seed_source, codec_tool


@dataclass
class _Trainer:
    """Everything one run trains and scores with, built once."""

    mel_spec: MelSpec
    batch_size: int
    max_epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    use_class_weight: bool
    augment_fn: Any
    global_seed_source: str | None
    codec_tool: dict[str, Any] | None
    mean: torch.Tensor
    std: torch.Tensor
    stats_short_core: int  # clips the statistics took as short cores (treated arm)
    train_dataset: MelDataset
    train_loader: DataLoader
    select_eval: EvalWindowDataset
    threshold_eval: EvalWindowDataset
    model: nn.Module
    n_params: int
    criterion: nn.Module
    optimizer: torch.optim.Optimizer


def _build_trainer(
    train_rows: Sequence[Mapping[str, Any]],
    select_rows: Sequence[Mapping[str, Any]],
    threshold_rows: Sequence[Mapping[str, Any]],
    study_config: Mapping[str, Any],
    *,
    seed: int,
    robustness_config: Mapping[str, Any] | None,
    window_fn: Callable[[np.ndarray, str, int], tuple[np.ndarray, bool]] | None = None,
) -> _Trainer:
    """Seed, then build the augmentor, statistics, datasets and model, in that order."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    mel_spec = MelSpec.from_mapping(study_config)
    training_cfg = study_config.get("training", {})
    batch_size = int(training_cfg.get("batch_size", 32))
    max_epochs = int(training_cfg.get("max_epochs", 20))
    patience = int(training_cfg.get("patience", 5))
    lr = float(training_cfg.get("learning_rate", 0.001))
    weight_decay = float(training_cfg.get("weight_decay", 0.0001))
    num_workers = int(training_cfg.get("num_workers", 0))
    use_class_weight = str(training_cfg.get("class_weight", "balanced")) == "balanced"

    augment_fn, global_seed_source, codec_tool = _augmentor(
        robustness_config, seed=seed, sample_rate_hz=mel_spec.sample_rate_hz
    )

    print(f"Crop policy: {CROP_POLICY_VERSION} (seed from run seed, clip ID and epoch)")
    print(f"Computing normalization statistics on {min(2000, len(train_rows))} training clips...")
    short_cores: list[bool] = []
    stats_window_fn = None
    if window_fn is not None:

        def stats_window_fn(waveform, clip_id, epoch):
            window, short_core = window_fn(waveform, clip_id, epoch)
            short_cores.append(short_core)
            return window, short_core

    mean, std = compute_norm_stats(train_rows, mel_spec, seed=seed, window_fn=stats_window_fn)

    train_dataset = MelDataset(
        train_rows, mel_spec, training=True, seed=seed, mean=mean, std=std,
        augment_fn=augment_fn, window_fn=window_fn,
    )
    # No persistent_workers: workers are re-created each epoch, so set_epoch reaches them.
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )

    select_eval = EvalWindowDataset(select_rows, mel_spec, mean=mean, std=std)
    threshold_eval = EvalWindowDataset(threshold_rows, mel_spec, mean=mean, std=std)

    model = CompactMelCNN(n_mels=mel_spec.n_mels, n_frames=mel_spec.n_frames)
    n_params = sum(p.numel() for p in model.parameters())

    weight_tensor = _class_weights(train_rows) if use_class_weight else None
    return _Trainer(
        mel_spec=mel_spec,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        learning_rate=lr,
        weight_decay=weight_decay,
        use_class_weight=use_class_weight,
        augment_fn=augment_fn,
        global_seed_source=global_seed_source,
        codec_tool=codec_tool,
        mean=mean,
        std=std,
        stats_short_core=sum(short_cores),
        train_dataset=train_dataset,
        train_loader=train_loader,
        select_eval=select_eval,
        threshold_eval=threshold_eval,
        model=model,
        n_params=n_params,
        criterion=nn.CrossEntropyLoss(weight=weight_tensor),
        optimizer=torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay),
    )


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """A digest of the weights themselves: ``torch.save`` bytes can differ by file name."""

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@dataclass
class _Trained:
    """What the epoch loop leaves behind."""

    epochs: list[dict[str, Any]]
    states: dict[str, dict[str, torch.Tensor]]  # by checkpoint
    seconds: float
    length_fixes: int


def _run_epochs(
    trainer: _Trainer,
    choices: EpochChoices,
    *,
    shuffle_eer: Callable[[nn.Module], float] | None = None,
    on_epoch: Callable[[int, nn.Module], None] | None = None,
) -> _Trained:
    """Train until ``choices`` says stop or ``max_epochs``, keeping the best weights.

    With ``shuffle_eer`` (a study run) both metrics must be finite.
    """

    model = trainer.model
    states: dict[str, dict[str, torch.Tensor]] = {}
    epoch_records: list[dict[str, Any]] = []
    length_fixes = 0
    started = time.perf_counter()

    for epoch in range(trainer.max_epochs):
        trainer.train_dataset.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        short_core_skips: int | None = None
        epoch_start = time.perf_counter()

        for batch in trainer.train_loader:
            trainer.optimizer.zero_grad()
            logits = model(batch["spectrogram"])
            labels = batch["label"]
            loss = trainer.criterion(logits, labels)
            loss.backward()
            trainer.optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
            if "short_core" in batch:
                short_core_skips = (short_core_skips or 0) + int(batch["short_core"].sum())
                length_fixes += int(batch["length_fixed"].sum())

        avg_loss = epoch_loss / max(n_batches, 1)
        train_time = time.perf_counter() - epoch_start

        select_ids, select_labels, select_scores = _score_eval_dataset(
            model, trainer.select_eval, batch_size=trainer.batch_size * 2, num_workers=0,
        )
        select_metrics = evaluate_clip_scores(
            select_ids, select_labels, select_scores,
            threshold=None, score_direction=SCORE_DIRECTION,
        )
        eer = select_metrics.eer if select_metrics.eer is not None else float("inf")
        epoch_time = time.perf_counter() - epoch_start

        shuffled = None
        shuffle_time = 0.0
        if shuffle_eer is not None:
            shuffle_start = time.perf_counter()
            shuffled = shuffle_eer(model)
            shuffle_time = time.perf_counter() - shuffle_start
            if not (np.isfinite(eer) and np.isfinite(shuffled)):
                raise RuntimeError(f"epoch {epoch + 1}: an EER is not a finite number")

        new_natural, new_shuffle = choices.update(eer, shuffled)
        state = model.state_dict()
        epoch_rec = {
            "epoch": epoch + 1,
            "train_loss": round(avg_loss, 6),
            "dev_select_eer": round(eer, 6) if eer != float("inf") else None,
            "dev_select_roc_auc": select_metrics.roc_auc,
            "epoch_seconds": round(epoch_time, 2),
            "shuffle_select_eer": None if shuffled is None else round(shuffled, 6),
            "short_core_skips": short_core_skips,
            "state_sha256": _state_sha256(state),
            "train_seconds": round(train_time, 2),
            "natural_eval_seconds": round(epoch_time - train_time, 2),
            "shuffle_eval_seconds": round(shuffle_time, 2),
        }
        epoch_records.append(epoch_rec)
        print(
            f"Epoch {epoch + 1}/{trainer.max_epochs} | "
            f"loss={avg_loss:.4f} | "
            f"dev_select EER={eer:.4f} | "
            + (f"shuffle EER={shuffled:.4f} | " if shuffled is not None else "")
            + f"{epoch_time + shuffle_time:.1f}s"
        )
        if on_epoch is not None:
            on_epoch(epoch + 1, model)

        for checkpoint, is_best in zip(CHECKPOINTS, (new_natural, new_shuffle), strict=True):
            if is_best:
                states[checkpoint] = {k: v.clone() for k, v in state.items()}

        if choices.patience_reached:
            print(f"Early stopping at epoch {epoch + 1} (patience={trainer.patience})")
            break

    return _Trained(epoch_records, states, time.perf_counter() - started, length_fixes)


def _finalise_checkpoint(
    trainer: _Trainer,
    state: Mapping[str, torch.Tensor],
    dev_all_eval: EvalWindowDataset,
) -> dict[str, Any]:
    """One checkpoint's threshold (from ``threshold``) and its development metrics."""

    model = trainer.model
    model.load_state_dict(state)
    batch_size = trainer.batch_size * 2

    select_ids, select_labels, select_scores = _score_eval_dataset(
        model, trainer.select_eval, batch_size=batch_size,
    )
    threshold_ids, threshold_labels, threshold_scores = _score_eval_dataset(
        model, trainer.threshold_eval, batch_size=batch_size,
    )

    threshold_result = threshold_at_target_fpr(
        threshold_ids, threshold_labels, threshold_scores,
        target_fpr=0.05, score_direction=SCORE_DIRECTION,
    )

    dev_all_ids, dev_all_labels, dev_all_scores = _score_eval_dataset(
        model, dev_all_eval, batch_size=batch_size,
    )

    dev_full_metrics = evaluate_clip_scores(
        dev_all_ids, dev_all_labels, dev_all_scores,
        threshold=threshold_result.threshold, score_direction=SCORE_DIRECTION,
    )
    select_at_threshold = evaluate_clip_scores(
        select_ids, select_labels, select_scores,
        threshold=threshold_result.threshold, score_direction=SCORE_DIRECTION,
    )
    threshold_at_thresh = evaluate_clip_scores(
        threshold_ids, threshold_labels, threshold_scores,
        threshold=threshold_result.threshold, score_direction=SCORE_DIRECTION,
    )

    return {
        "threshold": {
            "value": threshold_result.threshold,
            "boundary_score": threshold_result.boundary_score,
            "decision_rule": threshold_result.decision_rule,
            "target_fpr": threshold_result.target_fpr,
            "achieved_fpr": threshold_result.achieved_fpr,
            "n_bonafide": threshold_result.n_bonafide,
            "n_false_alarms": threshold_result.n_false_alarms,
        },
        "dev_full_metrics": dev_full_metrics.as_dict(),
        "dev_select_metrics": select_at_threshold.as_dict(),
        "dev_threshold_metrics": threshold_at_thresh.as_dict(),
    }


# The keys a study run adds to a run record; a Phase 1 run holds them as null.
STUDY_RECORD_KEYS = (
    "study",
    "arm",
    "family",
    "edge_policy",
    "check_report_sha256",
    "robustness_spec_sha256",
    "checkpoint_role",
    "selection",
    "short_core_skips",
    "window_length_fixes",
)


def _run_record(
    trainer: _Trainer,
    trained: _Trained,
    study_config: Mapping[str, Any],
    robustness_config: Mapping[str, Any] | None,
    final: Mapping[str, Any],
    *,
    run_label: str,
    seed: int,
    commit: str,
    n_train: int,
    n_dev: int,
    best_epoch: int,
) -> dict[str, Any]:
    """The ``cnn-study-v1`` run record of one checkpoint."""

    augment_fn = trainer.augment_fn
    mel_spec = trainer.mel_spec
    return {
        "schema_version": CNN_STUDY_VERSION,
        "run_label": run_label,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "package_version": package_version(),
        "seed": seed,
        "mel_config": {
            "mel_version": study_config.get("mel", {}).get("mel_version", "mel-v1"),
            "sample_rate_hz": mel_spec.sample_rate_hz,
            "n_fft": mel_spec.n_fft,
            "hop_length": mel_spec.hop_length,
            "n_mels": mel_spec.n_mels,
            "fmin": mel_spec.fmin,
            "fmax": mel_spec.fmax,
            "window_seconds": mel_spec.window_seconds,
        },
        "model": {
            "class": "CompactMelCNN",
            "n_params": trainer.n_params,
        },
        "training_config": {
            "loss": "cross_entropy",
            "class_weight": "balanced" if trainer.use_class_weight else "none",
            "optimizer": "adam",
            "learning_rate": trainer.learning_rate,
            "weight_decay": trainer.weight_decay,
            "batch_size": trainer.batch_size,
            "max_epochs": trainer.max_epochs,
            "patience": trainer.patience,
        },
        "augmentation": {
            "enabled": augment_fn is not None,
            "probability": augment_fn.probability if augment_fn else None,
            "codec_probability": augment_fn.codec_probability if augment_fn else None,
            "noise_probability": augment_fn.noise_probability if augment_fn else None,
            "noise_snr_range": list(augment_fn.noise_snr_range) if augment_fn else None,
            "codec_bitrate_kbps": augment_fn.codec_bitrate_kbps if augment_fn else None,
            "epoch_aware_seed": True if augment_fn else None,
            "robustness_version": robustness_config.get("version") if robustness_config else None,
            "global_seed": augment_fn.global_seed if augment_fn else None,
            "global_seed_source": trainer.global_seed_source,
            "codec_tool": trainer.codec_tool,
        },
        "input_policy": study_config.get("input_policy", {}),
        "crop_policy": CROP_POLICY_VERSION,
        "normalization": {
            "method": "per_channel_standardize",
            "fit_on": "train",
            "mean": trainer.mean.tolist(),
            "std": trainer.std.tolist(),
        },
        "train_n_clips": n_train,
        "dev_n_clips": n_dev,
        "best_epoch": best_epoch,
        "total_epochs": len(trained.epochs),
        "epochs": trained.epochs,
        "metrics_version": METRICS_VERSION,
        "score_direction": SCORE_DIRECTION,
        "selected_checkpoint": f"epoch_{best_epoch}",
        **final,
        "total_seconds": round(trained.seconds, 3),
        **dict.fromkeys(STUDY_RECORD_KEYS),
    }


def train_cnn(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    frozen_record: Mapping[str, Any],
    study_config: Mapping[str, Any],
    *,
    seed: int,
    run_label: str = "clean",
    robustness_config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Train the CNN, select best checkpoint, threshold, produce run record.

    When ``robustness_config`` is provided, training augmentation from the
    frozen robustness spec is applied before random crop each epoch. The crop of a
    long clip depends on the run seed, the clip ID and the epoch (``crop-v2``).

    Returns (run_record, best_state_dict, (mean, std)).
    """

    assignment = validate_frozen_record(frozen_record)
    select_rows, threshold_rows = _split_development_rows(train_rows, dev_rows, assignment)
    # Read now, not when the record is built: HEAD can move during hours of training.
    commit = git_commit()

    trainer = _build_trainer(
        train_rows, select_rows, threshold_rows, study_config,
        seed=seed, robustness_config=robustness_config,
    )
    choices = EpochChoices(trainer.patience, trainer.max_epochs)
    trained = _run_epochs(trainer, choices)

    best_state = trained.states.get(CHECKPOINTS[0], {})
    dev_all_rows = list(select_rows) + list(threshold_rows)
    dev_all_eval = EvalWindowDataset(
        dev_all_rows, trainer.mel_spec, mean=trainer.mean, std=trainer.std
    )
    final = _finalise_checkpoint(trainer, best_state, dev_all_eval)

    run_record = _run_record(
        trainer, trained, study_config, robustness_config, final,
        run_label=run_label, seed=seed, commit=commit,
        n_train=len(train_rows), n_dev=len(dev_all_rows),
        best_epoch=choices.natural_epoch,
    )
    norm_stats = (trainer.mean, trainer.std)
    del trainer, dev_all_eval
    gc.collect()

    return run_record, best_state, norm_stats


def _shuffle_scorer(trainer: _Trainer, shuffle: ShuffleSet) -> Callable[[nn.Module], float]:
    """The shuffle-test EER of a model: the edited clips, windowed as any scored clip."""

    dataset = EvalWindowDataset(
        shuffle.rows, trainer.mel_spec, mean=trainer.mean, std=trainer.std, load=shuffle.load
    )

    def shuffle_eer(model: nn.Module) -> float:
        ids, labels, scores = _score_eval_dataset(
            model, dataset, batch_size=trainer.batch_size * 2, num_workers=0,
        )
        metrics = evaluate_clip_scores(
            ids, labels, scores, threshold=None, score_direction=SCORE_DIRECTION
        )
        return float("nan") if metrics.eer is None else metrics.eer

    return shuffle_eer


def train_study_cnn(
    run: StudyRun,
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    frozen_record: Mapping[str, Any],
    *,
    robustness_config: Mapping[str, Any] | None,
    manifest_hash: str,
    reservation_record_sha256: str,
    environment: Mapping[str, Any],
    decode: Callable[[Mapping[str, Any]], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """One E1 or E2 run: train, keep two checkpoints, publish both bundles or nothing.

    ``run`` has passed :func:`voice_detector.training_study.preflight` and holds its
    folder. ``decode`` reads the room-tone and shuffle audio (default: checked
    against the manifest's checksums). Returns the study-run record and the paths.
    """

    if (robustness_config is None) != (run.family == "clean"):
        raise ValueError("the augmented family needs a robustness config, the clean one none")
    study_config = run.study.study_config(run.family)
    assignment = validate_frozen_record(frozen_record)
    select_rows, threshold_rows = _split_development_rows(train_rows, dev_rows, assignment)
    if decode is None:
        decode = verified_decoder(run.treatment.sample_rate_hz)

    treatment, edge_policy = build_treatment(run, train_rows, decode)
    shuffle = build_shuffle_set(
        select_rows_of(dev_rows, frozen_record), run.study, run.treatment, decode
    )
    trainer = _build_trainer(
        train_rows, select_rows, threshold_rows, study_config,
        seed=run.seed, robustness_config=robustness_config, window_fn=treatment,
    )

    run.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": trainer.mean, "std": trainer.std}, run.out_dir / NORM_NAME)
    epochs_dir = run.out_dir / EPOCHS_DIR
    epochs_dir.mkdir()

    def save_epoch(number: int, model: nn.Module) -> None:
        torch.save(model.state_dict(), epochs_dir / f"epoch_{number:02d}.pt")

    shuffle_eer = _shuffle_scorer(trainer, shuffle)

    choices = EpochChoices(trainer.patience, trainer.max_epochs)
    trained = _run_epochs(trainer, choices, shuffle_eer=shuffle_eer, on_epoch=save_epoch)
    shuffle_record = {
        "subset_membership_seed": run.study.membership_seed,
        "donor_seed": run.study.donor_seed,
        "cut_sha256": run.edge_policy_sha256,
        "subset_sha256": shuffle.subset_sha256,
        "donor_sha256": shuffle.donor_sha256,
        "n_clips": len(shuffle.rows),
        "skipped": dict(shuffle.skipped),
    }
    del shuffle_eer, shuffle  # about a gigabyte of audio, before the last datasets
    gc.collect()

    dev_all_rows = list(select_rows) + list(threshold_rows)
    dev_all_eval = EvalWindowDataset(
        dev_all_rows, trainer.mel_spec, mean=trainer.mean, std=trainer.std
    )
    short_core_skips = None
    if treatment is not None:
        per_epoch = [epoch["short_core_skips"] for epoch in trained.epochs]
        short_core_skips = {
            "stats": trainer.stats_short_core,
            "total": sum(per_epoch),
            "per_epoch": per_epoch,
        }
    shared = {
        "study": {
            "version": STUDY_VERSION,
            "sha256": run.study.sha256,
            "base_sha256": run.study.base_sha256,
        },
        "arm": run.arm,
        "family": run.family,
        "edge_policy": edge_policy,
        "check_report_sha256": run.check_report_sha256,
        "robustness_spec_sha256": run.robustness_sha256,
        "selection": {**choices.selection_record(), "shuffle": shuffle_record},
        "short_core_skips": short_core_skips,
        "window_length_fixes": None if treatment is None else trained.length_fixes,
        "manifest_hash": manifest_hash,
        "reservation_record_sha256": reservation_record_sha256,
        "environment": {**environment, "torch_threads": torch.get_num_threads()},
    }
    epochs_kept = {"natural_best": choices.natural_epoch, "shuffle_best": choices.shuffle_epoch}
    records = {}
    for checkpoint in CHECKPOINTS:
        final = _finalise_checkpoint(trainer, trained.states[checkpoint], dev_all_eval)
        record = _run_record(
            trainer, trained, study_config, robustness_config, final,
            run_label=run.bundle_name(checkpoint), seed=run.seed, commit=run.commit,
            n_train=len(train_rows), n_dev=len(dev_all_rows),
            best_epoch=epochs_kept[checkpoint],
        )
        records[checkpoint] = {**record, **shared, "checkpoint_role": checkpoint}

    study_run = {
        "schema_version": STUDY_RUN_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": run.commit,
        "seed": run.seed,
        "epochs": trained.epochs,
        "total_seconds": round(trained.seconds, 3),
        **shared,
    }
    return _publish_study(run, trainer, records, trained.states, study_run)


def _publish_study(
    run: StudyRun,
    trainer: _Trainer,
    records: Mapping[str, Mapping[str, Any]],
    states: Mapping[str, Mapping[str, torch.Tensor]],
    study_run: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Path]]:
    """``result/``: both bundles and the study-run record, renamed into place at once."""

    target = run.out_dir / RESULT_DIR
    staging = make_staging_dir(target)
    try:
        bundles = {}
        for checkpoint in CHECKPOINTS:
            mel_spec = trainer.mel_spec
            model = CompactMelCNN(n_mels=mel_spec.n_mels, n_frames=mel_spec.n_frames)
            model.load_state_dict(states[checkpoint])
            folder = staging / run.bundle_name(checkpoint)
            save_cnn_bundle(model, records[checkpoint], (trainer.mean, trainer.std), folder)
            bundles[checkpoint] = {
                "name": folder.name,
                "epoch": records[checkpoint]["best_epoch"],
                "bundle_hash": hash_directory(folder),
            }
        study_run = {**study_run, "bundles": bundles}
        (staging / STUDY_RUN_NAME).write_text(
            json.dumps(study_run, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    outputs = {name: target / bundle["name"] for name, bundle in bundles.items()}
    outputs["study_run"] = target / STUDY_RUN_NAME
    return study_run, outputs


def train_and_save_cnn(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    frozen_record: Mapping[str, Any],
    study_config: Mapping[str, Any],
    *,
    seed: int,
    run_label: str = "clean",
    out_dir: Path | str,
    manifest_hash: str,
    reservation_record_sha256: str,
    environment: Mapping[str, Any],
    robustness_config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Train, select, threshold, save — returns (run_record, output_paths).

    ``manifest_hash`` and ``reservation_record_sha256`` identify the dataset list
    and the frozen record the caller checked it against. ``environment`` is what
    the caller knows about the machine and code; the torch thread count is added.
    """

    run_record, best_state, norm_stats = train_cnn(
        train_rows, dev_rows, frozen_record, study_config,
        seed=seed, run_label=run_label,
        robustness_config=robustness_config,
    )
    run_record["manifest_hash"] = manifest_hash
    run_record["reservation_record_sha256"] = reservation_record_sha256
    run_record["environment"] = {
        **environment,
        "torch_threads": torch.get_num_threads(),
    }

    mel_spec = MelSpec.from_mapping(study_config)
    model = CompactMelCNN(n_mels=mel_spec.n_mels, n_frames=mel_spec.n_frames)
    model.load_state_dict(best_state)

    outputs = save_cnn_bundle(model, run_record, norm_stats, out_dir)
    return run_record, outputs


def save_cnn_bundle(
    model: nn.Module,
    run_record: Mapping[str, Any],
    norm_stats: tuple[torch.Tensor, torch.Tensor],
    out_dir: Path | str,
) -> dict[str, Path]:
    """Publish the CNN checkpoint, normalization stats, and run record together.

    The files are written to a temporary folder next to ``out_dir``, which is
    then renamed into place, so ``out_dir`` never holds a mix of two runs. An
    ``out_dir`` that is not missing or an empty folder is refused. The saved
    record gains ``artifacts``: the SHA-256 of the other two files.
    """

    out_dir = Path(out_dir)
    target = out_dir.resolve()
    if is_occupied(target):
        raise FileExistsError(f"refusing to overwrite {out_dir}: not an empty folder")

    staging = make_staging_dir(target)
    try:
        torch.save(model.state_dict(), staging / "cnn_checkpoint.pt")
        mean, std = norm_stats
        torch.save({"mean": mean, "std": std}, staging / "cnn_norm_stats.pt")
        record = dict(run_record)
        record["artifacts"] = {
            name: hash_file(staging / name)
            for name in ("cnn_checkpoint.pt", "cnn_norm_stats.pt")
        }
        (staging / "cnn_run_record.json").write_text(
            json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "model": out_dir / "cnn_checkpoint.pt",
        "record": out_dir / "cnn_run_record.json",
        "norm": out_dir / "cnn_norm_stats.pt",
    }
