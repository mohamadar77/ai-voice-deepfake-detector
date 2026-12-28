"""Dataset-free tests for CNN training loop (#33).

Uses tiny synthetic audio and a minimal frozen record so the full
train → select → threshold → save path runs in seconds without real data.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from voice_detector import cnn_train as cnn_train_module
from voice_detector.augmentation import TransformationError
from voice_detector.cnn_dataset import MelDataset, MelSpec
from voice_detector.cnn_train import (
    CNN_STUDY_VERSION,
    _aggregate_window_scores,
    _class_weights,
    save_cnn_bundle,
    train_and_save_cnn,
    train_cnn,
)
from voice_detector.hashing import hash_directory, hash_file
from voice_detector.reservation import (
    RESERVATION_SCHEMA_VERSION,
    _assign_roles,
    record_assignment,
)


def _write_wav(path: Path, duration_s: float, sr: int = 16000) -> Path:
    samples = np.random.default_rng(42).standard_normal(int(sr * duration_s)).astype(np.float32)
    sf.write(str(path), samples, sr)
    return path


_TEST_SEED = 99
_SPEAKERS = [f"LA_T{i:03d}" for i in range(6)]
_THRESHOLD_FRACTION = 0.25


def _build_frozen_record() -> dict:
    assignment = _assign_roles(_SPEAKERS, _TEST_SEED, _THRESHOLD_FRACTION)
    select_ids = sorted(s for s, r in assignment.items() if r == "select")
    threshold_ids = sorted(s for s, r in assignment.items() if r == "threshold")
    return {
        "schema_version": RESERVATION_SCHEMA_VERSION,
        "n_speakers": len(_SPEAKERS),
        "speakers": {"select": select_ids, "threshold": threshold_ids},
        "spec": {
            "method": "sha256-rank-v1",
            "seed": _TEST_SEED,
            "threshold_fraction": _THRESHOLD_FRACTION,
        },
    }


def _make_rows(tmpdir: Path, speakers: list[str], clips_per_speaker: int = 4) -> list[dict]:
    rows = []
    for si, speaker in enumerate(speakers):
        for ci in range(clips_per_speaker):
            label = "bonafide" if ci % 2 == 0 else "spoof"
            wav = _write_wav(tmpdir / f"{speaker}_{ci}.flac", duration_s=1.0)
            rows.append({
                "clip_id": f"{speaker}_{ci}",
                "label": label,
                "speaker_id": speaker,
                "official_split": "train" if si < 3 else "development",
                "local_path": str(wav),
            })
    return rows


_STUDY_CONFIG = {
    "version": "cnn-study-v1",
    "mel": {
        "mel_version": "mel-v1",
        "sample_rate_hz": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "n_mels": 32,
        "fmin": 20.0,
        "fmax": 8000.0,
        "window_seconds": 1.0,
    },
    "input_policy": {
        "short_clip_handling": "repeat_pad",
        "training_crop": "random_crop",
        "eval_windowing": "option_d_deterministic",
        "eval_aggregation": "mean_window_logit",
    },
    "training": {
        "loss": "cross_entropy",
        "class_weight": "balanced",
        "optimizer": "adam",
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "batch_size": 4,
        "max_epochs": 2,
        "patience": 2,
        "num_workers": 0,
    },
}


def test_class_weights_balanced() -> None:
    rows = [{"label": "bonafide"}] * 6 + [{"label": "spoof"}] * 4
    w = _class_weights(rows)
    assert w.shape == (2,)
    assert w[0] < w[1]


def test_class_weights_equal() -> None:
    rows = [{"label": "bonafide"}] * 5 + [{"label": "spoof"}] * 5
    w = _class_weights(rows)
    torch.testing.assert_close(w[0], w[1])


def test_aggregate_window_scores() -> None:
    clip_ids = ["a", "a", "b", "b", "b"]
    scores = [0.2, 0.4, 0.6, 0.8, 1.0]
    agg_ids, agg_scores = _aggregate_window_scores(clip_ids, scores)
    assert agg_ids == ["a", "b"]
    np.testing.assert_allclose(agg_scores, [0.3, 0.8])


def test_aggregate_window_scores_preserves_order() -> None:
    clip_ids = ["c", "a", "c"]
    scores = [1.0, 2.0, 3.0]
    agg_ids, _ = _aggregate_window_scores(clip_ids, scores)
    assert agg_ids == ["c", "a"]


def test_train_cnn_returns_tuple() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        frozen = _build_frozen_record()
        rows = _make_rows(tmpdir, _SPEAKERS, clips_per_speaker=4)
        train_rows = [r for r in rows if r["official_split"] == "train"]
        dev_rows = [r for r in rows if r["official_split"] == "development"]

        result = train_cnn(
            train_rows, dev_rows, frozen, _STUDY_CONFIG,
            seed=42, run_label="test",
        )
        assert isinstance(result, tuple)
        assert len(result) == 3

        run_record, best_state, norm_stats = result
        assert run_record["schema_version"] == CNN_STUDY_VERSION
        assert run_record["run_label"] == "test"
        assert run_record["best_epoch"] >= 1
        assert isinstance(best_state, dict)
        assert len(best_state) > 0
        mean, std = norm_stats
        assert mean.shape == (32,)
        assert std.shape == (32,)


def test_train_cnn_run_record_fields() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        frozen = _build_frozen_record()
        rows = _make_rows(tmpdir, _SPEAKERS, clips_per_speaker=4)
        train_rows = [r for r in rows if r["official_split"] == "train"]
        dev_rows = [r for r in rows if r["official_split"] == "development"]

        run_record, _, _ = train_cnn(
            train_rows, dev_rows, frozen, _STUDY_CONFIG,
            seed=42, run_label="test",
        )

        for key in (
            "schema_version", "run_label", "seed", "mel_config", "model",
            "training_config", "input_policy", "normalization",
            "best_epoch", "total_epochs", "epochs", "threshold",
            "dev_full_metrics", "dev_select_metrics", "dev_threshold_metrics",
            "total_seconds", "score_direction",
        ):
            assert key in run_record, f"missing key: {key}"

        assert run_record["score_direction"] == "higher_more_spoof"
        assert run_record["threshold"]["target_fpr"] == 0.05
        # LA_T004 and LA_T005 pick the checkpoint; only LA_T003 sets the threshold.
        assert run_record["dev_select_metrics"]["n_clips"] == 8
        assert run_record["dev_threshold_metrics"]["n_clips"] == 4
        assert run_record["threshold"]["n_bonafide"] == 2


def test_the_recorded_commit_is_the_one_training_started_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = {"commit": "before"}
    real = cnn_train_module.compute_norm_stats

    def move_head(*args: object, **kwargs: object) -> object:
        head["commit"] = "after"  # as if someone pulled during the run
        return real(*args, **kwargs)

    monkeypatch.setattr(cnn_train_module, "git_commit", lambda: head["commit"])
    monkeypatch.setattr(cnn_train_module, "compute_norm_stats", move_head)
    rows = _make_rows(tmp_path, _SPEAKERS)
    run_record, _, _ = train_cnn(
        [r for r in rows if r["official_split"] == "train"],
        [r for r in rows if r["official_split"] == "development"],
        _build_frozen_record(), _STUDY_CONFIG, seed=42,
    )

    assert head["commit"] == "after"
    assert run_record["git_commit"] == "before"


def test_save_cnn_bundle() -> None:
    from voice_detector.cnn_pilot import CompactMelCNN

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        spec = MelSpec(n_mels=32, window_seconds=1.0)
        model = CompactMelCNN(n_mels=32, n_frames=spec.n_frames)
        mean = torch.zeros(32)
        std = torch.ones(32)
        record = {"test": True}

        outputs = save_cnn_bundle(model, record, (mean, std), tmpdir)
        assert outputs["model"].exists()
        assert outputs["record"].exists()
        assert outputs["norm"].exists()
        loaded_record = json.loads(outputs["record"].read_text())
        assert loaded_record == {
            "test": True,
            "artifacts": {
                "cnn_checkpoint.pt": hash_file(outputs["model"]),
                "cnn_norm_stats.pt": hash_file(outputs["norm"]),
            },
        }
        loaded_norm = torch.load(outputs["norm"], weights_only=True)
        torch.testing.assert_close(loaded_norm["mean"], mean)
        torch.testing.assert_close(loaded_norm["std"], std)


def _tiny_bundle_parts() -> tuple:
    from voice_detector.cnn_pilot import CompactMelCNN

    spec = MelSpec(n_mels=32, window_seconds=1.0)
    model = CompactMelCNN(n_mels=32, n_frames=spec.n_frames)
    return model, {"test": True}, (torch.zeros(32), torch.ones(32))


def _disk_full(*args: object, **kwargs: object) -> None:
    raise OSError("No space left on device")


def _fail_writing_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "save", _disk_full)


def _fail_with_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A real short write inside torch.save raises RuntimeError, not OSError.
    def short_write(*args: object, **kwargs: object) -> None:
        raise RuntimeError("No space left on device")

    monkeypatch.setattr(torch, "save", short_write)


def _fail_writing_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    real = torch.save
    calls: list[int] = []

    def second_fails(*args: object, **kwargs: object) -> None:
        calls.append(1)
        if len(calls) == 2:
            _disk_full()
        real(*args, **kwargs)

    monkeypatch.setattr(torch, "save", second_fails)


def _fail_writing_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "write_text", _disk_full)


def _fail_renaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "rename", _disk_full)


@pytest.mark.parametrize(
    "inject",
    [
        _fail_writing_weights,
        _fail_with_runtime_error,
        _fail_writing_norm,
        _fail_writing_record,
        _fail_renaming,
    ],
)
def test_a_failed_save_leaves_only_the_previous_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inject: Callable[[pytest.MonkeyPatch], None],
) -> None:
    model, record, norm = _tiny_bundle_parts()
    previous = tmp_path / "study" / "previous"
    save_cnn_bundle(model, record, norm, previous)
    before = hash_directory(previous)
    inject(monkeypatch)

    with pytest.raises((OSError, RuntimeError), match="No space left"):
        save_cnn_bundle(model, record, norm, previous.parent / "bundle")

    # Neither the target nor a temporary folder, and the old bundle is untouched.
    assert list(previous.parent.iterdir()) == [previous]
    assert hash_directory(previous) == before


def test_saving_over_a_bundle_is_refused(tmp_path: Path) -> None:
    model, record, norm = _tiny_bundle_parts()
    bundle = tmp_path / "bundle"
    save_cnn_bundle(model, record, norm, bundle)
    before = hash_directory(bundle)

    with pytest.raises(FileExistsError):
        save_cnn_bundle(model, {"test": False}, norm, bundle)

    assert hash_directory(bundle) == before
    assert list(tmp_path.iterdir()) == [bundle]


def test_saving_through_a_link_fills_the_linked_folder(tmp_path: Path) -> None:
    model, record, norm = _tiny_bundle_parts()
    folder = tmp_path / "folder"
    folder.mkdir()
    link = tmp_path / "link"
    link.symlink_to(folder)

    save_cnn_bundle(model, record, norm, link)

    assert link.is_symlink()
    assert (folder / "cnn_run_record.json").is_file()


def test_published_folder_has_ordinary_permissions(tmp_path: Path) -> None:
    model, record, norm = _tiny_bundle_parts()
    (tmp_path / "ordinary").mkdir()
    save_cnn_bundle(model, record, norm, tmp_path / "bundle")
    assert (tmp_path / "bundle").stat().st_mode == (tmp_path / "ordinary").stat().st_mode


def test_train_and_save_cnn() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        frozen = _build_frozen_record()
        rows = _make_rows(tmpdir, _SPEAKERS, clips_per_speaker=4)
        train_rows = [r for r in rows if r["official_split"] == "train"]
        dev_rows = [r for r in rows if r["official_split"] == "development"]
        out_dir = tmpdir / "output"
        # A real catalog carries the roles; matching ones must be accepted.
        assignment = record_assignment(frozen)
        for row in dev_rows:
            row["development_role"] = assignment[row["speaker_id"]]

        run_record, outputs = train_and_save_cnn(
            train_rows, dev_rows, frozen, _STUDY_CONFIG,
            seed=42, run_label="test", out_dir=out_dir,
            manifest_hash="a" * 64, reservation_record_sha256="b" * 64,
            environment={"cpu_count": 2},
        )

        assert run_record["schema_version"] == CNN_STUDY_VERSION
        assert outputs["model"].exists()
        assert outputs["record"].exists()
        assert outputs["norm"].exists()

        saved_record = json.loads(outputs["record"].read_text())
        assert saved_record["run_label"] == "test"
        assert saved_record["manifest_hash"] == "a" * 64
        assert saved_record["reservation_record_sha256"] == "b" * 64
        assert saved_record["environment"] == {
            "cpu_count": 2,
            "torch_threads": torch.get_num_threads(),
        }


def _unknown_speaker(train: list[dict], dev: list[dict]) -> None:
    for row in dev:
        if row["speaker_id"] == "LA_T004":
            row["speaker_id"] = "LA_T999"


def _repeated_clip(train: list[dict], dev: list[dict]) -> None:
    dev.append(dict(dev[0]))


def _train_row_in_development(train: list[dict], dev: list[dict]) -> None:
    dev.append({**train[0], "clip_id": "extra", "speaker_id": "LA_T004"})


def _development_row_in_train(train: list[dict], dev: list[dict]) -> None:
    train.append({**dev[0], "clip_id": "extra"})


def _wrong_role(train: list[dict], dev: list[dict]) -> None:
    dev[0]["development_role"] = "select"  # LA_T003 is the threshold speaker


def _role_on_train_row(train: list[dict], dev: list[dict]) -> None:
    train[0]["development_role"] = "select"


def _no_threshold_clips(train: list[dict], dev: list[dict]) -> None:
    dev[:] = [row for row in dev if row["speaker_id"] != "LA_T003"]


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (_unknown_speaker, "4 development clip(s) belong to a speaker with no role"),
        (_repeated_clip, "2 row(s) share a clip_id"),
        (_train_row_in_development, "1 development row(s) are not from"),
        (_development_row_in_train, "1 training row(s) are not from"),
        (_wrong_role, "1 row(s) carry a development_role that disagrees"),
        (_role_on_train_row, "1 row(s) carry a development_role that disagrees"),
        (_no_threshold_clips, "no development clips for role(s) ['threshold']"),
    ],
)
def test_train_cnn_refuses_rows_it_cannot_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: Callable[[list[dict], list[dict]], None],
    message: str,
) -> None:
    def reached(*args: object, **kwargs: object) -> None:
        pytest.fail("training started")

    monkeypatch.setattr("voice_detector.cnn_train.compute_norm_stats", reached)
    rows = _make_rows(tmp_path, _SPEAKERS)
    train_rows = [r for r in rows if r["official_split"] == "train"]
    dev_rows = [r for r in rows if r["official_split"] == "development"]
    tamper(train_rows, dev_rows)

    with pytest.raises(ValueError, match=re.escape(message)):
        train_cnn(
            train_rows, dev_rows, _build_frozen_record(), _STUDY_CONFIG, seed=42,
        )


_ROBUSTNESS_CONFIG = {
    "version": "robustness-v1",
    "global_seed": 20261004,
    "training_augmentation": {
        "probability": 0.5,
        "epoch_aware_seed": True,
        "transforms": {
            "codec": {
                "probability": 0.0,  # disable codec to avoid ffmpeg in tests
                "bitrate_kbps": 24,
            },
            "noise": {
                "probability": 1.0,
                "snr_db_range": [10, 30],
            },
        },
    },
}


def test_train_cnn_augmented_run_record() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        frozen = _build_frozen_record()
        rows = _make_rows(tmpdir, _SPEAKERS, clips_per_speaker=4)
        train_rows = [r for r in rows if r["official_split"] == "train"]
        dev_rows = [r for r in rows if r["official_split"] == "development"]

        run_record, _, _ = train_cnn(
            train_rows, dev_rows, frozen, _STUDY_CONFIG,
            seed=42, run_label="augmented",
            robustness_config=_ROBUSTNESS_CONFIG,
        )

        assert run_record["run_label"] == "augmented"
        aug = run_record["augmentation"]
        assert aug["enabled"] is True
        assert aug["probability"] == 0.5
        assert aug["noise_probability"] == 1.0
        assert aug["codec_probability"] == 0.0
        assert aug["robustness_version"] == "robustness-v1"
        assert aug["epoch_aware_seed"] is True


def test_train_cnn_clean_augmentation_disabled() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        frozen = _build_frozen_record()
        rows = _make_rows(tmpdir, _SPEAKERS, clips_per_speaker=4)
        train_rows = [r for r in rows if r["official_split"] == "train"]
        dev_rows = [r for r in rows if r["official_split"] == "development"]

        run_record, _, _ = train_cnn(
            train_rows, dev_rows, frozen, _STUDY_CONFIG,
            seed=42, run_label="clean",
        )

        aug = run_record["augmentation"]
        assert aug["enabled"] is False
        assert aug["probability"] is None


# -- run record: crop policy and augmentation seed (#162) --------------------


def _split_rows(folder: Path) -> tuple[list[dict], list[dict]]:
    rows = _make_rows(folder, _SPEAKERS)
    return (
        [r for r in rows if r["official_split"] == "train"],
        [r for r in rows if r["official_split"] == "development"],
    )


def _run_record_of(
    folder: Path, *, robustness_config: dict | None = None, seed: int = 42
) -> dict:
    train_rows, dev_rows = _split_rows(folder)
    record, _, _ = train_cnn(
        train_rows, dev_rows, _build_frozen_record(), _STUDY_CONFIG,
        seed=seed, robustness_config=robustness_config,
    )
    return record


def test_a_clean_record_names_the_crop_policy_and_no_augmentation_seed(tmp_path: Path) -> None:
    record = _run_record_of(tmp_path)
    assert record["crop_policy"] == "crop-v2"
    assert record["augmentation"]["global_seed"] is None
    assert record["augmentation"]["global_seed_source"] is None


def test_an_augmented_record_holds_the_seed_of_its_config(tmp_path: Path) -> None:
    record = _run_record_of(tmp_path, robustness_config=_ROBUSTNESS_CONFIG)
    assert record["crop_policy"] == "crop-v2"
    assert record["augmentation"]["global_seed"] == 20261004
    assert record["augmentation"]["global_seed_source"] == "robustness_config"


def test_without_a_config_seed_the_record_says_the_run_seed_was_used(tmp_path: Path) -> None:
    config = {k: v for k, v in _ROBUSTNESS_CONFIG.items() if k != "global_seed"}
    record = _run_record_of(tmp_path, robustness_config=config, seed=43)
    assert record["augmentation"]["global_seed"] == 43
    assert record["augmentation"]["global_seed_source"] == "run_seed"


# -- run record: the codec tool (#153) ---------------------------------------

_TOOL = {
    "ffmpeg": "ffmpeg version 9",
    "libavcodec": "libavcodec 63. 1.102 / 63. 1.102",
    "encoder": "libopus",
    "round_trip_sha256": "c" * 64,
}


def _codec_declared_but_unused() -> dict:
    """A config that declares the codec while no clip goes through ffmpeg."""

    config = copy.deepcopy(_ROBUSTNESS_CONFIG)
    config["training_augmentation"]["probability"] = 0.0
    config["training_augmentation"]["transforms"]["codec"]["probability"] = 0.5
    # Not the default, so a run that hard-codes the bitrate is caught.
    config["training_augmentation"]["transforms"]["codec"]["bitrate_kbps"] = 32
    return config


def _must_not_be_called(*args: object, **kwargs: object) -> None:
    raise AssertionError("this run has no codec to describe")


def test_a_clean_run_needs_no_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("check_ffmpeg", "codec_tool_record"):
        monkeypatch.setattr(f"voice_detector.augmentation.{name}", _must_not_be_called)
    record = _run_record_of(tmp_path)
    assert record["augmentation"]["codec_tool"] is None


def test_an_augmented_run_without_the_codec_describes_no_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("voice_detector.augmentation.codec_tool_record", _must_not_be_called)
    record = _run_record_of(tmp_path, robustness_config=_ROBUSTNESS_CONFIG)
    assert record["augmentation"]["codec_tool"] is None


def test_an_augmented_record_holds_the_codec_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []

    def fake(**kwargs: object) -> dict:
        calls.append(kwargs)
        return dict(_TOOL)

    monkeypatch.setattr("voice_detector.augmentation.codec_tool_record", fake)
    record = _run_record_of(tmp_path, robustness_config=_codec_declared_but_unused())
    assert record["augmentation"]["codec_tool"] == _TOOL
    assert calls == [{"sample_rate": 16000, "bitrate_kbps": 32}]


def test_an_unusable_codec_tool_stops_the_run_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(**kwargs: object) -> None:
        raise TransformationError("ffmpeg has no libopus encoder")

    monkeypatch.setattr("voice_detector.augmentation.codec_tool_record", broken)
    monkeypatch.setattr(cnn_train_module, "compute_norm_stats", _must_not_be_called)
    with pytest.raises(TransformationError, match="libopus"):
        _run_record_of(tmp_path, robustness_config=_codec_declared_but_unused())


def test_the_saved_record_keeps_the_new_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "voice_detector.augmentation.codec_tool_record", lambda **kwargs: dict(_TOOL)
    )
    frozen = _build_frozen_record()
    train_rows, dev_rows = _split_rows(tmp_path)
    assignment = record_assignment(frozen)
    for row in dev_rows:
        row["development_role"] = assignment[row["speaker_id"]]
    _, outputs = train_and_save_cnn(
        train_rows, dev_rows, frozen, _STUDY_CONFIG,
        seed=42, out_dir=tmp_path / "bundle", manifest_hash="a" * 64,
        reservation_record_sha256="b" * 64, environment={"cpu_count": 2},
        robustness_config=_codec_declared_but_unused(),
    )
    saved = json.loads(outputs["record"].read_text())
    assert saved["crop_policy"] == "crop-v2"
    assert saved["augmentation"]["global_seed"] == 20261004
    assert saved["augmentation"]["global_seed_source"] == "robustness_config"
    assert saved["augmentation"]["codec_tool"] == _TOOL


# -- the training loop uses crop-v2 (#162) -----------------------------------


@pytest.mark.parametrize("workers", [0, 1])
def test_every_epoch_of_training_is_cut_where_the_policy_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    seen: list[dict[str, torch.Tensor]] = []

    class Recording(cnn_train_module.DataLoader):
        def __iter__(self):
            if not isinstance(self.dataset, MelDataset):
                yield from super().__iter__()
                return
            seen.append({})
            for batch in super().__iter__():
                seen[-1].update(zip(batch["clip_id"], batch["spectrogram"], strict=True))
                yield batch

    monkeypatch.setattr(cnn_train_module, "DataLoader", Recording)
    config = copy.deepcopy(_STUDY_CONFIG)
    config["mel"]["window_seconds"] = 0.5  # the clips are 1 s long, so every one is cut
    config["training"].update(num_workers=workers, max_epochs=3, patience=3)
    train_rows, dev_rows = _split_rows(tmp_path)
    _, _, (mean, std) = train_cnn(
        train_rows, dev_rows, _build_frozen_record(), config, seed=20261005
    )

    expected = MelDataset(
        train_rows, MelSpec.from_mapping(config), seed=20261005, mean=mean, std=std
    )
    assert len(seen) == 3
    for epoch, batches in enumerate(seen):
        expected.set_epoch(epoch)
        for item in (expected[i] for i in range(len(expected))):
            assert torch.equal(batches[item["clip_id"]], item["spectrogram"]), (epoch, workers)
