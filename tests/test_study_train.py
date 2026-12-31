"""The E1 and E2 study runs end to end (WP4, #84): datasets, training and bundles.

Made-up audio, a few short epochs. The gates, the treatment and the checkpoint
rules are tested without PyTorch in ``test_training_study.py``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("librosa")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import yaml  # noqa: E402

from voice_detector import cnn_train  # noqa: E402
from voice_detector import edge_policy as ep  # noqa: E402
from voice_detector import reservation as r  # noqa: E402
from voice_detector import silence_probes as sp  # noqa: E402
from voice_detector import training_study as ts  # noqa: E402
from voice_detector.cli import main  # noqa: E402
from voice_detector.cnn_dataset import MelDataset, MelSpec, compute_norm_stats  # noqa: E402
from voice_detector.cnn_pilot import CompactMelCNN  # noqa: E402
from voice_detector.cnn_scoring import load_cnn_scorer  # noqa: E402
from voice_detector.hashing import hash_directory, hash_file  # noqa: E402
from voice_detector.manifest import write_manifest_sqlite  # noqa: E402
from voice_detector.metrics import evaluate_clip_scores  # noqa: E402
from voice_detector.preprocessing import AudioConfig, load_waveform  # noqa: E402
from voice_detector.scoring import SCORE_DIRECTION  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SILENCE = CONFIGS / "silence"
ROBUSTNESS = CONFIGS / "robustness_spec.yaml"
SR = 16000
LENGTH = 64000
SEED = 20261004
ATTACKS = ("A01", "A02", "A03", "A04", "A05", "A06")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
# The augmented family runs twice: with noise alone, which CI (no ffmpeg) can run,
# and as declared, with the codec.
RUNS = [
    ("control", None),
    ("treated", None),
    ("control", "noise"),
    ("treated", "noise"),
    pytest.param("control", "codec", marks=needs_ffmpeg),
    pytest.param("treated", "codec", marks=needs_ffmpeg),
]


def _wave(number: int, label: str) -> np.ndarray:
    rng = np.random.default_rng(number)
    lead, core, trail = 0.3 + 0.1 * (number % 3), 0.8 + 1.1 * (number % 5), 0.3
    if number % 11 == 3:
        lead, core, trail = 1.0, 0.15, 1.0  # a short core
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, 1e-3, a + b + c)
    pitch = 200 if label == "bonafide" else 260
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * pitch * np.arange(b) / SR)
    wave[a : a + b] += 0.05 * rng.standard_normal(b)
    return wave.astype(np.float32)


class Data:
    """Audio files, manifest rows, a frozen reservation and a small study."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        rows: list[dict[str, Any]] = []
        number = 0
        speakers = [f"LA_{i:04d}" for i in range(1, 21)]
        for split, names in (("train", ["LA_0101"]), ("development", speakers)):
            for speaker in names:
                per = 6 if split == "train" else 1
                kinds = [("bonafide", None)] * (2 * per) + [("spoof", a) for a in ATTACKS]
                for i, (label, attack) in enumerate(kinds):
                    number += 1
                    path = folder / f"{speaker}_{i}.flac"
                    sf.write(str(path), _wave(number, label), SR)
                    rows.append(
                        {
                            "clip_id": f"{speaker}_{i}",
                            "speaker_id": speaker,
                            "source_id": None,
                            "attack_id": attack,
                            "label": label,
                            "official_split": split,
                            "development_role": None,
                            "duration_seconds": 3.0,
                            "sample_rate_hz": SR,
                            "channels": 1,
                            "checksum_sha256": hash_file(path),
                            "local_path": str(path),
                            "provenance": "synthetic test row",
                        }
                    )
        plan = r.plan_reservation(rows, r.load_reservation_spec(CONFIGS / "dev_reservation.yaml"))
        self.rows = [dict(row) for row in plan.rows]
        self.record = r.build_reservation_record(plan)
        self.record_path = folder / "dev_reservation_frozen.json"
        self.record_path.write_text(json.dumps(self.record, indent=4) + "\n", encoding="utf-8")
        self.reservation_sha256 = hashlib.sha256(self.record_path.read_bytes()).hexdigest()
        self.train = [x for x in self.rows if x["official_split"] == "train"]
        self.dev = [x for x in self.rows if x["official_split"] == "development"]
        self.select = ts.select_rows_of(self.dev, self.record)
        self.study_path = self._write_study(folder / "silence")
        self.report_path = self._write_report()
        self.noise_path = self._write_noise_only()

    def _write_noise_only(self) -> Path:
        spec = yaml.safe_load(ROBUSTNESS.read_text(encoding="utf-8"))
        augmentation = spec["training_augmentation"]
        augmentation["probability"] = 1.0
        augmentation["transforms"]["codec"]["probability"] = 0.0
        augmentation["transforms"]["noise"]["probability"] = 1.0
        path = self.folder / "noise_only.yaml"
        path.write_text(yaml.safe_dump(spec), encoding="utf-8")
        return path

    def robustness_path(self, augment: str | None) -> Path:
        return self.noise_path if augment == "noise" else ROBUSTNESS

    def robustness(self, augment: str | None) -> dict[str, Any] | None:
        if augment is None:
            return None
        return yaml.safe_load(self.robustness_path(augment).read_text(encoding="utf-8"))

    def _write_study(self, folder: Path) -> Path:
        folder.mkdir()
        shutil.copy(SILENCE / "edge_policy.yaml", folder / "edge_policy.yaml")
        shutil.copy(SILENCE / ts.CHECK_SETTINGS_NAME, folder / ts.CHECK_SETTINGS_NAME)
        base = yaml.safe_load((CONFIGS / "cnn_study.yaml").read_text(encoding="utf-8"))
        base["training"].update(batch_size=8, num_workers=2, patience=2)
        (folder / "cnn_study.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
        shutil.copy(ROBUSTNESS, folder / ts.ROBUSTNESS_NAME)
        raw = yaml.safe_load((SILENCE / "cnn_study_e1e2.yaml").read_text(encoding="utf-8"))
        raw["base"] = "cnn_study.yaml"
        raw["families"] = {"clean": {"max_epochs": 4}, "augmented": {"max_epochs": 3}}
        raw["selection"]["patience"] = 2
        shuffle = raw["selection"]["shuffle"]
        shuffle["spoof_per_attack"] = 3
        shuffle["expected_subset_sha256"] = sp.subset_hash(
            sp.draw_subset_rows(self.select, spoof_per_attack=3, seed=20261228)
        )
        path = folder / "cnn_study_e1e2.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    def pool(self) -> ep.RoomTonePool:
        settings = ep.load_treatment_settings(SILENCE / "edge_policy.yaml", sample_rate_hz=SR)
        bonafide = [x for x in self.train if x["label"] == "bonafide"]
        return ep.build_room_tone_pool(bonafide, _decode, label="bonafide", settings=settings)

    def _write_report(self) -> Path:
        report = {
            "schema_version": "check-treatment-report-v1",
            "status": "complete",
            "passed": True,
            "provenance": {
                "treatment_version": "edge-policy-v1",
                "git_commit": "abc123",
                "code_state_after_scoring": {"commit": "abc123", "clean": True},
                "settings_sha256": {
                    "edge_policy": hash_file(SILENCE / "edge_policy.yaml"),
                    "check_treatment": hash_file(SILENCE / ts.CHECK_SETTINGS_NAME),
                    "reservation": self.reservation_sha256,
                    "robustness_spec": hash_file(ROBUSTNESS),
                    "cnn_study": hash_file(self.study_path.parent / "cnn_study.yaml"),
                    "catalog_rows": ts.check_rows_sha256(self.rows),
                },
                "pool": {"sha256": self.pool().sha256},
            },
        }
        path = self.folder / "check_report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    def claim(self, out_dir: Path, arm: str, augment: str | None = None) -> ts.StudyRun:
        return ts.preflight(
            self.study_path,
            arm=arm,
            seed=SEED,
            augmented=augment is not None,
            edge_policy_path=(
                self.study_path.parent / "edge_policy.yaml" if arm == "treated" else None
            ),
            robustness_path=self.robustness_path(augment),
            check_report_path=self.report_path,
            out_dir=out_dir,
            select_rows=self.select,
            reservation_sha256=self.reservation_sha256,
            catalog_rows_sha256=ts.check_rows_sha256(self.rows),
            code_state=lambda: SimpleNamespace(commit="abc123", changed=(), root=None),
            is_tracked=lambda *_: True,
        )

    def train_study(
        self, out_dir: Path, arm: str, augment: str | None = None
    ) -> tuple[dict, dict]:
        return cnn_train.train_study_cnn(
            self.claim(out_dir, arm, augment),
            self.train,
            self.dev,
            self.record,
            robustness_config=self.robustness(augment),
            manifest_hash=self.record["manifest_hash_after"],
            reservation_record_sha256=self.reservation_sha256,
            environment={},
        )


def _decode(row: dict[str, Any]) -> np.ndarray:
    return load_waveform(Path(row["local_path"]), AudioConfig(sample_rate_hz=SR))


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Data:
    return Data(tmp_path_factory.mktemp("study"))


def _record(bundle: Path) -> dict[str, Any]:
    return json.loads((bundle / "cnn_run_record.json").read_text(encoding="utf-8"))


# -- the four kinds of run -----------------------------------------------------


@pytest.mark.parametrize("arm, augment", RUNS)
def test_a_study_run_publishes_two_bundles_that_load(data, tmp_path, arm, augment):
    out = tmp_path / "run"
    study_run, outputs = data.train_study(out, arm, augment)
    augmented = augment is not None
    family = "augmented" if augmented else "clean"
    names = [f"cnn_{arm}_{family}_{SEED}_{c}" for c in ("natural_best", "shuffle_best")]

    assert sorted(p.name for p in (out / "result").iterdir()) == sorted([*names, "study_run.json"])
    assert sorted(p.name for p in out.iterdir()) == [
        "cnn_norm_stats.pt",
        "epochs",
        "result",
        "run_started.json",
    ]
    epochs = study_run["epochs"]
    assert [p.name for p in sorted((out / "epochs").iterdir())] == [
        f"epoch_{e['epoch']:02d}.pt" for e in epochs
    ]
    for epoch in epochs:
        state = torch.load(out / "epochs" / f"epoch_{epoch['epoch']:02d}.pt", weights_only=True)
        assert cnn_train._state_sha256(state) == epoch["state_sha256"]
        assert epoch["shuffle_select_eer"] is not None

    scorers, records = {}, {}
    for checkpoint, name in zip(("natural_best", "shuffle_best"), names, strict=True):
        bundle = out / "result" / name
        assert outputs[checkpoint] == bundle
        record = records[checkpoint] = _record(bundle)
        assert record["schema_version"] == "cnn-study-v1"
        assert sorted(record["artifacts"]) == ["cnn_checkpoint.pt", "cnn_norm_stats.pt"]
        assert (record["arm"], record["family"], record["checkpoint_role"]) == (
            arm,
            family,
            checkpoint,
        )
        assert record["run_label"] == name
        assert record["seed"] == SEED
        best = study_run["selection"][f"{checkpoint}_epoch"]
        assert record["best_epoch"] == best == study_run["bundles"][checkpoint]["epoch"]
        assert study_run["bundles"][checkpoint]["bundle_hash"] == hash_directory(bundle)
        state = torch.load(bundle / "cnn_checkpoint.pt", weights_only=True)
        assert cnn_train._state_sha256(state) == epochs[best - 1]["state_sha256"]
        scorers[checkpoint] = load_cnn_scorer(bundle)

    # Each bundle's own metrics and threshold are those of its own weights.
    for checkpoint, record in records.items():
        scores = [
            float(np.mean(scorers[checkpoint].score_with_columns(_decode(x)).window_scores))
            for x in data.select
        ]
        metrics = evaluate_clip_scores(
            [x["clip_id"] for x in data.select],
            [x["label"] for x in data.select],
            np.asarray(scores),
            threshold=record["threshold"]["value"],
            score_direction=SCORE_DIRECTION,
        ).as_dict()
        assert metrics["eer"] == pytest.approx(record["dev_select_metrics"]["eer"])
        assert metrics["confusion"] == record["dev_select_metrics"]["confusion"]

    record = records["shuffle_best"]
    assert record["study"]["version"] == "cnn-study-v2"
    assert record["selection"]["shuffle"]["donor_seed"] == 20261230
    assert record["selection"]["shuffle"]["n_clips"] > 0
    assert record["augmentation"]["enabled"] is augmented
    assert (record["augmentation"]["codec_tool"] is not None) is (augment == "codec")
    assert record["training_config"]["max_epochs"] == (3 if augmented else 4)
    if arm == "treated":
        assert record["edge_policy"]["pool_sha256"] == data.pool().sha256
        assert record["short_core_skips"]["stats"] > 0
        assert record["short_core_skips"]["total"] == sum(record["short_core_skips"]["per_epoch"])
        assert record["window_length_fixes"] >= 0
    else:
        assert record["edge_policy"] is record["short_core_skips"] is None
        assert record["window_length_fixes"] is None


def test_the_bundles_pass_probe_devs_checks_and_the_api_loader(data, tmp_path):
    pytest.importorskip("pydantic")
    from serving_fakes import make_settings

    from voice_detector.serving.loader import build_scorer

    out = tmp_path / "run"
    study_run, _ = data.train_study(out, "treated")
    pins = {}
    for checkpoint, bundle in study_run["bundles"].items():
        pins[bundle["name"]] = {
            "bundle_hash": bundle["bundle_hash"],
            "stage": "e2",
            "family": "clean",
            "seed": SEED,
            "arm": "treated",
            "checkpoint": checkpoint,
        }
    pins_path = tmp_path / "pins.yaml"
    pins_path.write_text(
        yaml.safe_dump({"version": sp.PINS_VERSION, "pins": pins}), encoding="utf-8"
    )
    study = yaml.safe_load((data.study_path.parent / "cnn_study.yaml").read_text(encoding="utf-8"))
    bundles = [out / "result" / name for name in pins]
    checked = sp.check_bundles(
        bundles,
        sp.load_bundle_pins(pins_path),
        reservation=data.record,
        reservation_sha256=data.reservation_sha256,
        study_config=study,
        treated=True,
    )
    assert [b.pin.checkpoint for b in checked] == [p["checkpoint"] for p in pins.values()]

    for bundle in bundles:
        settings = make_settings(
            model={
                "candidate_id": bundle.name,
                "expected_bundle_hash": hash_directory(bundle),
                "expected_threshold": _record(bundle)["threshold"]["value"],
            }
        )
        assert build_scorer(settings, out / "result").bundle_hash == hash_directory(bundle)


def test_the_training_shuffle_scores_are_probe_devs(data, tmp_path, monkeypatch):
    """One bundle, clip by clip: the metric's own path against probe-dev's shuffle-test."""

    out = tmp_path / "run"
    study_run, outputs = data.train_study(out, "control")
    study = ts.load_study(data.study_path)
    treatment = ep.load_treatment_settings(study.edge_policy_path, sample_rate_hz=SR)
    shuffle = ts.build_shuffle_set(data.select, study, treatment, _decode)
    bundle = outputs["shuffle_best"]
    record = _record(bundle)

    # The training side: the scorer the epoch loop calls, holding the bundle's weights.
    spec = MelSpec.from_mapping(study.study_config("clean"))
    stats = torch.load(bundle / "cnn_norm_stats.pt", weights_only=True)
    model = CompactMelCNN(n_mels=spec.n_mels, n_frames=spec.n_frames)
    model.load_state_dict(torch.load(bundle / "cnn_checkpoint.pt", weights_only=True))
    trainer = SimpleNamespace(mel_spec=spec, mean=stats["mean"], std=stats["std"], batch_size=8)
    seen: list[tuple] = []
    real = cnn_train._score_eval_dataset

    def keep(*args: Any, **kwargs: Any) -> Any:
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(cnn_train, "_score_eval_dataset", keep)
    eer = cnn_train._shuffle_scorer(trainer, shuffle)(model)
    ((clip_ids, _, training_scores),) = seen

    # The probe side: its donor draw and edit, with the donor seed, and the API's scorer.
    edge = sp.load_probe_settings(SILENCE / "probes_e1e2.yaml", sample_rate_hz=SR).edge
    short_core = [
        x["clip_id"] for x in shuffle.rows if not ep.cut_edges(_decode(x), edge).usable
    ]
    donors = sp.draw_donor_ids(shuffle.rows, short_core, study.donor_seed, "shuffle-test")
    context = sp.ConditionContext(
        SimpleNamespace(edge=edge),
        {},
        _decode,
        {x["clip_id"]: x for x in shuffle.rows},
        donors={"shuffle-test": donors},
    )
    scorer = load_cnn_scorer(bundle)
    probe_scores = {}
    for found in shuffle.rows:
        edited, _ = sp.edit_clip("shuffle-test", found, _decode(found), context)
        waveform = _decode(found) if edited is None else edited
        probe_scores[found["clip_id"]] = float(
            np.mean(scorer.score_with_columns(waveform).window_scores)
        )

    assert sorted(clip_ids) == sorted(probe_scores)
    np.testing.assert_allclose(
        training_scores, [probe_scores[c] for c in clip_ids], rtol=0, atol=1e-5
    )
    best = record["best_epoch"]
    assert round(eer, 6) == study_run["epochs"][best - 1]["shuffle_select_eer"]
    assert record["selection"]["shuffle"]["donor_sha256"] == sp.donor_hash(donors)


def test_each_bundle_holds_the_weights_of_its_own_epoch(data, tmp_path, monkeypatch):
    """Scripted EERs, so the two choices must be two different epochs."""

    script = [(0.3, 0.5), (0.4, 0.2), (0.4, 0.3), (0.4, 0.3)]

    class Scripted(ts.EpochChoices):
        def update(self, natural_eer: float, shuffle_eer: float | None) -> tuple[bool, bool]:
            return super().update(*script[self.epochs_run])

    monkeypatch.setattr(cnn_train, "EpochChoices", Scripted)
    study_run, outputs = data.train_study(tmp_path / "run", "control")
    selection = study_run["selection"]
    assert (selection["natural_best_epoch"], selection["shuffle_best_epoch"]) == (1, 2)
    epochs = study_run["epochs"]
    assert epochs[0]["state_sha256"] != epochs[1]["state_sha256"]
    for checkpoint, epoch in (("natural_best", 1), ("shuffle_best", 2)):
        state = torch.load(outputs[checkpoint] / "cnn_checkpoint.pt", weights_only=True)
        assert cnn_train._state_sha256(state) == epochs[epoch - 1]["state_sha256"]
        assert _record(outputs[checkpoint])["best_epoch"] == epoch


@pytest.mark.parametrize(
    "augment", [None, "noise", pytest.param("codec", marks=needs_ffmpeg)]
)
def test_the_control_arm_trains_the_phase1_weights(data, tmp_path, augment):
    study_run, _ = data.train_study(tmp_path / "run", "control", augment)
    family = "augmented" if augment else "clean"
    config = ts.load_study(data.study_path).study_config(family)
    record, _, _ = cnn_train.train_cnn(
        data.train,
        data.dev,
        data.record,
        config,
        seed=SEED,
        robustness_config=data.robustness(augment),
    )
    shared = list(zip(record["epochs"], study_run["epochs"], strict=False))
    assert len(shared) >= 3
    for phase1, study in shared:
        assert phase1["state_sha256"] == study["state_sha256"]
        assert phase1["dev_select_eer"] == study["dev_select_eer"]
    # A Phase 1 run holds every study key, and as null.
    assert all(record[key] is None for key in cnn_train.STUDY_RECORD_KEYS)
    assert all(e["shuffle_select_eer"] is e["short_core_skips"] is None for e in record["epochs"])


@pytest.mark.parametrize("fails_at", ["finalise", "publish"])
def test_a_run_that_dies_leaves_no_result(data, tmp_path, monkeypatch, fails_at):
    name = "_finalise_checkpoint" if fails_at == "finalise" else "save_cnn_bundle"
    real = getattr(cnn_train, name)
    out = tmp_path / "run"
    result_seen: list[bool] = []

    def second_time_fails(*args: Any, **kwargs: Any) -> Any:
        # A process killed here runs no clean-up: result/ must not exist yet.
        result_seen.append((out / "result").exists())
        if len(result_seen) == 2:
            raise OSError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(cnn_train, name, second_time_fails)
    with pytest.raises(OSError, match="disk full"):
        data.train_study(out, "control")
    assert result_seen == [False, False]
    assert sorted(p.name for p in out.iterdir()) == [
        "cnn_norm_stats.pt",
        "epochs",
        "run_started.json",
    ]


def test_the_family_and_the_robustness_config_must_agree(data, tmp_path):
    run = data.claim(tmp_path / "run", "control")
    with pytest.raises(ValueError, match="augmented family"):
        cnn_train.train_study_cnn(
            run,
            data.train,
            data.dev,
            data.record,
            robustness_config={},
            manifest_hash="",
            reservation_record_sha256="",
            environment={},
        )


def test_a_shuffle_eer_that_is_not_a_number_stops_the_run(data, tmp_path, monkeypatch):
    monkeypatch.setattr(cnn_train, "_shuffle_scorer", lambda *_: lambda _model: float("nan"))
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="not a finite number"):
        data.train_study(out, "control")
    assert not (out / "result").exists()


def test_the_command_runs_a_study_run(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "voice_detector.manifest.code_state",
        lambda *_: SimpleNamespace(commit="abc123", changed=(), root=None),
    )
    monkeypatch.setattr(sp, "_is_tracked", lambda *_: True)
    write_manifest_sqlite(data.rows, tmp_path / "manifest" / "manifest.sqlite")
    arguments = [
        "train-cnn",
        "--manifest-dir",
        str(tmp_path / "manifest"),
        "--frozen-record",
        str(data.record_path),
        "--study-config",
        str(data.study_path),
        "--arm",
        "treated",
        "--edge-policy",
        str(data.study_path.parent / "edge_policy.yaml"),
        "--check-report",
        str(data.report_path),
        "--seed",
        str(SEED),
        "--out-dir",
        str(tmp_path / "run"),
    ]
    assert main(arguments) == 0
    printed = capsys.readouterr().out
    payload = json.loads(printed[printed.index('{\n  "arm"') :])
    assert payload["status"] == "trained"
    assert sorted(payload["bundles"]) == ["natural_best", "shuffle_best"]
    assert (tmp_path / "run" / "result" / "study_run.json").is_file()


# -- the datasets ---------------------------------------------------------------


@pytest.fixture(scope="module")
def treatment(data) -> ts.TrainingTreatment:
    settings = ep.load_treatment_settings(SILENCE / "edge_policy.yaml", sample_rate_hz=SR)
    return ts.TrainingTreatment(data.pool(), settings, SEED)


def _spectrograms(rows, spec, num_workers: int, **kwargs: Any) -> list[dict[str, Any]]:
    dataset = MelDataset(rows, spec, seed=SEED, **kwargs)
    dataset.set_epoch(1)
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=num_workers)
    return list(loader)


def test_workers_do_not_change_the_treated_windows(data, treatment):
    spec = MelSpec()
    one = _spectrograms(data.train, spec, 0, window_fn=treatment)
    two = _spectrograms(data.train, spec, 2, window_fn=treatment)
    for a, b in zip(one, two, strict=True):
        assert a["clip_id"] == b["clip_id"] and a["short_core"] == b["short_core"]
        assert torch.equal(a["spectrogram"], b["spectrogram"])
    assert any(item["short_core"] for item in one)
    first = compute_norm_stats(data.train, spec, seed=SEED, window_fn=treatment)
    again = compute_norm_stats(data.train, spec, seed=SEED, window_fn=treatment)
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])


def test_the_treated_item_is_the_treated_window_and_takes_no_label(data, treatment):
    spec = MelSpec()
    swapped = [
        {**x, "label": "spoof" if x["label"] == "bonafide" else "bonafide"} for x in data.train
    ]
    mel = spec.transform()
    for row, other in zip(
        _spectrograms(data.train, spec, 0, window_fn=treatment),
        _spectrograms(swapped, spec, 0, window_fn=treatment),
        strict=True,
    ):
        assert torch.equal(row["spectrogram"], other["spectrogram"])
        assert row["short_core"] == other["short_core"]
    for found, item in zip(
        data.train, _spectrograms(data.train, spec, 0, window_fn=treatment), strict=True
    ):
        window, _ = treatment(_decode(found), found["clip_id"], 1)
        expected = torch.log(mel(torch.from_numpy(window)).clamp(min=1e-9))
        assert torch.equal(item["spectrogram"][0], expected)


def test_the_statistics_come_from_treated_windows(data, treatment):
    spec = MelSpec()
    mel = spec.transform()
    frames = torch.cat(
        [
            torch.log(
                mel(torch.from_numpy(treatment(_decode(x), x["clip_id"], 0)[0])).clamp(min=1e-9)
            )
            for x in data.train
        ],
        dim=1,
    ).double()
    mean, std = compute_norm_stats(data.train, spec, seed=SEED, window_fn=treatment)
    torch.testing.assert_close(mean, frames.mean(dim=1).float())
    torch.testing.assert_close(std, frames.std(dim=1, unbiased=False).float())
    natural, _ = compute_norm_stats(data.train, spec, seed=SEED)
    assert not torch.allclose(mean, natural)


def _lengths(data, **kwargs: Any) -> list[int]:
    seen: list[int] = []

    def augment(waveform: np.ndarray, clip_id: str) -> np.ndarray:
        seen.append(waveform.size)
        return waveform

    _spectrograms(data.train, MelSpec(), 0, augment_fn=augment, **kwargs)
    return seen


def test_augmentation_runs_on_the_window_when_treated_and_on_the_clip_when_not(data, treatment):
    assert set(_lengths(data, window_fn=treatment)) == {LENGTH}
    assert _lengths(data) == [_decode(x).size for x in data.train]


@pytest.mark.parametrize(
    "change, outcome", [(0, False), (1, True), (-1, True), (-320, True), (-321, None)]
)
def test_an_augmented_window_keeps_its_length(data, treatment, change, outcome):
    def augment(waveform: np.ndarray, clip_id: str) -> np.ndarray:
        if change >= 0:
            return np.concatenate([waveform, np.zeros(change, dtype=np.float32)])
        return waveform[:change]

    def items() -> list[dict[str, Any]]:
        return _spectrograms(
            data.train[:2], MelSpec(), 0, augment_fn=augment, window_fn=treatment
        )

    if outcome is None:
        with pytest.raises(ValueError, match="augmentation returned"):
            items()
        return
    found = items()
    assert [item["length_fixed"] for item in found] == [outcome, outcome]
    assert {item["spectrogram"].shape for item in found} == {(1, 64, 401)}


def test_a_window_fn_is_for_training(data, treatment):
    with pytest.raises(ValueError, match="training=True"):
        MelDataset(data.train, MelSpec(), training=False, window_fn=treatment)
