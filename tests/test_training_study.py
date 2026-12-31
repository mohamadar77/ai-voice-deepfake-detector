"""The E1 and E2 study runs without PyTorch (WP4, #84). Made-up audio."""

from __future__ import annotations

import inspect
import json
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from voice_detector import edge_policy as ep
from voice_detector import silence_probes as sp
from voice_detector import training_study as ts
from voice_detector.crop_policy import crop_rng
from voice_detector.silence_store import ProbeRefused

pytest.importorskip("librosa")

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "configs" / "silence" / "cnn_study_e1e2.yaml"
BASE = ROOT / "configs" / "cnn_study.yaml"
TREATMENT = ROOT / "configs" / "silence" / "edge_policy.yaml"
CHECK = ROOT / "configs" / "silence" / "check_treatment.yaml"
PROBES_V3 = ROOT / "configs" / "silence" / "probes_e1e2.yaml"
ROBUSTNESS = ROOT / "configs" / "robustness_spec.yaml"

SR = 16000
LENGTH = 64000
SEED = 20261004
RESERVATION = "c" * 64
ROWS_SHA256 = "r" * 64


def refused(reason: str, call: Callable[..., Any], *args: Any, **kwargs: Any) -> ProbeRefused:
    with pytest.raises(ProbeRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.reason == reason, caught.value.details
    return caught.value


def speech(lead: float, core: float, trail: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, 1e-4, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * (200 + seed % 7 * 20) * np.arange(b) / SR)
    return wave.astype(np.float32)


def row(clip_id: str, label: str, attack: str | None = None, split: str = "development") -> dict:
    found = {"clip_id": clip_id, "label": label, "official_split": split, "speaker_id": "s"}
    if split == "development":
        found["development_role"] = "select"
    if attack:
        found["attack_id"] = attack
    return found


def select_rows() -> list[dict]:
    rows = [row(f"b{i:02d}", "bonafide") for i in range(8)]
    return rows + [row(f"{a}_{i:02d}", "spoof", a) for a in ("A01", "A02") for i in range(6)]


def select_wave(found: dict) -> np.ndarray:
    number = int(found["clip_id"][-2:])
    if found["clip_id"] in ("b01", "A01_01"):
        return speech(2.0, 0.2, 2.0, number)  # short core
    if number in (2, 3, 4):
        return speech(0.0, 1.5, 0.0, number)  # no edges, so a swap between two changes nothing
    return speech(0.2 + 0.05 * number, 1.0 + 0.3 * number, 0.3, number)


def train_rows() -> list[dict]:
    rows = [row(f"t{i:02d}", "bonafide", split="train") for i in range(4)]
    return rows + [row(f"ts{i:02d}", "spoof", "A01", split="train") for i in range(2)]


def train_wave(found: dict) -> np.ndarray:
    return speech(0.8, 1.0, 0.8, int(found["clip_id"][-2:]))


@pytest.fixture(scope="module")
def treatment_settings() -> ep.TreatmentSettings:
    return ep.load_treatment_settings(TREATMENT, sample_rate_hz=SR)


@pytest.fixture(scope="module")
def pool(treatment_settings) -> ep.RoomTonePool:
    bonafide = [r for r in train_rows() if r["label"] == "bonafide"]
    return ep.build_room_tone_pool(
        bonafide, train_wave, label="bonafide", settings=treatment_settings
    )


# -- the study file ------------------------------------------------------------


def write_study(folder: Path, change: Callable[[dict], None] = lambda raw: None) -> Path:
    """A copy of the committed study, small enough for the made-up rows."""

    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(TREATMENT, folder / "edge_policy.yaml")
    shutil.copy(CHECK, folder / ts.CHECK_SETTINGS_NAME)
    raw = yaml.safe_load(STUDY.read_text(encoding="utf-8"))
    raw["base"] = str(BASE)
    shuffle = raw["selection"]["shuffle"]
    shuffle["spoof_per_attack"] = 4
    shuffle["expected_subset_sha256"] = sp.subset_hash(
        sp.draw_subset_rows(select_rows(), spoof_per_attack=4, seed=20261228)
    )
    change(raw)
    path = folder / "cnn_study_e1e2.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_the_committed_study_is_the_declared_one():
    study = ts.load_study(STUDY)
    assert study.seeds == (20261004, 20261005, 20261006)
    assert dict(study.max_epochs) == {"clean": 20, "augmented": 10}
    assert (study.patience, study.donor_seed) == (5, 20261230)
    assert study.edge_policy_path == TREATMENT and study.base_path == BASE
    assert set(yaml.safe_load(STUDY.read_text(encoding="utf-8"))) == set(ts._TOP_KEYS)


def test_the_shuffle_metric_reads_what_e0_read():
    """Training never opens the probe settings; this test holds the copied values equal."""

    probes = sp.load_probe_settings(PROBES_V3, sample_rate_hz=SR)
    study = ts.load_study(STUDY)
    assert study.membership_seed == probes.edge.seed
    assert study.spoof_per_attack == probes.spoof_per_attack
    cut = ep.load_treatment_settings(study.edge_policy_path, sample_rate_hz=SR)
    for name in (
        "top_db",
        "frame_length",
        "hop_length",
        "min_core_seconds",
        "crossfade_seconds",
    ):
        assert getattr(cut, name) == getattr(probes.edge, name), name


def test_the_family_sets_max_epochs_and_leaves_the_base_alone():
    study = ts.load_study(STUDY)
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    assert study.study_config("augmented")["training"]["max_epochs"] == 10
    assert study.study_config("clean") == base
    assert study.base == base


def _set(*keys: str, value: Any) -> Callable[[dict], None]:
    def change(raw: dict) -> None:
        for key in keys[:-1]:
            raw = raw[key]
        raw[keys[-1]] = value

    return change


def _drop(*keys: str) -> Callable[[dict], None]:
    def change(raw: dict) -> None:
        for key in keys[:-1]:
            raw = raw[key]
        del raw[keys[-1]]

    return change


@pytest.mark.parametrize(
    "change",
    [
        _set("extra", value=1),
        _drop("budget"),
        _set("arms", "control", "edge_policy", value="edge_policy.yaml"),
        _set("arms", "treated", "edge_policy", value="../edge_policy.yaml"),
        _set("arms", "treated", "extra", value=1),
        _set("families", "clean", "max_epochs", value="20"),
        _set("families", "augmented", "max_epochs", value=0),
        _set("families", "augmented", "patience", value=5),
        _set("selection", "patience", value=4),
        _set("selection", "natural", "role", value="threshold"),
        _set("selection", "natural", "extra", value=1),
        _set("selection", "shuffle", "extra", value=1),
        _set("selection", "shuffle", "metric", value="roc_auc"),
        _set("selection", "shuffle", "bonafide", value=500),
        _set("selection", "shuffle", "cut", value="probes_e1e2.yaml"),
        _set("selection", "shuffle", "expected_subset_sha256", value="abc"),
        _drop("selection", "shuffle", "donor_seed"),
        _set("selection", "shuffle", "donor_seed", value=20261228),
        _set("selection", "shuffle", "donor_seed", value=20261005),
        _set("selection", "shuffle", "donor_seed", value=True),
        _set("seeds", value=[]),
        _set("seeds", value=[1, 1]),
        _set("seeds", value=["20261004"]),
        _set("budget", "max_runs", value=14.5),
        _set("base", value="edge_policy.yaml"),
        _set("version", value="cnn-study-v3"),
    ],
)
def test_a_study_file_with_a_wrong_key_or_value_is_refused(tmp_path, change):
    refused("study_invalid", ts.load_study, write_study(tmp_path, change))


def test_the_base_must_be_the_phase1_study(tmp_path):
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    other = tmp_path / "base.yaml"
    other.write_text(yaml.safe_dump({**base, "version": "cnn-study-v9"}), encoding="utf-8")
    path = write_study(tmp_path / "silence", _set("base", value=str(other)))
    assert "base must be" in refused("study_invalid", ts.load_study, path).details["detail"]


def test_a_key_given_twice_is_refused(tmp_path):
    path = write_study(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "declared_on: x\n", encoding="utf-8")
    assert "duplicate key" in refused("study_invalid", ts.load_study, path).details["detail"]


@pytest.mark.parametrize(
    "text, version",
    [
        ("version: cnn-study-v1", ts.PHASE1_STUDY_VERSION),
        ("mel: {}", ts.PHASE1_STUDY_VERSION),
        ("version: cnn-study-v2", ts.STUDY_VERSION),
    ],
)
def test_the_version_picks_the_recipe(tmp_path, text, version):
    path = tmp_path / "study.yaml"
    path.write_text(text, encoding="utf-8")
    assert ts.study_version(path) == version


def test_an_unknown_study_version_is_refused(tmp_path):
    path = tmp_path / "study.yaml"
    path.write_text("version: cnn-study-v9", encoding="utf-8")
    refused("study_invalid", ts.study_version, path)


# -- the treatment -------------------------------------------------------------


@pytest.mark.parametrize("seconds", [1.0, 6.0])
def test_the_training_window_is_treat_window(pool, treatment_settings, seconds):
    clip = speech(0.3, seconds, 0.3)
    treatment = ts.TrainingTreatment(pool, treatment_settings, SEED)
    window, short_core = treatment(clip, "c", 3)
    expected = ep.treat_window(clip, ep.training_rng(SEED, "c", 3), pool, treatment_settings)
    assert not short_core and window.size == LENGTH
    np.testing.assert_array_equal(window, expected.window)


def test_the_treatment_takes_no_label(pool, treatment_settings):
    signature = inspect.signature(ts.TrainingTreatment.__call__)
    assert list(signature.parameters) == ["self", "waveform", "clip_id", "epoch"]


@pytest.mark.parametrize("seconds", [1.0, 9.0])
def test_a_short_core_is_the_crop_v2_window(pool, treatment_settings, seconds):
    clip = speech(seconds, 0.2, seconds)
    window, short_core = ts.TrainingTreatment(pool, treatment_settings, SEED)(clip, "c", 2)
    unit, offset = ep.natural_unit(clip, crop_rng(SEED, "c", 2), LENGTH)
    assert short_core and window.size == LENGTH
    np.testing.assert_array_equal(window, ep.tile_to(unit, LENGTH))
    if clip.size > LENGTH:
        np.testing.assert_array_equal(window, clip[offset : offset + LENGTH])


def test_windows_change_by_epoch_and_repeat_by_seed(pool, treatment_settings):
    clip = speech(0.3, 6.0, 0.3)
    treatment = ts.TrainingTreatment(pool, treatment_settings, SEED)
    first, _ = treatment(clip, "c", 0)
    assert not np.array_equal(first, treatment(clip, "c", 1)[0])
    other = ts.TrainingTreatment(pool, treatment_settings, SEED + 1)
    assert not np.array_equal(first, other(clip, "c", 0)[0])
    copy = pickle.loads(pickle.dumps(treatment))  # what a DataLoader worker gets
    np.testing.assert_array_equal(first, copy(clip, "c", 0)[0])


def run_of(arm: str, pool_sha256: str | None, settings: ep.TreatmentSettings) -> Any:
    return SimpleNamespace(
        arm=arm,
        treatment=settings,
        expected_pool_sha256=pool_sha256,
        seed=SEED,
        edge_policy_sha256="e" * 64,
    )


def test_the_control_arm_has_no_treatment(treatment_settings):
    def decode(_: dict) -> np.ndarray:
        pytest.fail("the control arm decoded audio for a pool")

    run = run_of("control", None, treatment_settings)
    assert ts.build_treatment(run, train_rows(), decode) == (None, None)


def test_the_pool_is_train_bona_fide_and_the_checked_one(pool, treatment_settings):
    seen: list[str] = []

    def decode(found: dict) -> np.ndarray:
        seen.append(found["clip_id"])
        return train_wave(found)

    run = run_of("treated", pool.sha256, treatment_settings)
    treatment, info = ts.build_treatment(run, train_rows(), decode)
    assert sorted(seen) == ["t00", "t01", "t02", "t03"]
    assert treatment.run_seed == SEED
    assert info == {
        "version": "edge-policy-v1",
        "sha256": "e" * 64,
        "pool_sha256": pool.sha256,
        "pool_segments": len(pool),
        "pool_seconds": pool.provenance["total_seconds"],
    }
    refused(
        "pool_mismatch",
        ts.build_treatment,
        run_of("treated", "0" * 64, treatment_settings),
        train_rows(),
        train_wave,
    )


def test_a_development_row_never_reaches_the_pool(treatment_settings):
    rows = [*train_rows(), row("d00", "bonafide")]
    run = run_of("treated", None, treatment_settings)
    error = refused("pool_rows_invalid", ts.build_treatment, run, rows, train_wave)
    assert "train partition" in error.details["detail"]


def test_audio_that_fails_its_checksum_is_refused_not_raised(treatment_settings):
    def decode(_: dict) -> np.ndarray:
        raise ProbeRefused("checksum_mismatch", detail="changed")

    run = run_of("treated", None, treatment_settings)
    refused("checksum_mismatch", ts.build_treatment, run, train_rows(), decode)


# -- the shuffle metric --------------------------------------------------------


def test_the_shuffle_set_is_probe_devs_shuffle_test(tmp_path, treatment_settings):
    """Same donors, same edits: the only difference from E0 is the donor seed."""

    study = ts.load_study(write_study(tmp_path))
    built = ts.build_shuffle_set(select_rows(), study, treatment_settings, select_wave)

    probes = sp.load_probe_settings(PROBES_V3, sample_rate_hz=SR)
    edge = SimpleNamespace(**{**vars(probes.edge), "seed": study.donor_seed})
    edge.samples = probes.edge.samples
    subset = [r for r in select_rows() if r["clip_id"] in {x["clip_id"] for x in built.rows}]
    facts = {
        r["clip_id"]: SimpleNamespace(
            short_core=not ep.cut_edges(select_wave(r), probes.edge).usable
        )
        for r in subset
    }
    donors = sp.draw_donors(subset, facts, SimpleNamespace(edge=edge), "shuffle-test")
    context = sp.ConditionContext(
        SimpleNamespace(edge=probes.edge),
        {},
        select_wave,
        {r["clip_id"]: r for r in subset},
        donors={"shuffle-test": donors},
    )
    skipped = {"short_core": 0, "no_edges": 0}
    for found in subset:
        edited, how = sp.edit_clip("shuffle-test", found, select_wave(found), context)
        if edited is None:
            skipped[how] += 1
            edited = select_wave(found)
        np.testing.assert_array_equal(built.load(found), edited, err_msg=found["clip_id"])
    assert built.donor_sha256 == sp.donor_hash(donors)
    assert built.subset_sha256 == study.expected_subset_sha256
    assert dict(built.skipped) == skipped
    assert skipped["short_core"] and skipped["no_edges"]


def test_another_subset_is_refused(tmp_path, treatment_settings):
    study = ts.load_study(write_study(tmp_path))
    rows = select_rows()[1:]  # one bona fide clip short
    refused("subset_mismatch", ts.shuffle_subset, rows, study)


# -- checkpoint choices --------------------------------------------------------


def run_choices(
    natural: list[float], shuffle: list[float] | None, *, patience: int = 3, max_epochs: int = 20
) -> ts.EpochChoices:
    choices = ts.EpochChoices(patience, max_epochs)
    for i, eer in enumerate(natural[:max_epochs]):
        choices.update(eer, None if shuffle is None else shuffle[i])
        if choices.patience_reached:
            break
    return choices


def phase1_rule(eers: list[float], patience: int) -> tuple[int, int]:
    """The loop ``train_cnn`` had before the two metrics."""

    best, best_epoch, without, epochs = float("inf"), -1, 0, 0
    for i, eer in enumerate(eers):
        epochs = i + 1
        if eer < best:
            best, best_epoch, without = eer, i + 1, 0
        else:
            without += 1
        if without >= patience:
            break
    return best_epoch, epochs


def test_with_one_metric_it_is_the_phase1_rule():
    rng = np.random.default_rng(0)
    for _ in range(300):
        eers = [float(v) for v in rng.integers(0, 6, size=12)]  # many ties
        choices = run_choices(eers, None, max_epochs=12)
        assert (choices.natural_epoch, choices.epochs_run) == phase1_rule(eers, 3), eers


def test_natural_best_freezes_while_the_shuffle_metric_goes_on():
    natural = [0.5, 0.4, 0.45, 0.45, 0.45, 0.3, 0.45, 0.45, 0.45, 0.45]
    shuffle = [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.26, 0.27, 0.28, 0.29]
    choices = run_choices(natural, shuffle)
    record = choices.selection_record()
    # Phase 1 would have stopped at epoch 5 and kept epoch 2: epoch 6 does not move it.
    assert (record["natural_best_epoch"], record["natural_stopped_at"]) == (2, 5)
    assert record["shuffle_best_epoch"] == 6
    # The late natural improvement still counts towards going on.
    assert (record["stopped_at"], record["stop_reason"]) == (9, "patience")


def test_the_run_stops_only_when_neither_metric_improved():
    natural = [0.5] + [0.6] * 11
    shuffle = [0.5, 0.6, 0.4, 0.6, 0.3, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    assert run_choices(natural, shuffle).epochs_run == 8
    assert run_choices(shuffle, natural).epochs_run == 8


def test_the_epoch_cap_flags_a_best_at_the_last_epoch():
    falling = [1.0 - i / 100 for i in range(10)]
    choices = run_choices(falling, [0.5] + [0.6] * 9, max_epochs=10)
    record = choices.selection_record()
    assert (record["stopped_at"], record["stop_reason"]) == (10, "max_epochs")
    assert record["possibly_unconverged"] == {"natural_best": True, "shuffle_best": False}
    assert record["same_epoch"] is False


def test_both_choices_can_be_one_epoch_and_ties_keep_the_earlier():
    record = run_choices([0.5, 0.3, 0.3], [0.5, 0.2, 0.2]).selection_record()
    assert (record["natural_best_epoch"], record["shuffle_best_epoch"]) == (2, 2)
    assert record["same_epoch"] is True


# -- the gates -----------------------------------------------------------------


def clean_state(changed: tuple[str, ...] = ()) -> Callable[[], Any]:
    return lambda: SimpleNamespace(commit="abc123", changed=changed, root=None)


def write_report(folder: Path, **change: Any) -> Path:
    report = {
        "schema_version": "check-treatment-report-v1",
        "status": "complete",
        "passed": True,
        "provenance": {
            "treatment_version": "edge-policy-v1",
            "git_commit": "abc123",
            "code_state_after_scoring": {"commit": "abc123", "clean": True},
            "settings_sha256": {
                "edge_policy": ts._sha256(TREATMENT),
                "check_treatment": ts._sha256(CHECK),
                "reservation": RESERVATION,
                "robustness_spec": ts._sha256(ROBUSTNESS),
                "cnn_study": ts._sha256(BASE),
                "catalog_rows": ROWS_SHA256,
            },
            "pool": {"sha256": "p" * 64},
        },
    }
    for dotted, value in change.items():
        *path, last = dotted.split("__")
        section = report
        for key in path:
            section = section[key]
        section[last] = value
    target = folder / "check_report.json"
    target.write_text(json.dumps(report), encoding="utf-8")
    return target


def gates(tmp_path: Path, **change: Any) -> ts.StudyRun:
    study = change.pop("study", None) or write_study(tmp_path / "silence")
    arguments: dict[str, Any] = {
        "arm": "treated",
        "seed": SEED,
        "augmented": False,
        "edge_policy_path": study.parent / "edge_policy.yaml",
        "robustness_path": ROBUSTNESS,
        "out_dir": tmp_path / "run",
        "select_rows": select_rows(),
        "reservation_sha256": RESERVATION,
        "catalog_rows_sha256": ROWS_SHA256,
        "code_state": clean_state(),
        "is_tracked": lambda *_: True,
    }
    arguments.update(change)
    if "check_report_path" not in arguments:
        arguments["check_report_path"] = write_report(tmp_path)
    return ts.preflight(study, **arguments)


def test_a_passing_run_claims_its_folder(tmp_path):
    run = gates(tmp_path)
    marker = json.loads((run.out_dir / ts.STARTED_NAME).read_text(encoding="utf-8"))
    assert marker["git_commit"] == run.commit == "abc123"
    assert (marker["arm"], marker["family"], marker["seed"]) == ("treated", "clean", SEED)
    assert marker["study_sha256"] == run.study.sha256
    assert run.expected_pool_sha256 == "p" * 64
    assert run.bundle_name("shuffle_best") == "cnn_treated_clean_20261004_shuffle_best"
    refused("run_folder_taken", gates, tmp_path)


def test_a_folder_that_holds_anything_is_not_claimed(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "earlier.pt").write_bytes(b"x")
    refused("run_folder_taken", gates, tmp_path)
    assert not (tmp_path / "run" / ts.STARTED_NAME).exists()


def test_the_control_arm_takes_no_edge_policy(tmp_path):
    run = gates(tmp_path, arm="control", edge_policy_path=None)
    assert run.expected_pool_sha256 is None
    refused("edge_policy_invalid", gates, tmp_path, arm="control", out_dir=tmp_path / "other")


@pytest.mark.parametrize("path", [None, PROBES_V3, TREATMENT])
def test_the_treated_arm_needs_the_studys_own_edge_policy(tmp_path, path):
    refused("edge_policy_invalid", gates, tmp_path, edge_policy_path=path)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "reason, change",
    [
        ("seed_not_declared", {"seed": 20261007}),
        ("seed_not_declared", {"seed": 20261228}),
        ("tracked_files_changed", {"code_state": clean_state(("configs/x.yaml",))}),
        ("tracked_files_changed", {"code_state": clean_state(None)}),
        ("settings_not_tracked", {"is_tracked": lambda *_: False}),
        ("subset_mismatch", {"select_rows": select_rows()[1:]}),
        ("check_report_invalid", {"reservation_sha256": "d" * 64}),
    ],
)
def test_a_refused_run_leaves_no_folder(tmp_path, reason, change):
    refused(reason, gates, tmp_path, **change)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "check-treatment-report-v0"},
        {"status": "smoke"},
        {"passed": False},
        {"passed": 1},
        {"provenance__treatment_version": "edge-policy-v0"},
        {"provenance__git_commit": "older"},
        {"provenance__code_state_after_scoring": None},
        {"provenance__code_state_after_scoring__commit": "moved"},
        {"provenance__code_state_after_scoring__clean": False},
        {"provenance__code_state_after_scoring__clean": 1},
        {"provenance__settings_sha256__edge_policy": "0" * 64},
        {"provenance__settings_sha256__check_treatment": "0" * 64},
        {"provenance__settings_sha256__robustness_spec": "0" * 64},
        {"provenance__settings_sha256__cnn_study": "0" * 64},
        {"provenance__settings_sha256__catalog_rows": "0" * 64},
        {"provenance__settings_sha256__catalog_rows": None},
        {"provenance__pool": {}},
    ],
)
def test_a_check_report_that_did_not_pass_these_settings_is_refused(tmp_path, change):
    report = write_report(tmp_path, **change)
    refused("check_report_invalid", gates, tmp_path, check_report_path=report)


def test_the_report_check_treatment_writes_opens_the_gate(tmp_path, monkeypatch):
    """The gate reads the keys a real report holds, and only at its own commit."""

    pytest.importorskip("sklearn")
    from test_check_treatment import CLEAN, Env
    from test_check_treatment import ROBUSTNESS as CT_ROBUSTNESS
    from test_check_treatment import STUDY as CT_STUDY

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    env = Env(tmp_path)
    env.run()
    report = json.loads(env.report.read_text(encoding="utf-8"))
    report["passed"] = True  # made-up audio need not pass; the keys are the point
    env.report.write_text(json.dumps(report), encoding="utf-8")
    arguments = {
        "edge_policy_path": TREATMENT,
        "check_settings_path": CHECK,
        "reservation_sha256": ts._sha256(env.reservation),
        "robustness_path": CT_ROBUSTNESS,
        "base_study_path": CT_STUDY,
        # Recomputed the way train-cnn does, from the rows of the same catalog.
        "catalog_rows_sha256": ts.check_rows_sha256(env.rows),
    }
    _, pool_sha256 = ts.read_check_report(env.report, commit=CLEAN.commit, **arguments)
    assert pool_sha256 == report["provenance"]["pool"]["sha256"]
    refused("check_report_invalid", ts.read_check_report, env.report, commit="newer", **arguments)


def test_a_missing_check_report_is_refused(tmp_path):
    refused("check_report_invalid", gates, tmp_path, check_report_path=tmp_path / "none.json")


def test_a_window_that_is_not_the_cnns_is_refused_before_the_report(tmp_path):
    study = write_study(tmp_path / "silence")
    rule = yaml.safe_load(TREATMENT.read_text(encoding="utf-8"))
    rule["window_seconds"] = 3.0
    (study.parent / "edge_policy.yaml").write_text(yaml.safe_dump(rule), encoding="utf-8")
    error = refused(
        "edge_policy_invalid", gates, tmp_path, study=study, check_report_path=tmp_path / "none"
    )
    assert "window_seconds" in error.details["detail"]


@pytest.mark.parametrize("short, passes", [(0, True), (320, True), (321, False)])
def test_the_codec_must_keep_the_window(tmp_path, monkeypatch, short, passes):
    from voice_detector import augmentation

    def codec(waveform: np.ndarray, **_: Any) -> Any:
        assert waveform.size == LENGTH
        return SimpleNamespace(waveform=waveform[: waveform.size - short])

    monkeypatch.setattr(augmentation, "codec_transform", codec)
    if passes:
        run = gates(tmp_path, augmented=True)
        assert run.family == "augmented" and run.robustness_sha256
    else:
        refused("codec_unusable", gates, tmp_path, augmented=True)
        assert not (tmp_path / "run").exists()


def test_a_missing_ffmpeg_is_refused(tmp_path, monkeypatch):
    from voice_detector import augmentation

    def codec(*_: Any, **__: Any) -> Any:
        raise augmentation.TransformationError("ffmpeg not found on PATH")

    monkeypatch.setattr(augmentation, "codec_transform", codec)
    refused("codec_unusable", gates, tmp_path, augmented=True)


def test_the_gates_and_the_metric_never_open_the_probe_settings(
    tmp_path, monkeypatch, treatment_settings
):
    import builtins
    import io

    real = builtins.open
    opened: list[str] = []

    def spy(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    run = gates(tmp_path)
    ts.build_shuffle_set(select_rows(), run.study, treatment_settings, select_wave)
    assert any(name.endswith("edge_policy.yaml") for name in opened)
    assert not any("probes" in Path(name).name for name in opened)
