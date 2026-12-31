"""``check-treatment`` (design 6.1, revision 2 section 3.1, #84). Made-up audio only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from test_eval_cli import full_manifest_rows
from test_silence_probes import CLEAN, ROOT, refused, write_catalog

from voice_detector import check_treatment as ct
from voice_detector import edge_policy as ep
from voice_detector import reservation as r
from voice_detector.cli import main
from voice_detector.crop_policy import crop_rng
from voice_detector.exploration import TrimSettings
from voice_detector.manifest import CodeState, read_manifest_sqlite, write_manifest_sqlite

pytest.importorskip("librosa")
pytest.importorskip("sklearn")

SETTINGS = ROOT / "configs" / "silence" / "check_treatment.yaml"
TREATMENT = ROOT / "configs" / "silence" / "edge_policy.yaml"
ROBUSTNESS = ROOT / "configs" / "robustness_spec.yaml"
STUDY = ROOT / "configs" / "cnn_study.yaml"
SR = 16000
LENGTH = 64000


@pytest.fixture(autouse=True)
def state_home(tmp_path, monkeypatch):
    """Attempt records go to a folder of the test, never the user's."""

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "state"


def speech(lead: float, core: float, trail: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, 1e-4, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * 220 * np.arange(b) / SR)
    return wave.astype(np.float32)


def synth(row: dict[str, Any]) -> np.ndarray:
    seed = int.from_bytes(row["clip_id"].encode()[-6:], "big") % 2**32
    rng = np.random.default_rng(seed)
    core = 0.2 if seed % 23 == 0 else rng.uniform(0.6, 5.0)
    return speech(rng.uniform(0.0, 0.8), core, rng.uniform(0.0, 0.5), seed)


def settings() -> ct.CheckSettings:
    return ct.load_check_settings(SETTINGS)


def treatment() -> ep.TreatmentSettings:
    return ep.load_treatment_settings(TREATMENT, sample_rate_hz=SR)


# -- settings ----------------------------------------------------------------


def test_the_committed_values_are_the_recorded_ones():
    loaded = settings()
    assert loaded.run_seeds == (20261004, 20261005) and loaded.epochs == (0, 1, 2, 3, 4)
    assert loaded.trim_top_db == (20.0, 40.0)
    assert (loaded.lr_c, loaded.lr_solver, loaded.lr_max_iter, loaded.lr_class_weight) == (
        1.0,
        "lbfgs",
        1000,
        "balanced",
    )
    assert loaded.share_auc == (0.45, 0.55) and loaded.length_auc == (0.35, 0.65)
    assert (loaded.eer_pooled, loaded.eer_attack) == (0.42, 0.35)


@pytest.mark.parametrize(
    "key, value",
    [
        ("version", "v2"),
        ("limits", {"share_auc": [0.45, 0.55]}),
        ("run_seeds", [1, 1]),
        ("extra", 1),
    ],
)
def test_other_settings_are_refused(tmp_path, key, value):
    raw = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    raw[key] = value
    path = tmp_path / "check_treatment.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    refused("check_settings_invalid", ct.load_check_settings, path)


# -- the values of one window (revision 2 section 3.1) -----------------------


@pytest.mark.parametrize(
    "lead, trail, unit", [(100, 50, 1000), (0, 300, 999), (640, 0, 1111), (10, 10, 64000)]
)
def test_tiled_edges_count_every_copy_and_the_partial_one(lead, trail, unit):
    mask = np.zeros(unit, dtype=int)
    mask[:lead] = 1
    mask[unit - trail :] = 2
    tiled = ep.tile_to(mask, LENGTH)
    assert ct.tiled_edges(lead, trail, unit, LENGTH) == (
        int((tiled == 1).sum()),
        int((tiled == 2).sum()),
    )


def test_the_five_values():
    values = ct.share_values(8000, 4000, 32000, LENGTH, True)
    assert values == (0.25, 0.125, 0.375, 2.0, 1.0)


def test_a_unit_the_trim_keeps_whole_has_no_edge_share():
    quiet = speech(1.0, 0.1, 1.0)  # under 0.3 s would remain
    assert ct.trim_edges(quiet, TrimSettings(20.0, 0.3), SR) == (0, 0, True)
    lead, trail, kept = ct.trim_edges(speech(1.0, 1.0, 1.0), TrimSettings(20.0, 0.3), SR)
    assert lead > 0 and trail > 0 and not kept


def pool() -> ep.RoomTonePool:
    rng = np.random.default_rng(3)
    return ep.RoomTonePool(
        [rng.normal(0, 1e-4, 9000).astype(np.float32)], sha256="0" * 64, fade=160
    )


def test_a_treated_window_is_the_training_function_with_the_training_seed():
    clip = speech(0.5, 1.5, 0.5)
    window, short = ct.training_window(clip, "a", 20261004, 2, pool(), treatment())
    expected = ep.treat_window(clip, ep.training_rng(20261004, "a", 2), pool(), treatment())
    assert not short and window.cut_at_edge == expected.record.cut_at_edge
    np.testing.assert_array_equal(window.unit, expected.unit)


def test_a_short_core_is_the_natural_clip():
    clip = speech(0.5, 0.2, 0.5)
    window, short = ct.training_window(clip, "a", 1, 0, pool(), treatment())
    assert short and window.unit is clip and not window.cut_at_edge


def test_a_long_short_core_clip_is_cut_only_if_the_crop_cuts_the_core():
    clip = speech(2.0, 0.25, 4.0)
    cut = ep.cut_edges(clip, treatment())
    first, last = cut.lead.size, cut.lead.size + cut.core.size
    assert cut.core.size < treatment().samples(0.3)
    seen = set()
    for epoch in range(200):  # enough for some crops to end inside the core
        window, short = ct.training_window(clip, "a", 1, epoch, pool(), treatment())
        start = int(crop_rng(1, "a", epoch).integers(0, clip.size - LENGTH + 1))
        expected = first < start < last or first < start + LENGTH < last
        assert short and window.unit.size == LENGTH and window.cut_at_edge == expected
        seen.add(expected)
    assert seen == {True, False}


# -- AUCs, the baseline and the pass rule ------------------------------------


def measured(n: int = 40, *, shift: float = 0.0, seed: int = 0) -> ct.Measured:
    """Values drawn alike for both classes, ``shift`` added to the attack's."""

    rng = np.random.default_rng(seed)
    groups = np.array(["bonafide", "A01"] * (n // 2))
    values = rng.random((n, 2, 5, 2, 5))
    values[groups == "A01"] += shift
    blank = np.zeros((n, 2, 5))
    return ct.Measured(
        groups=groups,
        values=values,
        recorded=values[:, :, :, 0],
        detected=np.full((n, 2, 5, 2), np.nan),
        kept_whole=np.zeros((n, 2, 5, 2), dtype=bool),
        treated_sound=np.full((n, 2, 5, 2, 5), np.nan),
        natural_sound=np.full((n, 2, 5), np.nan),
        level_gap=np.full((n, 2, 5), np.nan),
        level_peak=np.full((n, 2, 5), np.nan),
        peak=blank,
        segments=blank,
        looped=blank,
        short_core=np.zeros(n, dtype=bool),
    )


def test_the_auc_is_taken_per_epoch_and_then_averaged():
    split = measured()
    bona, spoof = split.groups == "bonafide", split.groups == "A01"
    table = split.values[:, :, :, 0]
    table[:, 0, :, 0] = 0.0
    # Epoch 0 separates the classes fully; pooling all epochs would not give this mean.
    table[spoof, 0, 0, 0] = 1.0
    table[bona, 0, 1:, 0] = 5.0
    table[spoof, 0, 1:, 0] = 5.0
    entry = ct.value_aucs(split, table, "A01")["lead_share"][0]
    assert entry["per_epoch"] == [1.0, 0.5, 0.5, 0.5, 0.5]
    assert entry["mean"] == pytest.approx(0.6)


def test_the_baseline_fits_on_train_and_reports_each_attack():
    train, select = measured(200, shift=0.0), measured(100, shift=0.0, seed=1)
    out = ct.baseline(
        train, select, train.values[:, :, :, 0], select.values[:, :, :, 0], 0, settings()
    )
    assert set(out) == {"n_iter", "converged", "pooled", "A01"}
    assert len(out["pooled"]["per_epoch"]) == 5 and 0.3 < out["pooled"]["mean"] < 0.7
    told = measured(200, shift=3.0)
    apart = ct.baseline(told, told, told.values[:, :, :, 0], told.values[:, :, :, 0], 0, settings())
    assert apart["pooled"]["mean"] == 0.0


def by_cut(auc: dict[str, float] | None = None, eer: dict[str, float] | None = None):
    values = {name: [{"mean": 0.5}, {"mean": 0.5}] for name in ct.VALUES}
    for name, value in (auc or {}).items():
        values[name] = [{"mean": 0.5}, {"mean": value}]
    base = {"n_iter": 3, "converged": True, "pooled": {"mean": 0.5}, "A01": {"mean": 0.5}}
    for name, value in (eer or {}).items():
        base[name] = {"mean": value}
    return {"20dB": {"results": {"train": {"A01": values}}, "baseline": [base, base]}}


@pytest.mark.parametrize(
    "auc, eer",
    [
        ({"lead_share": 0.45, "trail_share": 0.55}, {}),
        ({"tiles": 0.35, "cut_at_edge": 0.65}, {}),
        ({}, {"pooled": 0.42, "A01": 0.35}),
    ],
)
def test_a_value_on_its_limit_passes(auc, eer):
    assert ct.failures(by_cut(auc, eer), settings()) == []


@pytest.mark.parametrize(
    "auc, eer, named",
    [
        ({"total_share": 0.4499999}, {}, "20dB/train/20261005/A01/total_share"),
        ({"lead_share": 0.5500001}, {}, "20dB/train/20261005/A01/lead_share"),
        ({"tiles": 0.3499999}, {}, "20dB/train/20261005/A01/tiles"),
        ({"cut_at_edge": 0.6500001}, {}, "20dB/train/20261005/A01/cut_at_edge"),
        ({}, {"pooled": 0.4199999}, "20dB/baseline/20261004/pooled"),
        ({}, {"A01": 0.3499999}, "20dB/baseline/20261004/A01"),
    ],
)
def test_a_value_outside_its_limit_fails(auc, eer, named):
    assert named in ct.failures(by_cut(auc, eer), settings())


# -- one run counts ----------------------------------------------------------


def record(state: str, commit: str = "c1", hashes: str = "h1", when: str = "1"):
    return {
        "state": state,
        "git_commit": commit,
        "settings_sha256": {"check_treatment": hashes},
        "started_at": when,
    }


def decide(records, reason=None, commit="c1", hashes="h1"):
    return ct.decide(records, reason, commit, {"check_treatment": hashes})


def test_the_first_run_scores():
    assert decide([]) is None


def test_an_attempt_that_stopped_early_needs_a_reason_and_the_same_settings():
    stopped = [record("started")]
    refused("check_reason_required", decide, stopped)
    refused("check_reason_required", decide, stopped, "   ")
    refused("check_settings_changed", decide, stopped, "crash", hashes="h2")
    assert decide(stopped, "crash", commit="c2") is None  # a code fix is allowed


def test_a_counted_run_is_shown_again_and_rerun_only_after_a_change():
    counted = [record("counted")]
    assert decide(counted) is counted[0]
    assert decide(counted, commit="c2") is counted[0]
    refused("check_already_counted", decide, counted, "try again")
    assert decide(counted, "the code did not follow 3.1", commit="c2") is None
    # A rerun that crashed does not make the count go away.
    later = [*counted, record("started", "c2", when="2")]
    assert decide(later) is counted[0]
    refused("check_already_counted", decide, later, "again")


# -- the command -------------------------------------------------------------


def reserved(*, all_attacks: bool = True, extra: int = 4) -> tuple[list[dict[str, Any]], bytes]:
    """The synthetic manifest with several train clips of every class, and its record."""

    rows = [dict(row) for row in full_manifest_rows()]
    train = {row["label"]: row for row in rows if row["official_split"] == "train"}
    attacks = [f"A0{n}" for n in range(1, 7)] if all_attacks else ["A01"]
    for i in range(extra):
        rows.append({**train["bonafide"], "clip_id": f"X_B_{i}"})
        rows += [{**train["spoof"], "clip_id": f"X_{a}_{i}", "attack_id": a} for a in attacks]
    spec = r.load_reservation_spec(ROOT / "configs" / "dev_reservation.yaml")
    plan = r.plan_reservation(rows, spec)
    record = r.build_reservation_record(plan)
    return [dict(row) for row in plan.rows], json.dumps(record).encode()


class Env:
    def __init__(self, tmp_path: Path, **kwargs: Any) -> None:
        tmp_path.mkdir(parents=True, exist_ok=True)
        rows, record_bytes = reserved(**kwargs)
        self.rows = rows
        self.tmp = tmp_path
        self.reservation = tmp_path / "reservation.json"
        self.reservation.write_bytes(record_bytes)
        self.manifest_dir = tmp_path / "manifest"
        write_catalog(self.manifest_dir, rows)
        self.decoded: list[dict[str, Any]] = []

    def inputs(self, **changes: Any) -> ct.CheckInputs:
        values = dict(
            settings_path=SETTINGS,
            edge_policy_path=TREATMENT,
            manifest_dir=self.manifest_dir,
            reservation_path=self.reservation,
            report_path=self.tmp / "out" / "check.json",
            robustness_spec_path=ROBUSTNESS,
            study_config_path=STUDY,
        )
        return ct.CheckInputs(**{**values, **changes})

    def preflight(self, inputs: ct.CheckInputs, state: Any = CLEAN) -> ct.Ready:
        return ct.preflight(
            inputs,
            code_state=lambda: state,
            path_exists=lambda _: True,
            is_tracked=lambda *_: True,
        )

    def decode(self, row: dict[str, Any]) -> np.ndarray:
        self.decoded.append(row)
        return synth(row)

    def run(self, **changes: Any) -> dict[str, Any]:
        state = changes.pop("state", CLEAN)
        decode = changes.pop("decode", self.decode)
        lines = changes.pop("lines", None)
        return ct.run_check(
            self.inputs(**changes),
            preflight_fn=lambda inputs: self.preflight(inputs, state),
            decode=decode,
            progress=None if lines is None else lines.append,
        )

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text()) for path in (self.tmp / "state").rglob("*.json")]

    @property
    def report(self) -> Path:
        return self.tmp / "out" / "check.json"


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)


def test_only_train_and_select_rows_are_ever_decoded(env):
    env.run()
    assert {(r["official_split"], r.get("development_role")) for r in env.decoded} <= {
        ("train", None),
        ("development", "select"),
    }


def test_a_run_counts_once_and_is_shown_again_without_decoding(env):
    lines: list[str] = []
    result = env.run(lines=lines)
    assert result["status"] == "counted"
    report = json.loads(env.report.read_text())
    assert report["passed"] == result["passed"] and report["passed"] == (not report["failed"])
    assert [r["state"] for r in env.records()] == ["counted"]
    assert env.records()[0]["result"] == report
    assert all("clips" in line or line == "room-tone pool built" for line in lines)
    assert report["attempts"][-1]["passed"] == report["passed"]

    before = env.report.read_bytes()
    env.report.unlink()
    env.decoded.clear()
    assert env.run()["report_sha256"] == result["report_sha256"]
    assert env.decoded == [] and env.report.read_bytes() == before
    refused("check_already_counted", env.run, rerun_reason="once more")


def test_a_report_is_the_same_whatever_the_row_order(env):
    env.run()
    first = json.loads(env.report.read_text())
    pre = env.preflight(env.inputs())
    rows = {name: list(reversed(chosen)) for name, chosen in pre.rows.items()}
    again = ct._compute(pre, rows, env.decode, lambda _: None)
    for key in ("passed", "failed", "clips"):
        assert again[key] == first[key]
    first_eer = first["results"]["20dB"]["baseline"][0]["pooled"]["mean"]
    assert again["results"]["20dB"]["baseline"][0]["pooled"]["mean"] == pytest.approx(
        first_eer, abs=1e-3
    )


def test_a_report_names_no_clip_speaker_or_path(env):
    env.run()
    text = env.report.read_text()
    for row in env.rows:
        assert row["clip_id"] not in text and row["speaker_id"] not in text
    assert str(env.tmp) not in text


def words_of(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(set(value), *(words_of(v) for v in value.values())))
    if isinstance(value, list):
        return set().union(set(), *(words_of(v) for v in value))
    return set()


def test_preflight_scans_every_key_a_report_can_hold(env):
    env.run()
    keys = words_of(json.loads(env.report.read_text()))
    known = set(ct.REPORT_WORDS.split()) | set(ep.LABELS)
    dynamic = {k for k in keys if k[:1] == "A" or k.endswith("dB") or k.isdigit()}
    assert keys - known - dynamic == set()


class Crash(Exception):
    pass


def crash_at(env: Env, n: int):
    def decode(row):
        if len(env.decoded) >= n:
            raise Crash
        return env.decode(row)

    return decode


def test_a_crashed_run_may_start_again_and_both_are_recorded(env):
    with pytest.raises(Crash):
        env.run(decode=crash_at(env, 5))
    assert [r["state"] for r in env.records()] == ["started"] and not env.report.exists()
    env.decoded.clear()
    refused("check_reason_required", env.run)
    assert env.decoded == []
    env.run(rerun_reason="the decoder stopped")
    attempts = json.loads(env.report.read_text())["attempts"]
    assert [a["state"] for a in attempts] == ["started", "counted"]


def test_a_failed_report_write_leaves_the_run_counted(env, monkeypatch):
    real = ct.atomic_write

    def fail_report(path, text):
        if path == env.report:
            raise Crash
        real(path, text)

    monkeypatch.setattr(ct, "atomic_write", fail_report)
    with pytest.raises(Crash):
        env.run()
    monkeypatch.setattr(ct, "atomic_write", real)
    env.decoded.clear()
    assert env.run()["status"] == "counted" and env.decoded == []


def test_private_content_stops_the_run_before_it_counts(env, monkeypatch):
    monkeypatch.setattr(ct, "_hardware", lambda: {"system": "x"})
    monkeypatch.setattr(ct, "REPORT_VERSION", "/Users/someone/x")
    with pytest.raises(Exception) as caught:
        env.run()
    assert caught.value.reason == "private_content_in_report"
    assert [r["state"] for r in env.records()] == ["started"] and not env.report.exists()


def test_a_smoke_run_writes_and_shows_no_value(env):
    lines: list[str] = []
    result = env.run(max_clips=2, lines=lines)
    assert set(result) == {"status", "clips"} and result["status"] == "smoke"
    assert not env.report.exists() and env.records() == []


def test_two_runs_at_once_are_refused(env):
    with ct.locked(ct.state_dir()):
        refused("check_already_running", env.run)
    assert env.decoded == []


def test_an_unreadable_record_stops_everything(env):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    (folder / ("a" * 32 + ".json")).write_text("{")
    refused("check_record_unreadable", env.run)
    assert env.decoded == []


def test_another_treatment_version_is_listed_and_does_not_count(env):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    older = {
        "version": ct.ATTEMPT_VERSION,
        "run_id": "a" * 32,
        "treatment_version": "edge-policy-v0",
        "started_at": "2026-12-01T00:00:00+00:00",
        "reason": None,
        "git_commit": "old",
        "settings_sha256": {},
        "state": "started",
        "result": None,
    }
    (folder / f"{'a' * 32}.json").write_text(json.dumps(older))
    assert env.run()["status"] == "counted"
    report = json.loads(env.report.read_text())
    assert [a["treatment_version"] for a in report["other_versions"]] == ["edge-policy-v0"]
    assert [a["state"] for a in report["attempts"]] == ["counted"]


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"max_clips": 1}, "invalid_max_clips"),
        ({"report_path": ROOT / "docs" / "check.json"}, "output_not_ignored"),
        ({"rerun_reason": "see /Users/someone/log"}, "private_content_in_report"),
    ],
)
def test_refusals_before_decoding(env, changes, reason):
    refused(reason, env.run, **changes)
    assert env.decoded == []


def test_train_and_select_need_the_same_attacks(tmp_path):
    env = Env(tmp_path, all_attacks=False)
    refused("rows_invalid", env.run)
    assert env.decoded == []


def test_a_changed_tree_is_refused(env):
    state = CodeState(CLEAN.commit, ("x",), None)
    refused("tracked_files_changed", env.run, state=state)
    assert env.decoded == [] and env.records() == []


def test_check_reads_checksums_only(env):
    seen: list[str] = []
    out = ct.check_only(
        env.inputs(),
        preflight_fn=env.preflight,
        verify=lambda row: seen.append(row["clip_id"]),
    )
    assert out["status"] == "checked" and len(seen) == sum(out["clips"].values())
    assert env.records() == [] and env.decoded == []


def test_the_command_refuses_without_importing_torch(tmp_path):
    code = (
        "import sys; from voice_detector.cli import main; "
        "rc = main(['check-treatment','--settings','x','--edge-policy','y',"
        "'--manifest-dir','m','--reservation','r','--report','/nonexistent/out.json',"
        "'--max-clips','1']); "
        "assert rc == 1, rc; "
        "assert 'torch' not in sys.modules and 'torchaudio' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert "invalid_max_clips" in done.stderr + done.stdout
    assert main is not None


def test_swapping_labels_changes_no_window():
    """The treatment never sees a label: revision 2 section 4."""

    def row(clip_id: str, label: str) -> dict[str, Any]:
        return {
            "clip_id": clip_id,
            "label": label,
            "attack_id": None if label == "bonafide" else "A01",
        }

    ids = ["a", "b", "c", "d"]
    labels = ["bonafide", "spoof", "bonafide", "spoof"]

    def values(chosen: list[str]) -> ct.Measured:
        rows = [row(i, label) for i, label in zip(ids, chosen, strict=True)]
        return ct.measure(
            rows, synth, pool(), treatment(), settings(), 0.3, lambda _: None, "train"
        )

    first, swapped = values(labels), values(labels[::-1])
    np.testing.assert_array_equal(first.values, swapped.values)
    np.testing.assert_array_equal(first.recorded, swapped.recorded)
    np.testing.assert_array_equal(first.treated_sound, swapped.treated_sound)


def test_the_pool_is_cut_from_train_bonafide_clips_only(env, monkeypatch):
    seen: list[tuple[str, str]] = []
    real = ep.build_room_tone_pool

    def spy(rows, load, **kwargs):
        seen.extend((r["official_split"], r["label"]) for r in rows)
        return real(rows, load, **kwargs)

    monkeypatch.setattr(ep, "build_room_tone_pool", spy)
    env.run()
    assert set(seen) == {("train", "bonafide")}


def test_the_baseline_uses_the_declared_settings_and_records_the_version(env, monkeypatch):
    import sklearn
    from sklearn import linear_model

    used: list[dict[str, Any]] = []
    real = linear_model.LogisticRegression

    def spy(**kwargs):
        used.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(linear_model, "LogisticRegression", spy)
    env.run()
    assert used and all(
        k == {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "class_weight": "balanced"}
        for k in used
    )
    report = json.loads(env.report.read_text())
    assert report["provenance"]["versions"]["scikit-learn"] == sklearn.__version__


# -- measure and the baseline against independent calculations ----------------


def loud_filler() -> ep.RoomTonePool:
    """Filler about 30 dB under the speech: the 20 dB cut drops it, the 40 dB cut keeps it."""

    rng = np.random.default_rng(9)
    return ep.RoomTonePool(
        [rng.normal(0, 0.0067, 12000).astype(np.float32)], sha256="0" * 64, fade=160
    )


def soft_tail() -> np.ndarray:
    """Loud speech, then speech about 25 dB softer, so non-speech is found where
    no filler was put."""

    clip = speech(0.4, 1.6, 0.2, 4)
    start, stop = int(1.2 * SR), int(2.0 * SR)
    clip[start:stop] *= 0.056
    return clip


def levels(samples: np.ndarray) -> np.ndarray:
    frames = [samples[i : i + 400] for i in range(0, max(samples.size - 399, 1), 160)]
    return np.array(
        [20 * np.log10(max(np.sqrt(np.mean(f.astype(float) ** 2)), 1e-6)) for f in frames]
    )


def test_measure_matches_an_independent_calculation():
    import librosa

    clips = {
        "a": speech(0.6, 0.9, 0.3, 1),
        "b": speech(0.2, 2.4, 0.5, 2),
        "c": speech(0.4, 6.0, 0.2, 3),
        "d": soft_tail(),
    }
    rows = [
        {"clip_id": i, "label": "bonafide" if i == "a" else "spoof", "attack_id": "A01"}
        for i in clips
    ]
    tone = loud_filler()
    got = ct.measure(
        rows,
        lambda r: clips[r["clip_id"]],
        tone,
        treatment(),
        settings(),
        0.3,
        lambda _: None,
        "train",
    )
    for i, clip_id in enumerate(clips):
        for s, seed in enumerate((20261004, 20261005)):
            for e in range(5):
                treated = ep.treat_window(
                    clips[clip_id], ep.training_rng(seed, clip_id, e), tone, treatment()
                )
                unit, record = treated.unit, treated.record
                n = unit.size
                filler = np.zeros(n, dtype=bool)
                filler[: record.core_start] = True
                filler[record.core_stop :] = True
                tiles = LENGTH // n + 1
                for c, db in enumerate((20.0, 40.0)):
                    _, (start, stop) = librosa.effects.trim(unit, top_db=db)
                    lead, trail = np.zeros(n, bool), np.zeros(n, bool)
                    if stop - start >= 0.3 * SR:
                        lead[:start], trail[stop:] = True, True
                    shares = [np.tile(m, tiles)[:LENGTH].mean() for m in (lead, trail)]
                    np.testing.assert_allclose(
                        got.values[i, s, e, c],
                        [*shares, sum(shares), LENGTH / n, record.cut_at_edge],
                    )
                    if filler.any():
                        found = ((lead | trail) & filler).sum() / filler.sum()
                        assert got.detected[i, s, e, c] == pytest.approx(found)
                head = np.arange(n) < record.core_start
                tail = np.arange(n) >= record.core_stop
                recorded = [np.tile(m, tiles)[:LENGTH].mean() for m in (head, tail)]
                np.testing.assert_allclose(
                    got.recorded[i, s, e],
                    [*recorded, sum(recorded), LENGTH / n, record.cut_at_edge],
                )
                if filler.any():
                    level = np.median(levels(unit[filler]))
                    core = levels(unit[record.core_start : record.core_stop])
                    assert got.level_gap[i, s, e] == pytest.approx(level - np.percentile(core, 10))
                    assert got.level_peak[i, s, e] == pytest.approx(
                        level - 20 * np.log10(np.abs(unit).max())
                    )
    # The setup must tell the two cuts apart, or the second one is not being tested.
    assert not np.allclose(got.values[:, :, :, 0], got.values[:, :, :, 1])


@pytest.mark.parametrize("seed_index", [0, 1])
def test_the_baseline_matches_a_direct_fit_on_all_epochs(seed_index):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from voice_detector.metrics import compute_eer

    def table(split: ct.Measured, offset: int) -> np.ndarray:
        rng = np.random.default_rng(offset)
        scales = np.array([0.001, 0.001, 100, 1, 1])
        out = rng.normal(0, 1, (len(split.groups), 2, 5, 5)) * scales
        spoof = split.groups != "bonafide"
        for s in range(2):
            for e in range(5):  # each seed and epoch tells the classes apart differently
                out[spoof, s, e, s] += (e + 1) * (1, 1.5)[s] * 0.4 * scales[s]
        return out

    train, select = measured(200), measured(100, seed=1)
    fit, held = table(train, 5), table(select, 6)
    got = ct.baseline(train, select, fit, held, seed_index, settings())

    x = fit[:, seed_index].reshape(-1, 5)
    y = np.repeat(train.groups != "bonafide", 5)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(
        scaler.transform(x), y
    )
    bona = select.groups == "bonafide"
    for e in range(5):
        scores = model.decision_function(scaler.transform(held[:, seed_index, e]))
        expected = compute_eer(scores[bona], scores[~bona]).eer
        assert got["pooled"]["per_epoch"][e] == pytest.approx(expected)


def test_the_record_based_values_come_from_the_record():
    split = measured(40)
    split.recorded = split.recorded.copy()
    split.recorded[split.groups == "A01"] += 5.0  # the measured values stay alike
    out = ct.results_of({"train": split, "select": split}, settings())
    record = out["reported"]["record_based"]["results"]["train"]["A01"]
    assert record["lead_share"][0]["mean"] == 1.0
    assert out["results"]["20dB"]["results"]["train"]["A01"]["lead_share"][0]["mean"] < 0.9


# -- the review's one-run and path findings -----------------------------------


@pytest.mark.parametrize("key", ["run_seeds", "epochs"])
@pytest.mark.parametrize("value", ["12", [20261004.7], [True], []])
def test_loose_settings_types_are_refused(tmp_path, key, value):
    raw = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    raw[key] = value
    path = tmp_path / "check_treatment.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    refused("check_settings_invalid", ct.load_check_settings, path)


def test_a_crashed_rerun_may_not_change_the_settings():
    records = [record("counted", when="1"), record("started", "c2", when="2")]
    refused("check_settings_changed", decide, records, "again", commit="c3", hashes="h3")
    assert decide(records, "again", commit="c3") is None


def test_after_a_counted_run_only_the_code_may_change():
    counted = [record("counted")]
    refused("check_settings_changed", decide, counted, "fix", commit="c2", hashes="h2")
    refused("check_settings_changed", decide, counted, "fix", hashes="h2")
    assert decide(counted, "the code did not follow 3.1", commit="c2") is None
    # A second counted rerun may not return to a commit that already counted.
    twice = [*counted, record("counted", "c2", when="2")]
    refused("check_already_counted", decide, twice, "again", commit="c1")
    assert decide(twice, "again", commit="c3") is None


@pytest.mark.parametrize("target", ["manifest", "reservation", "state", "other"])
def test_a_report_path_that_would_overwrite_something_is_refused(env, target):
    other = env.tmp / "keep.json"
    other.write_text('{"mine": 1}')
    path = {
        "manifest": env.manifest_dir / "manifest.sqlite",
        "reservation": env.reservation,
        "state": ct.state_base() / "report.json",
        "other": other,
    }[target]
    before = path.read_bytes() if path.exists() else None
    reason = "report_exists" if target == "other" else "output_overlaps_input"
    refused(reason, env.run, report_path=path)
    assert env.decoded == [] and (path.read_bytes() if path.exists() else None) == before


@pytest.mark.parametrize("text", ['{"state": "counted", "result": {}}', '{"version": "che'])
def test_a_leftover_write_that_may_hold_values_stops_everything(env, text):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    (folder / f"{'a' * 32}.json.tmp").write_text(text)
    refused("check_record_unreadable", env.run)
    assert env.decoded == []


def test_a_leftover_started_write_is_ignored(env):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    (folder / f"{'a' * 32}.json.tmp").write_text('{"state": "started"}')
    assert env.run()["status"] == "counted"


def test_a_relative_state_home_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", "relative")
    assert ct.state_base().is_absolute()
    assert ct.state_base().is_relative_to(Path.home())


def test_an_old_private_reason_is_refused_before_any_audio(env):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    old = {
        "version": ct.ATTEMPT_VERSION,
        "run_id": "a" * 32,
        "treatment_version": "edge-policy-v0",
        "started_at": "1",
        "reason": "see /Users/someone/log",
        "git_commit": "old",
        "settings_sha256": {},
        "state": "started",
        "result": None,
    }
    (folder / f"{'a' * 32}.json").write_text(json.dumps(old))
    refused("private_content_in_report", env.run)
    assert env.decoded == []


def test_the_code_state_after_scoring_is_recorded(env):
    states = iter([CLEAN, CodeState("d" * 40, ("x",), None)])
    ct.run_check(
        env.inputs(),
        preflight_fn=lambda inputs: ct.preflight(
            inputs,
            code_state=lambda: next(states),
            path_exists=lambda _: True,
            is_tracked=lambda *_: True,
        ),
        decode=env.decode,
    )
    after = json.loads(env.report.read_text())["provenance"]["code_state_after_scoring"]
    assert after == {"commit": "d" * 40, "clean": False}


# -- the same settings: every recorded input (P2-1) and older versions (P2-2) --


FIXED = CodeState("e" * 40, (), None)


def changed_input(env: Env, key: str, state: Any = CLEAN):
    """A preflight whose recorded hash of ``key`` differs from the real one."""

    def preflight(inputs):
        ready = env.preflight(inputs, state)
        ready.hashes = {**ready.hashes, key: "0" * 64}
        return ready

    return preflight


def rerun(env: Env, preflight, reason: str = "the code did not follow 3.1", decode=None):
    return ct.run_check(
        env.inputs(rerun_reason=reason), preflight_fn=preflight, decode=decode or env.decode
    )


def test_every_recorded_input_but_the_catalog_file_is_compared(env):
    ready = env.preflight(env.inputs())
    assert set(ready.settings_hashes) == set(ct.COMPARED_INPUTS)
    assert set(ready.hashes) - set(ct.COMPARED_INPUTS) == {"catalog"}


@pytest.mark.parametrize("key", ct.COMPARED_INPUTS)
def test_an_input_changed_after_a_counted_run_is_refused(env, key):
    env.run()
    # A rerun at a fixed commit stops early; its restart may not change the input.
    env.decoded.clear()
    with pytest.raises(Crash):
        rerun(env, lambda inputs: env.preflight(inputs, FIXED), decode=crash_at(env, 5))
    env.decoded.clear()
    refused("check_settings_changed", rerun, env, changed_input(env, key, FIXED))
    assert env.decoded == []


@pytest.mark.parametrize("key", ct.COMPARED_INPUTS)
def test_an_input_changed_after_an_early_stop_is_refused(env, key):
    with pytest.raises(Crash):
        env.run(decode=crash_at(env, 5))
    env.decoded.clear()
    refused("check_settings_changed", rerun, env, changed_input(env, key), "the decoder stopped")
    assert env.decoded == []


@pytest.mark.parametrize(
    "field, path",
    [
        ("settings_path", SETTINGS),
        ("edge_policy_path", TREATMENT),
        ("robustness_spec_path", ROBUSTNESS),
        ("study_config_path", STUDY),
    ],
)
def test_an_edited_settings_file_changes_the_compared_hashes(env, field, path):
    copy = env.tmp / path.name
    copy.write_text(path.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    before = env.preflight(env.inputs()).settings_hashes
    assert env.preflight(env.inputs(**{field: copy})).settings_hashes != before


def test_an_edited_reservation_changes_the_compared_hashes(env):
    before = env.preflight(env.inputs()).settings_hashes
    env.reservation.write_text(json.dumps(json.loads(env.reservation.read_bytes()), indent=1))
    after = env.preflight(env.inputs()).settings_hashes
    assert after["reservation"] != before["reservation"] and after != before


def test_a_rebuilt_identical_catalog_keeps_the_compared_hashes(env):
    before = env.preflight(env.inputs())
    catalog = env.manifest_dir / "manifest.sqlite"
    _, meta = read_manifest_sqlite(catalog)
    moved = [{**row, "local_path": f"elsewhere/{row['clip_id']}.flac"} for row in env.rows]
    later = {**meta, "build_utc": "2027-01-01T00:00:00+00:00", "git_commit": "f" * 40}
    write_manifest_sqlite(list(reversed(moved)), catalog, meta=later)
    after = env.preflight(env.inputs())
    assert after.hashes["catalog"] != before.hashes["catalog"]
    assert after.settings_hashes == before.settings_hashes


def test_the_rows_hash_ignores_local_paths_and_order_but_not_values():
    rows = [dict(row) for row in full_manifest_rows()][:4]
    base = ct.rows_sha256({"train": rows, "select": []})
    moved = [{**row, "local_path": "elsewhere"} for row in reversed(rows)]
    assert ct.rows_sha256({"select": [], "train": moved}) == base
    edited = [{**rows[0], "duration_seconds": 9.5}, *rows[1:]]
    assert ct.rows_sha256({"train": edited, "select": []}) != base


@pytest.mark.parametrize("state", ["started", "counted"])
def test_a_record_with_other_input_hashes_is_refused(env, state):
    """A record of the two-key layout cannot show the same settings: refuse, never guess."""

    ready = env.preflight(env.inputs())
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    old = {
        "version": ct.ATTEMPT_VERSION,
        "run_id": "a" * 32,
        "treatment_version": ep.EDGE_POLICY_VERSION,
        "started_at": "2026-12-01T00:00:00+00:00",
        "reason": None,
        "git_commit": ready.commit,
        "settings_sha256": {k: ready.hashes[k] for k in ("check_treatment", "edge_policy")},
        "state": state,
        "result": None,
    }
    (folder / f"{'a' * 32}.json").write_text(json.dumps(old))
    refused("check_record_old_settings", env.run)
    refused("check_record_old_settings", env.run, rerun_reason="again")
    assert env.decoded == []


def older_counted(env: Env) -> None:
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    older = {
        "version": ct.ATTEMPT_VERSION,
        "run_id": "b" * 32,
        "treatment_version": "edge-policy-v0",
        "started_at": "2026-12-01T00:00:00+00:00",
        "reason": None,
        "git_commit": "old",
        "settings_sha256": {},
        "state": "counted",
        "result": {"passed": False, "failed": ["20dB"]},
    }
    (folder / f"{'b' * 32}.json").write_text(json.dumps(older))


def test_a_new_treatment_version_after_a_counted_one_needs_a_reason(env):
    older_counted(env)
    refused("check_reason_required", env.run)
    refused("check_reason_required", env.run, rerun_reason="   ")
    assert env.decoded == [] and not env.report.exists()


def test_a_new_treatment_version_with_a_reason_runs_and_reports_the_older_one(env):
    older_counted(env)
    assert env.run(rerun_reason="the treatment changed in v1")["status"] == "counted"
    report = json.loads(env.report.read_text())
    assert [(a["treatment_version"], a["state"]) for a in report["other_versions"]] == [
        ("edge-policy-v0", "counted")
    ]
    assert [a["state"] for a in report["attempts"]] == ["counted"]
    # The new version's count now stands on its own: shown again without a reason.
    before = env.report.read_bytes()
    env.decoded.clear()
    assert env.run()["status"] == "counted"
    assert env.decoded == [] and env.report.read_bytes() == before


def test_a_changed_manifest_is_a_changed_input(env, tmp_path):
    """Another manifest shares the one records folder: it cannot start a fresh count."""

    other = Env(tmp_path / "other", extra=5)
    assert (
        other.preflight(other.inputs()).manifest_hash != env.preflight(env.inputs()).manifest_hash
    )
    env.run()
    shown = env.report.read_bytes()
    other.run()  # no reason: the counted run is shown again, nothing is decoded
    assert other.decoded == [] and other.report.read_bytes() == shown
    refused("check_settings_changed", other.run, rerun_reason="a new manifest")
    assert other.decoded == []


def test_a_changed_manifest_after_an_early_stop_is_refused(env, tmp_path):
    with pytest.raises(Crash):
        env.run(decode=crash_at(env, 5))
    other = Env(tmp_path / "other", extra=5)
    refused("check_settings_changed", other.run, rerun_reason="the decoder stopped")
    assert other.decoded == []


def test_a_folder_of_the_per_manifest_layout_is_refused(env):
    old = ct.state_base() / ("a" * 64)
    old.mkdir(parents=True)
    (old / f"{'a' * 32}.json").write_text("{}")
    refused("check_record_old_folder", env.run)
    refused("check_record_old_folder", env.run, rerun_reason="again")
    assert env.decoded == []


@pytest.mark.parametrize("value", [None, 7, ["check_treatment"], {"check_treatment": 1}])
def test_a_record_whose_hashes_are_not_a_table_is_unreadable(env, value):
    folder = ct.state_dir()
    folder.mkdir(parents=True)
    bad = {
        "version": ct.ATTEMPT_VERSION,
        "run_id": "a" * 32,
        "treatment_version": ep.EDGE_POLICY_VERSION,
        "started_at": "1",
        "reason": None,
        "git_commit": "old",
        "settings_sha256": value,
        "state": "counted",
        "result": None,
    }
    (folder / f"{'a' * 32}.json").write_text(json.dumps(bad))
    refused("check_record_unreadable", env.run)
    assert env.decoded == []
