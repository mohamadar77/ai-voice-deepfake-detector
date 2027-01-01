"""compare-silence (#84, WP3c): settings, rules, pairing and report. Torch-free, no audio.

The rules are tested on numbers at their edges; the statistics on small
synthetic stores; the command end to end on stores probe-dev wrote with fake
scorers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voice_detector import silence_compare as sc
from voice_detector import silence_probes as sp
from voice_detector import silence_stats as st
from voice_detector import silence_store as ss

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "configs" / "silence" / "compare_e1e2.yaml"
PROBES_V3 = ROOT / "configs" / "silence" / "probes_e1e2.yaml"
PHASE1 = {
    "clean": {"trim-30": 0.40, "trim-20": 0.36, "trim-40": 0.50},
    "augmented": {"trim-30": 0.30, "trim-20": 0.26, "trim-40": 0.42},
}


def refused(reason: str, call, *args, **kwargs) -> ss.ProbeRefused:
    with pytest.raises(ss.ProbeRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.reason == reason, caught.value.details
    return caught.value


def settings(**changes: Any) -> sc.CompareSettings:
    """The committed settings, with Phase 1 rises filled in (Q5 is still open)."""

    base = dataclasses.replace(
        sc.load_compare_settings(COMPARE), phase1_rise=PHASE1, phase1_source_sha256="0" * 64
    )
    return dataclasses.replace(base, **changes)


# -- 1. the settings ----------------------------------------------------------


def test_every_value_is_the_recorded_one():
    s = sc.load_compare_settings(COMPARE)
    assert s.version == "silence-compare-v1"
    assert s.probes_sha256 == hashlib.sha256(PROBES_V3.read_bytes()).hexdigest()
    assert s.checkpoint_compared == "shuffle_best"
    assert (s.n_resamples, s.confidence_level, s.bootstrap_seed) == (10000, 0.95, 20261228)
    assert (s.stage1_family, s.stage1_seeds) == ("clean", (20261004, 20261005))
    assert s.control_broken_select_eer == 0.05
    assert (s.stage2_family, s.stage2_seeds) == ("clean", (20261004, 20261005))
    assert s.stage3_pairs == (("augmented", 20261004), ("augmented", 20261005), ("clean", 20261006))
    assert (s.e2_reliance_max, s.small_reading_upper) == (0.02, 0.02)
    assert s.acceptable == {"pooled": 0.05, "attack": 0.10}
    assert s.collapse == {"pooled": 0.10, "attack": 0.20}
    assert s.trims == ("trim-30", "trim-20", "trim-40")
    assert (s.free_rise, s.share_of_e1, s.share_of_phase1, s.max_rise) == (0.03, 0.5, 0.5, 0.10)
    assert s.trim_attacks == ("A04", "A05")
    assert (s.seam_max_rise, s.not_testable_above_detection) == (0.03, 0.97)
    assert s.tone_false_alarm_rise == 0.03
    assert s.length_bins_seconds == (0.0, 2.0, 3.0, 4.0, 6.0, None)


def test_the_committed_phase1_rises_are_the_e0_reports():
    """Q5, declared 1 Jan 2027: family means of the raw rises in the E0 report."""

    s = sc.load_compare_settings(COMPARE)
    assert s.complete
    assert s.phase1_source_sha256 == (
        "8633f3510aa7414f7b0673975f4f6d08794a49aa8bf1989eb95360a880cb4153"
    )
    assert s.phase1_rise == {
        "clean": {
            "trim-30": 0.4582066869300912,
            "trim-20": 0.49544072948328266,
            "trim-40": 0.3657548125633232,
        },
        "augmented": {
            "trim-30": 0.3500506585612968,
            "trim-20": 0.4090678824721378,
            "trim-40": 0.2621580547112462,
        },
    }
    # Revision 2's halves: 18 to 25 points (clean) and 13 to 21 (augmented).
    halves = {f: [round(50 * v) for v in t.values()] for f, t in s.phase1_rise.items()}
    assert halves == {"clean": [23, 25, 18], "augmented": [18, 20, 13]}


def test_the_committed_bytes_are_the_ones_this_loader_was_written_for():
    """C-1: once E1 is probed, these bytes are fixed; a rule change is a new version file."""

    assert hashlib.sha256(COMPARE.read_bytes()).hexdigest() == (
        "4e14672a3c568c8d9165f39ff4f79eee62f57915de0c6ff0825c7e51b3dd4324"
    )


def copy_settings(tmp_path: Path, old: str = "", new: str = "", *, v3: str | None = None) -> Path:
    text = COMPARE.read_text(encoding="utf-8")
    if old:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (tmp_path / "probes_e1e2.yaml").write_text(
        v3 if v3 is not None else PROBES_V3.read_text(encoding="utf-8"), encoding="utf-8"
    )
    path = tmp_path / "compare_e1e2.yaml"
    path.write_text(text, encoding="utf-8")
    return path


PHASE1_LINES = tuple(
    line
    for line in COMPARE.read_text(encoding="utf-8").splitlines()
    if line.startswith(
        ("    source_report_sha256: ", "    clean: {trim-30", "    augmented: {trim-30")
    )
)


def blank(text: str) -> str:
    """The committed settings with the Phase 1 rises undeclared again, as before Q5."""

    nulls = (
        "    source_report_sha256: null",
        "    clean: {trim-30: null, trim-20: null, trim-40: null}",
        "    augmented: {trim-30: null, trim-20: null, trim-40: null}",
    )
    assert len(PHASE1_LINES) == 3
    for old, new in zip(PHASE1_LINES, nulls, strict=True):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


BLANK_TEXT = blank(COMPARE.read_text(encoding="utf-8"))


def test_blank_settings_are_incomplete(tmp_path):
    (tmp_path / "probes_e1e2.yaml").write_bytes(PROBES_V3.read_bytes())
    (path := tmp_path / "compare_e1e2.yaml").write_text(BLANK_TEXT, encoding="utf-8")
    s = sc.load_compare_settings(path)
    assert s.phase1_rise is None and not s.complete


FILLED = (
    "    source_report_sha256: null",
    "    source_report_sha256: " + "a" * 64,
)


def filled(text: str, values: dict[str, dict[str, float]] = PHASE1) -> str:
    text = text.replace(*FILLED)
    for family, trims in values.items():
        old = f"    {family}: {{trim-30: null, trim-20: null, trim-40: null}}"
        new = "    {}: {{{}}}".format(family, ", ".join(f"{t}: {v}" for t, v in trims.items()))
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


def write_filled(tmp_path: Path, values=PHASE1, **replace: str) -> Path:
    text = filled(BLANK_TEXT, values)
    for old, new in replace.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (tmp_path / "probes_e1e2.yaml").write_bytes(PROBES_V3.read_bytes())
    path = tmp_path / "compare_e1e2.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_filled_phase1_values_load(tmp_path):
    s = sc.load_compare_settings(write_filled(tmp_path))
    assert s.complete and s.phase1_rise == PHASE1 and s.phase1_source_sha256 == "a" * 64


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("version: silence-compare-v1", "version: silence-compare-v2"),
        ("checkpoint_compared: shuffle_best", "checkpoint_compared: natural_best"),
        ("n_resamples: 10000, confidence_level", "n_resamples: 2000, confidence_level"),
        ("seed: 20261228}", "seed: 1}"),
        ("control_broken_select_eer: 0.05", "control_broken_select_eer: 1.5"),
        ("control_broken_select_eer: 0.05", "control_broken_select_eer: true"),
        ("conditions: [trim-30, trim-20, trim-40]", "conditions: [trim-30, trim-20]"),
        ("attacks: [A04, A05]", "attacks: []"),
        ("acceptable: {pooled: 0.05, attack: 0.10}", "acceptable: {pooled: 0.15, attack: 0.10}"),
        ("[0.0, 2.0, 3.0, 4.0, 6.0, null]", "[0.0, 3.0, 2.0, null]"),
        ("[0.0, 2.0, 3.0, 4.0, 6.0, null]", "[0.0, 2.0, 6.0]"),
        ("    - {family: clean, seed: 20261006}", "    - {family: augmented, seed: 20261004}"),
        ("probes: probes_e1e2.yaml", "probes: probes.yaml"),
        ("probes: probes_e1e2.yaml", "probes: ../probes_e1e2.yaml"),
        ('declared_on: "2026-12-31"', "declared_on: 2026-12-31"),
    ],
)
def test_a_value_that_is_not_the_records_is_refused(tmp_path, old, new):
    path = copy_settings(tmp_path, old, new)
    if "probes.yaml" in new:
        (tmp_path / "probes.yaml").write_bytes((ROOT / "configs/silence/probes.yaml").read_bytes())
    refused("compare_settings_invalid", sc.load_compare_settings, path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "i8_trigger: {tone_false_alarm_rise: 0.03}",
            "i8_trigger: {tone_false_alarm_rise: 0.03, x: 1}",
        ),
        ("seam:  #", "seem:  #"),
        ("  free_rise: 0.03", "  free_rise: 0.03\n  extra: 1"),
    ],
)
def test_an_unknown_or_missing_key_is_refused(tmp_path, old, new):
    refused("compare_settings_invalid", sc.load_compare_settings, copy_settings(tmp_path, old, new))


def test_a_halved_phase1_value_is_refused(tmp_path):
    """Revision 2 section 5: half of every Phase 1 rise is above 10 points."""

    values = {f: dict(t) for f, t in PHASE1.items()}
    values["clean"]["trim-20"] = 0.18  # a half entered as the rise
    refused("compare_settings_invalid", sc.load_compare_settings, write_filled(tmp_path, values))
    values["clean"]["trim-20"] = 0.20  # exactly the cap: half is 0.10
    assert sc.load_compare_settings(write_filled(tmp_path, values)).complete


def test_partly_filled_phase1_values_are_refused(tmp_path):
    (tmp_path / "probes_e1e2.yaml").write_bytes(PROBES_V3.read_bytes())
    path = tmp_path / "compare_e1e2.yaml"  # a source, but every value still null
    path.write_text(BLANK_TEXT.replace(*FILLED), encoding="utf-8")
    refused("compare_settings_invalid", sc.load_compare_settings, path)


def test_a_bootstrap_other_than_the_probe_files_is_refused(tmp_path):
    v3 = PROBES_V3.read_text(encoding="utf-8").replace("n_resamples: 10000", "n_resamples: 999")
    refused("compare_settings_invalid", sc.load_compare_settings, copy_settings(tmp_path, v3=v3))


# -- 2 and 3. combined_difference ------------------------------------------------


def random_clips(n: int = 60, seed: int = 0) -> tuple[st.Clips, np.random.Generator]:
    rng = np.random.default_rng(seed)
    groups = tuple("bonafide" if i % 3 else ("A01" if i % 2 else "A02") for i in range(n))
    speakers = tuple(f"S{i % 9}" for i in range(n))
    return st.Clips(tuple(f"c{i:03d}" for i in range(n)), groups, speakers), rng


def scores(clips: st.Clips, rng, shift: float = 0.0) -> dict[str, float]:
    spoof = clips.is_spoof
    return {c: float(rng.normal() + spoof[i] + shift) for i, c in enumerate(clips.ids)}


@pytest.mark.parametrize(("metric", "threshold"), [("eer", 0.0), ("false_alarm_rate", 0.4)])
def test_a_two_term_combination_is_the_paired_difference(metric, threshold):
    clips, rng = random_clips()
    a, b = scores(clips, rng), scores(clips, rng, 0.3)
    b[clips.ids[4]] = None  # one missing score is left out of both
    boot = st.Bootstrap(300, 7, 0.95)
    paired = st.paired_difference(clips, a, b, boot, metric=metric, threshold=threshold)
    combined = st.combined_difference(
        clips, [(1, a, metric, threshold), (-1, b, metric, threshold)], boot
    )
    for key in (
        "difference",
        "ci_lower",
        "ci_upper",
        "n_valid_resamples",
        "n_speakers",
        "n_paired",
    ):
        assert combined[key] == paired[key], key
    assert combined["n_excluded"] == [0, 1]


def test_a_three_term_combination_is_the_sum_of_its_parts_on_every_resample():
    clips, rng = random_clips(seed=3)
    nat, test, control = scores(clips, rng), scores(clips, rng, 0.2), scores(clips, rng, -0.1)
    boot = st.Resampler(st.Bootstrap(300, 11, 0.95))
    got = st.combined_difference(
        clips, [(1, nat, "eer", 0), (1, test, "eer", 0), (-1, control, "eer", 0)], boot
    )
    parts = [boot.metric(clips, st.scores_of(clips, v), "eer") for v in (nat, test, control)]
    point = parts[0][0] + parts[1][0] - parts[2][0]
    draws = parts[0][1] + parts[1][1] - parts[2][1]
    assert got["difference"] == pytest.approx(point, abs=1e-12)
    assert got["ci_lower"] == boot.interval(draws)["ci_lower"]
    assert got["ci_upper"] == boot.interval(draws)["ci_upper"]


# -- 4 and 5. stage 1 ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seeds", "rows"),
    [
        ([(0.01, "small", "small"), (0.01, "large", "large")], ["stop_crop_fix_enough"]),
        ([(0.06, "large", "large"), (0.01, "large", "large")], ["stop_control_broken"]),
        ([(0.01, "large", "small"), (0.01, "inconclusive", "small")], ["stop_epoch_rule_enough"]),
        ([(0.01, "large", "small"), (0.01, "large", "large")], ["tell_owner_one_seed"]),
        ([(0.01, "large", "large"), (0.01, "inconclusive", "large")], ["continue_to_e2"]),
        # Q8: a broken control comes first, and every matching row is listed.
        (
            [(0.06, "small", "small"), (0.01, "large", "small")],
            ["stop_control_broken", "stop_crop_fix_enough", "tell_owner_one_seed"],
        ),
        ([(None, "small", "small"), (0.01, "large", "large")], ["no_reading"]),
        # A reliance that could not be computed is never "inconclusive", so never E2.
        ([(0.01, "not_readable", "large"), (0.01, "large", "large")], ["no_reading"]),
        ([(0.01, "large", "large"), (0.01, "large", "not_readable")], ["no_reading"]),
    ],
)
def test_every_row_of_the_stage1_table(seeds, rows):
    assert sc.stage1_rows(seeds, settings()) == rows


def test_a_select_eer_of_exactly_five_percent_is_not_a_broken_control():
    ok = [(0.05, "large", "large"), (0.05, "large", "large")]
    assert sc.stage1_rows(ok, settings()) == ["continue_to_e2"]
    assert sc.stage1_rows([(0.0501, "large", "large"), ok[1]], settings()) == [
        "stop_control_broken"
    ]


# -- 6 and 7. the primary comparison ------------------------------------------------------


def diff(point, upper=None, lower=None) -> dict[str, Any]:
    return {"difference": point, "ci_upper": upper, "ci_lower": lower}


def reading_of(a, b, c, s, e2_reading: str = "small") -> dict[str, Any]:
    return sc.primary_reading(a, b, c, s, e2_reading=e2_reading)


def test_the_primary_parts_need_the_whole_interval_below_zero():
    s = settings()
    good = reading_of(diff(-0.02, -0.001), diff(-0.03, -0.01), diff(0.01, 0.015), s)
    assert good["state"] == "pass" and good["e2_reliance_wording"] == sc.SHOWN_SMALL
    touching = reading_of(diff(-0.02, 0.0), diff(-0.03, -0.01), diff(0.01, 0.015), s)
    assert touching["state"] == "fail"
    assert touching["parts_met"]["natural_plus_reliance_e2_minus_e1"] is False
    b_fails = reading_of(diff(-0.02, -0.01), diff(-0.03, 0.001), diff(0.01, 0.015), s)
    assert b_fails["parts_met"]["reliance_e2_minus_e1"] is False


def test_two_points_of_reliance_pass_and_a_wide_interval_is_not_shown_small():
    s = settings()
    at = reading_of(diff(-0.02, -0.01), diff(-0.03, -0.01), diff(0.02, 0.05), s)
    assert at["state"] == "pass" and at["e2_reliance_wording"] == sc.NOT_SHOWN_SMALL
    over = reading_of(diff(-0.02, -0.01), diff(-0.03, -0.01), diff(0.0201, 0.03), s)
    assert over["state"] == "fail" and over["e2_reliance_wording"] is None


@pytest.mark.parametrize("e2_reading", ["inconclusive", "large", "not_readable"])
def test_small_needs_every_attack_too(e2_reading):
    """Revision 2, 5: "small" is reading()'s small, so every attack at most 3 points."""

    got = reading_of(
        diff(-0.02, -0.01), diff(-0.03, -0.01), diff(0.01, 0.015), settings(), e2_reading
    )
    assert got["state"] == "pass" and got["e2_reliance_wording"] == sc.NOT_SHOWN_SMALL


def test_one_attack_above_three_points_is_not_small_on_a_store():
    stored = synthetic({"m": role("e2")})
    v = view(stored, "m")
    reliance = v.reliance()
    reliance["pooled"] = {
        **reliance["pooled"],
        "difference": 0.0,
        "ci_lower": -0.01,
        "ci_upper": 0.01,
    }
    reliance["A04"] = {**reliance["A04"], "difference": 0.06, "ci_lower": 0.0}
    reliance["A05"] = {**reliance["A05"], "difference": 0.0, "ci_lower": -0.01}
    assert v.reliance_reading(reliance) == "inconclusive"
    reliance["A04"] = {**reliance["A04"], "difference": 0.03}
    assert v.reliance_reading(reliance) == "small"


def pair(primary="pass", reading="acceptable", trim="pass", seam="pass") -> dict[str, Any]:
    acc = "not_readable" if reading == "not_readable" else "read"
    return {
        "primary": {"state": primary},
        "accuracy": {"state": acc, "reading": reading},
        "trim": {"state": trim},
        "seam": {"state": seam},
    }


@pytest.mark.parametrize(
    ("pairs", "rows"),
    [
        ([pair(), pair()], ["stage3"]),
        ([pair(), pair(primary="fail")], ["no_retry_at_most_one_e3"]),
        ([pair(seam="fail"), pair()], ["no_retry_at_most_one_e3"]),
        ([pair(), pair(trim="fail")], ["no_retry_at_most_one_e3"]),
        ([pair(reading="costly"), pair()], ["owner_decides_costly"]),
        ([pair(reading="collapse"), pair()], ["stop_collapse"]),
        (
            [pair(reading="costly"), pair(primary="fail")],
            ["no_retry_at_most_one_e3", "owner_decides_costly"],
        ),
        (
            [pair(reading="collapse"), pair(seam="fail")],
            ["stop_collapse", "no_retry_at_most_one_e3"],
        ),
        ([pair(primary="not_readable"), pair(primary="fail")], ["no_reading"]),
        ([pair(reading="not_readable"), pair()], ["no_reading"]),
    ],
)
def test_both_seeds_must_pass_and_rows_keep_their_order(pairs, rows):
    assert sc.stage2_rows({str(i): p for i, p in enumerate(pairs)}) == rows


# -- 8. accuracy ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pooled", "attacks", "reading"),
    [
        (0.05, {"A01": 0.10, "A02": 0.0}, "acceptable"),
        (0.0501, {"A01": 0.01}, "costly"),
        (0.01, {"A01": 0.1001}, "costly"),
        (0.10, {"A01": 0.20}, "costly"),
        (0.1001, {"A01": 0.01}, "collapse"),
        (0.01, {"A01": 0.2001}, "collapse"),
        (None, {"A01": 0.01}, "not_readable"),
        (0.01, {"A01": None}, "not_readable"),
        (0.01, {}, "not_readable"),
    ],
)
def test_accuracy_edges(pooled, attacks, reading):
    assert sc.accuracy_reading(pooled, attacks, settings()) == reading


# -- 9. the trim guard ---------------------------------------------------------------------


def test_three_points_pass_whatever_e1_did():
    s = settings()
    assert sc.trim_false_alarms(0.03, None, None, s)["passed_by"] == "free_rise"
    assert sc.trim_attack(0.03, None, s) == "pass"


def test_each_part_of_the_trim_rule_can_fail_on_its_own():
    s = settings()
    assert sc.trim_false_alarms(0.06, 0.20, 0.40, s)["state"] == "pass"
    assert sc.trim_false_alarms(0.06, 0.11, 0.40, s)["state"] == "fail"  # half of E1's
    assert sc.trim_false_alarms(0.06, 0.20, 0.11, s)["state"] == "fail"  # half of Phase 1's
    assert sc.trim_false_alarms(0.11, 0.50, 0.40, s)["state"] == "fail"  # the cap
    assert sc.trim_false_alarms(0.06, None, 0.40, s)["state"] == "not_readable"
    assert sc.trim_attack(0.05, 0.10, s) == "pass"
    assert sc.trim_attack(0.0501, 0.10, s) == "fail"
    assert sc.trim_attack(0.05, None, s) == "not_readable"


# -- 10. the seam guard ------------------------------------------------------------------------


def test_above_97_percent_detection_is_not_testable_never_passed():
    s = settings()
    assert sc.seam_part(0.971, 0.0, s, detection=True) == "not_testable"
    assert sc.seam_part(0.97, 0.0, s, detection=True) == "pass"
    assert sc.seam_part(0.97, 0.0301, s, detection=True) == "fail"
    assert sc.seam_part(None, 0.0, s, detection=True) == "not_readable"
    assert sc.seam_part(None, 0.03, s) == "pass"
    assert sc.seam_part(None, 0.031, s) == "fail"


# -- 11. the I8 trigger ------------------------------------------------------------------------


def test_i8_needs_both_halves():
    s = settings()
    assert sc.i8_state(False, 0.03, s) == "triggered"
    assert sc.i8_state(False, 0.0299, s) == "not_triggered"
    assert sc.i8_state(True, 0.9, s) == "not_triggered"
    assert sc.i8_state(None, 0.9, s) == "not_readable"
    assert sc.i8_state(False, None, s) == "not_readable"


# -- synthetic stores -------------------------------------------------------------------


GROUPS = {"bonafide": 30, "A04": 15, "A05": 15}
CONDITIONS = ss.CONDITIONS + ss.TREATED_CONDITIONS


def synthetic(
    models: dict[str, dict[str, Any]],
    *,
    separation: float = 1.5,
    reliance: float = 0.0,
    compare_sha256: str | None = None,
    seed: int = 0,
) -> ss.StoredRun:
    """A store of every condition; ``reliance`` adds noise under shuffle-test only."""

    ids, groups, speakers = [], [], []
    for group, n in GROUPS.items():
        for i in range(n):
            ids.append(f"D_{group}_{i:02d}")
            groups.append(group)
            speakers.append(f"{'B' if group == 'bonafide' else 'S' + group}{i % 5}")
    rng = np.random.default_rng(seed)
    order = np.argsort(ids)
    ids = [ids[i] for i in order]
    groups = [groups[i] for i in order]
    speakers = [speakers[i] for i in order]
    spoof = np.array([g != "bonafide" for g in groups])
    select = {
        c: {
            "clip_id": c,
            "group": g,
            "speaker_id": s,
            "n_samples": str(16000 * (1 + i % 7)),
            "short_core": "0",
        }
        for i, (c, g, s) in enumerate(zip(ids, groups, speakers, strict=True))
    }
    scores: dict[str, dict[str, dict[str, float]]] = {c: {} for c in CONDITIONS}
    for name in models:
        natural = rng.normal(size=len(ids)) + separation * spoof
        for condition in CONDITIONS:
            noise = reliance if condition == "shuffle-test" else 0.0
            values = natural + noise * rng.normal(size=len(ids))
            scores[condition][name] = dict(zip(ids, map(float, values), strict=True))
    rows = [
        {
            "clip_id": c,
            "label": "bonafide" if g == "bonafide" else "spoof",
            "attack_id": None if g == "bonafide" else g,
            "official_split": "development",
            "development_role": "select",
        }
        for c, g in zip(ids, groups, strict=True)
    ]
    donors = {
        cond: sp.donor_hash(sp.draw_donor_ids(rows, [], 20261228, cond))
        for cond in ("shuffle-control", "shuffle-test")
    }
    run = {
        "run_id": "r" + "0" * 31,
        "smoke": False,
        "all_spoof": False,
        "max_clips_per_group": None,
        "models": list(models),
        "bundles": {
            name: {"bundle_hash": "0" * 64, "frozen_threshold": 0.0, **role}
            for name, role in models.items()
        },
        "git_commit": "c0ffee",
        "tracked_files_clean": True,
        "code_state_after_scoring": None,
        "probes_sha256": hashlib.sha256(PROBES_V3.read_bytes()).hexdigest(),
        "settings_sha256": {
            **{k: k[0] * 64 for k in sc.PAIRED_SETTINGS},
            "compare": compare_sha256 or settings().sha256,
            "bundle_pins": "1" * 64,
            "catalog": "2" * 64,
        },
        "sample_rate_hz": 16000,
        "seeds": {"probe": 20261228, "bootstrap": 20261228},
        "hostname": "synthetic-host",
        "subset_sha256": "3" * 64,
        "donor_sha256": donors,
        "room_tone": {"bonafide": {"sha256": "4" * 64}, "spoof": {"sha256": "5" * 64}},
        "edit_sha256": {c: "6" * 64 for c in CONDITIONS},
    }
    edits = {c: {i: ("natural" if c == "natural" else "edited") for i in ids} for c in CONDITIONS}
    return ss.StoredRun(
        run=run,
        sha256=hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest(),
        ids=tuple(ids),
        groups=tuple(groups),
        speakers=tuple(speakers),
        silent_last_window=(False,) * len(ids),
        scores=scores,
        left_out={},
        column_means={
            name: {c: (float(scores["natural"][name][c]), 0.0) for c in ids} for name in models
        },
        edits=edits,
        select=select,
        natural_select={name: scores["natural"][name] for name in models},
    )


def role(stage="e1", family="clean", seed=20261004, checkpoint="shuffle_best") -> dict[str, Any]:
    return {
        "stage": stage,
        "arm": sc.ARM_OF_STAGE[stage],
        "family": family,
        "seed": seed,
        "checkpoint_role": checkpoint,
    }


READINGS = sp.Readings(0.03, 0.01, 0.05, 0.02, 0.02, 0.03)  # probes_e1e2.yaml


def test_the_readings_are_the_probe_files():
    assert sp.load_probe_settings(PROBES_V3, sample_rate_hz=16000).readings == READINGS


def view(stored: ss.StoredRun, name: str, n: int = 200) -> sc.View:
    boot = st.Resampler(st.Bootstrap(n, 20261228, 0.95))
    model = sc.Model(sc._role(stored, name), name, stored)
    return sc.View(model, settings(), boot, 0.05, READINGS)


def test_a_store_that_could_detect_everything_has_untestable_seams_and_says_so():
    stored = synthetic({"m": role()}, separation=9.0)
    seam = sc.seam_guard(view(stored, "m"), settings())
    assert seam["not_testable"] == ["A04", "A05"]
    assert seam["note"] == sc.SEAM_NOTE
    assert seam["state"] == "pass"  # the false-alarm half still decides


def test_a_clean_treatment_passes_the_guards_and_a_noisy_shuffle_fails_the_reliance_rule():
    e1 = synthetic({"e1": role()}, reliance=3.0, seed=1)
    e2 = synthetic({"e2": role("e2")}, reliance=0.0, seed=2)
    out = sc.compare_pair(view(e1, "e1"), view(e2, "e2"), settings())
    assert out["primary"]["parts_met"]["reliance_e2_minus_e1"] is True
    assert out["primary"]["parts_met"]["e2_reliance_at_most_max"] is True
    assert out["trim"]["state"] == "pass" and out["accuracy"]["state"] == "read"
    worse = sc.compare_pair(view(e2, "e2"), view(e1, "e1"), settings())
    assert worse["primary"]["state"] == "fail"


def test_an_attack_the_store_lacks_makes_the_trim_guard_unreadable():
    e1, e2 = synthetic({"e1": role()}), synthetic({"e2": role("e2")})
    got = sc.trim_guard(view(e1, "e1"), view(e2, "e2"), settings(trim_attacks=("A07",)))
    assert got["state"] == "not_readable"


def test_reported_values_are_there_and_carry_their_counts():
    stored = synthetic({"m": role()})
    out = sc.reported(view(stored, "m"), settings())
    assert set(out["treated_minus_natural_eer"]) == {"pooled", "A04", "A05"}
    donor = out["shuffle_test_by_donor_class"]
    assert donor["donor_bonafide"]["n_clips"] + donor["donor_spoof"]["n_clips"] == 60
    assert sum(b["n_clips"] for b in out["eer_by_length_seconds"].values()) == 60
    assert out["median_shift_over_class_gap"]["class_gap"] > 0
    assert set(out["column_split"]) == {"bonafide", "A04", "A05"}
    assert out["column_split"]["A04"]["n_clips"] == 15


def test_a_class_gap_of_zero_or_less_gives_no_ratio():
    stored = synthetic({"m": role()}, separation=-2.0)
    got = sc.median_shift_over_gap(view(stored, "m"))
    assert got["bonafide"] is None and got["state"] == "not_readable"


# -- 19. fail closed ----------------------------------------------------------------------


def test_a_group_with_one_class_is_not_readable_never_a_pass():
    stored = synthetic({"m": role()})
    v = view(stored, "m")
    only_spoof = v.clips.where(v.clips.is_spoof)
    v.clips = only_spoof
    assert sc.seam_guard(v, settings())["state"] == "not_readable"
    assert v.reliance_reading() == "not_readable"
    assert reading_of(diff(None), diff(-1, -1), diff(0.0, 0.0), settings())["state"] == (
        "not_readable"
    )


def test_one_speaker_gives_no_interval_and_no_pass():
    clips = st.Clips(("a", "b", "c", "d"), ("bonafide", "bonafide", "A01", "A01"), ("S",) * 4)
    got = st.combined_difference(
        clips, [(1, {"a": 0, "b": 1, "c": 2, "d": 3}, "eer", 0)], st.Bootstrap(50, 1, 0.95)
    )
    assert got["ci_upper"] is None and sc.below_zero(got) is None


# -- 12 to 14. stores, roles and pairing ---------------------------------------------------


def stage2_stores() -> tuple[ss.StoredRun, ss.StoredRun]:
    return synthetic({"c": role()}), synthetic({"t": role("e2")})


def test_the_shared_settings_are_the_designs_list():
    assert sc.PAIRED_SETTINGS == (
        "probes",
        "edge_policy",
        "evaluation_protocol",
        "robustness_spec",
        "cnn_study",
        "reservation",
        "manifest",
        "compare",
    )


def test_two_good_stores_pair_even_with_other_pins_and_catalog():
    a, b = stage2_stores()
    b.run["settings_sha256"]["bundle_pins"] = "9" * 64
    b.run["settings_sha256"]["catalog"] = "8" * 64
    b.run["git_commit"] = "other"
    for stored in (a, b):
        sc.check_store(stored, settings())
    sc.pair_stores([a, b])


def _set(run: dict, path: str, value: Any) -> None:
    *head, last = path.split(".")
    for key in head:
        run = run[key]
    run[last] = value


@pytest.mark.parametrize(
    ("path", "value", "field"),
    [
        ("subset_sha256", "f" * 64, "subset_sha256"),
        ("donor_sha256.shuffle-test", "f" * 64, "donor_sha256"),
        ("room_tone.spoof.sha256", "f" * 64, "room_tone"),
        ("seeds.bootstrap", 1, "seeds"),
        ("sample_rate_hz", 8000, "sample_rate_hz"),
        ("edit_sha256.treated", "f" * 64, "edit_sha256"),
        ("all_spoof", True, "all_spoof"),
        *((f"settings_sha256.{k}", "f" * 64, f"settings_sha256.{k}") for k in sc.PAIRED_SETTINGS),
    ],
)
def test_each_field_two_stores_must_share_is_refused_by_name(path, value, field):
    a, b = stage2_stores()
    _set(b.run, path, value)
    assert refused("stores_not_paired", sc.pair_stores, [a, b]).details["field"] == field


def test_other_clips_facts_or_edits_are_refused():
    a, b = stage2_stores()
    b.select[b.ids[0]]["speaker_id"] = "elsewhere"
    assert refused("stores_not_paired", sc.pair_stores, [a, b]).details["field"] == "facts"
    a, b = stage2_stores()
    b.edits["trim-30"][b.ids[0]] = "short_core"
    assert refused("stores_not_paired", sc.pair_stores, [a, b]).details["field"] == "edits"


@pytest.mark.parametrize(
    ("path", "value", "reason", "field"),
    [
        ("smoke", True, "smoke_store", None),
        ("max_clips_per_group", 6, "smoke_store", None),
        ("probes_sha256", "f" * 64, "stores_not_paired", "probes_sha256"),
        ("settings_sha256.compare", "f" * 64, "stores_not_paired", "settings_sha256.compare"),
        ("tracked_files_clean", False, "stores_not_paired", "tracked_files_clean"),
        (
            "code_state_after_scoring",
            {"clean": False},
            "stores_not_paired",
            "code_state_after_scoring",
        ),
        ("edit_sha256", None, "stores_not_paired", "edit_sha256"),
        ("donor_sha256.shuffle-control", "f" * 64, "stores_not_paired", "donor_sha256"),
    ],
)
def test_a_store_that_is_not_a_full_v3_run_of_these_settings_is_refused(path, value, reason, field):
    stored = synthetic({"c": role()})
    _set(stored.run, path, value)
    got = refused(reason, sc.check_store, stored, settings())
    assert got.details.get("field") == field


def test_donors_drawn_again_must_be_the_recorded_ones():
    """A clip marked short never donates, so its donees' donors change."""

    stored = synthetic({"c": role()})
    for clip_id in stored.ids[:20]:
        stored.select[clip_id]["short_core"] = "1"
    assert refused("stores_not_paired", sc.check_donors, stored).details["field"] == "donor_sha256"


@pytest.mark.parametrize("key", ["stage", "arm", "checkpoint_role"])
def test_a_store_without_roles_is_refused(key):
    entry = role()
    entry.pop(key)
    stored = synthetic({"c": entry})
    refused("store_without_roles", sc.models_of, [stored])


def test_a_control_model_under_e2_is_refused():
    stored = synthetic({"c": {**role("e2"), "arm": "control"}})
    refused("wrong_stage_models", sc.models_of, [stored])


def test_missing_and_repeated_roles_are_refused_and_others_ignored():
    a = synthetic({"c": role(), "nb": role(checkpoint="natural_best")})
    b = synthetic({"t": role("e2")})
    models = sc.models_of([a, b])
    required = [
        sc.Role("e1", "control", "clean", 20261004, "shuffle_best"),
        sc.Role("e2", "treated", "clean", 20261004, "shuffle_best"),
    ]
    chosen, ignored = sc.pick(models, required)
    assert [m.name for m in chosen.values()] == ["c", "t"]
    assert ignored == ["e1/clean/20261004/natural_best"]
    missing = required + [sc.Role("e2", "treated", "clean", 20261005, "shuffle_best")]
    assert refused("wrong_stage_models", sc.pick, models, missing).details["missing"]
    twice = sc.models_of([a, synthetic({"c2": role()})])
    assert refused("wrong_stage_models", sc.pick, twice, required[:1]).details["repeated"]


# -- 20 and 22. edit fingerprints and the whole-role scores --------------------------------


def test_one_sample_or_one_skip_reason_changes_the_edit_fingerprint():
    def digest(entries) -> str:
        d = sp.EditDigest()
        for clip_id, wave, how in entries:
            d.add(clip_id, wave, how)
        return d.hexdigest()

    wave = np.linspace(-1, 1, 100, dtype=np.float32)
    moved = wave.copy()
    moved[50] += 1e-7
    base = digest([("a", wave, "edited"), ("b", None, "short_core")])
    assert base == digest([("b", None, "short_core"), ("a", wave, "edited")])  # order-free
    assert base != digest([("a", moved, "edited"), ("b", None, "short_core")])
    assert base != digest([("a", wave, "edited"), ("b", None, "kept_original")])
    assert base != digest([("a", wave.view(np.int32), "edited"), ("b", None, "short_core")])


@pytest.mark.parametrize("text", ["", "nan", "inf", "x"])
def test_a_whole_role_score_that_is_not_a_number_is_refused(text):
    refused("store_mismatch", ss._finite, text, "natural_select.csv")


def test_importing_the_command_loads_no_torch():
    code = (
        "import sys; import voice_detector.silence_compare, voice_detector.cli; "
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    assert out.stdout.strip() == "False"


# -- end to end: probe-dev v3 stores with fake scorers, then compare-silence -------------------


CLEAN_TREE = type("State", (), {"commit": "c0ffee", "changed": (), "root": None})()


def probe_config(folder: Path) -> tuple[Path, Path]:
    """Small copies of probes_e1e2.yaml and compare_e1e2.yaml that agree with each other."""

    from test_silence_run import PER_GROUP

    folder.mkdir(parents=True, exist_ok=True)
    text = PROBES_V3.read_text(encoding="utf-8")
    for old, new in (
        ("n_resamples: 10000", "n_resamples: 60"),
        ("spoof_per_attack: 500", f"spoof_per_attack: {PER_GROUP - 1}"),
    ):
        text = text.replace(old, new)
    (folder / "probes_e1e2.yaml").write_text(text, encoding="utf-8")
    (folder / "edge_policy.yaml").write_bytes((PROBES_V3.parent / "edge_policy.yaml").read_bytes())
    compare = (
        filled(BLANK_TEXT)
        .replace("n_resamples: 10000, confidence_level", "n_resamples: 60, confidence_level")
        .replace("attacks: [A04, A05]", "attacks: [A01, A02]")  # the fixture's attacks
    )
    (folder / "compare_e1e2.yaml").write_text(compare, encoding="utf-8")
    return folder / "probes_e1e2.yaml", folder / "compare_e1e2.yaml"


def probe_store(tmp_path: Path, config: Path, models: dict[str, tuple[float, dict]]) -> Path:
    """One v3 probe-dev run; ``models`` maps a run label to (fake scale, role)."""

    from test_silence_run import SR, Decodes, FakeScorer, make_preflight, synth
    from test_silence_stats import _tolerances

    from voice_detector.metrics import SCORE_DIRECTION, evaluate_clip_scores

    probes, compare = config
    pre = make_preflight(tmp_path, models=tuple(models))
    pre.settings = sp.load_probe_settings(probes, sample_rate_hz=SR)
    pre.inputs = dataclasses.replace(pre.inputs, probes_path=probes, compare_settings_path=compare)
    pre.hashes = {
        **{k: k[0] * 64 for k in sc.PAIRED_SETTINGS},
        "probes": pre.settings.sha256,
        "edge_policy": pre.settings.treatment_sha256,
        "compare": hashlib.sha256(compare.read_bytes()).hexdigest(),
    }
    pre.tolerances = _tolerances()
    select = sorted(pre.select, key=lambda r: str(r["clip_id"]))
    for bundle in pre.bundles:
        scale, r = models[bundle.pin.name]
        bundle.pin = sp.BundlePin(
            bundle.pin.name,
            "0" * 64,
            r["stage"],
            r["family"],
            r["seed"],
            r["arm"],
            r["checkpoint_role"],
        )
        values = [
            float(
                np.mean(
                    FakeScorer(scale).score_with_columns(synth(str(x["clip_id"]))).window_scores
                )
            )
            for x in select
        ]
        bundle.descriptor.run_record["dev_select_metrics"] = evaluate_clip_scores(
            [str(x["clip_id"]) for x in select],
            [str(x["label"]) for x in select],
            np.array(values),
            threshold=0.0,
            score_direction=SCORE_DIRECTION,
        ).as_dict()
    sp.run_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=lambda b: FakeScorer(models[b.pin.name][0]),
        decode=Decodes(),
    )
    return pre.out_dir


STAGE1 = {
    f"control_clean_{seed}_{cp}": (scale, role("e1", "clean", seed, cp))
    for seed, scale0 in ((20261004, 1.0), (20261005, -0.5))
    for cp, scale in (("natural_best", scale0), ("shuffle_best", scale0 * 1.5))
}
STAGE2 = {
    f"treated_clean_{seed}_shuffle_best": (scale, role("e2", "clean", seed, "shuffle_best"))
    for seed, scale in ((20261004, 0.8), (20261005, -0.7))
}


@pytest.fixture(scope="module")
def stores(tmp_path_factory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("compare")
    config = probe_config(tmp / "configs")
    return {
        "config": config,
        "e1": probe_store(tmp / "e1", config, STAGE1),
        "e2": probe_store(tmp / "e2", config, STAGE2),
        "tmp": tmp,
    }


def compare(stores, stage: int, *dirs: Path, report: Path, **kwargs) -> dict[str, Any]:
    return sc.run_compare(
        sc.CompareInputs(kwargs.pop("settings", stores["config"][1]), stage, dirs, report),
        code_state=lambda: CLEAN_TREE,
        is_tracked=kwargs.pop("is_tracked", lambda *_: True),
    )


def test_probe_dev_records_each_bundles_role_and_edit_fingerprints(stores):
    stored = ss.load_store(stores["e1"])
    for name, (_, r) in STAGE1.items():
        entry = stored.run["bundles"][name]
        assert {k: entry[k] for k in ("stage", "arm", "checkpoint_role")} == {
            "stage": r["stage"],
            "arm": r["arm"],
            "checkpoint_role": r["checkpoint_role"],
        }
    assert set(stored.run["edit_sha256"]) == set(stored.scores)
    assert (
        stored.run["settings_sha256"]["compare"]
        == sc.load_compare_settings(stores["config"][1]).sha256
    )
    assert set(stored.select) >= set(stored.ids)
    assert set(stored.natural_select) == set(STAGE1)


def test_two_runs_of_the_same_edits_have_the_same_fingerprints(stores):
    a, b = ss.load_store(stores["e1"]), ss.load_store(stores["e2"])
    assert a.run["edit_sha256"] == b.run["edit_sha256"]


def test_stage1_reads_e1_and_writes_a_report_with_no_ids(stores):
    report = stores["tmp"] / "stage1.json"
    out = compare(stores, 1, stores["e1"], report=report)
    assert out["status"] == "compared" and out["outcome"]
    text = report.read_text(encoding="utf-8")
    body = json.loads(text)
    assert body["schema_version"] == sc.REPORT_VERSION and body["stage"] == 1
    assert set(body["outcome"]["rows"]) <= set(sc.OUTCOMES)
    stored = ss.load_store(stores["e1"])
    for clip_id in stored.select:
        assert clip_id not in text
    for speaker in {row["speaker_id"] for row in stored.select.values()}:
        assert f'"{speaker}"' not in text
    assert str(stores["tmp"]) not in text and stored.run["hostname"] not in text
    assert_words(body)


def assert_words(body: Mapping[str, Any]) -> None:
    keys: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            keys.update(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(body)
    named = {k for k in keys if not k[:1].isdigit() and not k.startswith(("A0", "A1"))}
    named -= {k for k in keys if "/" in k or k.endswith("s") and k[:1].isdigit()}
    assert named <= set(sc.REPORT_WORDS.split()), sorted(named - set(sc.REPORT_WORDS.split()))


def test_stage2_pairs_stores_scored_apart_and_names_a_real_row(stores):
    report = stores["tmp"] / "stage2.json"
    out = compare(stores, 2, stores["e1"], stores["e2"], report=report)
    body = json.loads(report.read_text(encoding="utf-8"))
    states = {
        k: [p[k]["state"] for p in body["pairs"].values()]
        for k in ("primary", "accuracy", "trim", "seam")
    }
    assert "not_readable" not in sum(states.values(), []), states
    assert out["outcome"] == sc.stage2_rows(body["pairs"]) != ["no_reading"]
    assert set(out["outcome"]) <= {
        "stage3",
        "stop_collapse",
        "no_retry_at_most_one_e3",
        "owner_decides_costly",
    }
    assert set(body["pairs"]) == {"clean/20261004", "clean/20261005"}
    assert body["ignored_models"] == sorted(
        role_text
        for role_text in (sc.Role(**r).text() for _, r in STAGE1.values())
        if role_text.endswith("natural_best")
    )
    assert_words(body)


def test_a_store_folder_named_for_another_arm_changes_nothing(stores):
    import shutil

    moved = stores["tmp"] / "treated_clean_20261004"
    shutil.copytree(stores["e1"], moved)
    first, second = stores["tmp"] / "a.json", stores["tmp"] / "b.json"
    compare(stores, 1, stores["e1"], report=first)
    compare(stores, 1, moved, report=second)
    assert first.read_bytes() == second.read_bytes()


def test_e1_alone_is_not_a_stage2(stores):
    refused("wrong_stage_models", compare, stores, 2, stores["e1"], report=stores["tmp"] / "x.json")


def test_settings_that_are_not_committed_or_not_the_runs_are_refused(stores):
    refused(
        "settings_not_tracked",
        compare,
        stores,
        1,
        stores["e1"],
        report=stores["tmp"] / "x.json",
        is_tracked=lambda *_: False,
    )
    other = stores["tmp"] / "other"
    _, changed = probe_config(other)
    changed.write_text(changed.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    got = refused(
        "stores_not_paired",
        compare,
        stores,
        1,
        stores["e1"],
        report=stores["tmp"] / "x.json",
        settings=changed,
    )
    assert got.details["field"] == "settings_sha256.compare"


def test_incomplete_settings_read_stage1_but_never_stage2(stores, tmp_path):
    probes, _ = probe_config(tmp_path)
    blank = tmp_path / "compare_e1e2.yaml"
    blank.write_text(
        BLANK_TEXT.replace(
            "n_resamples: 10000, confidence_level", "n_resamples: 60, confidence_level"
        ),
        encoding="utf-8",
    )
    refused(
        "compare_settings_incomplete",
        compare,
        stores,
        2,
        stores["e1"],
        stores["e2"],
        report=tmp_path / "x.json",
        settings=blank,
    )


def test_a_file_there_that_is_not_a_compare_report_is_refused(stores, tmp_path):
    target = tmp_path / "taken.json"
    target.write_text('{"schema_version": "something-else"}', encoding="utf-8")
    refused("report_exists", compare, stores, 1, stores["e1"], report=target)
    target.write_text("not json", encoding="utf-8")
    refused("report_exists", compare, stores, 1, stores["e1"], report=target)


def test_a_report_target_git_would_see_is_refused(stores, tmp_path):
    refused("report_target_invalid", compare, stores, 1, stores["e1"], report=tmp_path)
    tracked = ROOT / "configs" / "silence" / "compare_e1e2.yaml"
    refused("report_target_invalid", compare, stores, 1, stores["e1"], report=tracked)


def test_an_earlier_compare_report_is_replaced_and_its_hash_kept(stores, tmp_path):
    target = tmp_path / "r.json"
    first = compare(stores, 1, stores["e1"], report=target)
    second = compare(stores, 1, stores["e1"], report=target)
    assert second["replaced_report_sha256"] == first["report_sha256"]


def test_the_same_store_twice_is_refused(stores, tmp_path):
    got = refused(
        "stores_not_paired",
        compare,
        stores,
        1,
        stores["e1"],
        stores["e1"],
        report=tmp_path / "r.json",
    )
    assert got.details["field"] == "store"


# -- probe-dev: the compare settings a v3 run needs ---------------------------------------


def test_probe_dev_needs_complete_committed_compare_settings_for_v3_only(tmp_path):
    from test_silence_run import SR

    probes, compare_path = probe_config(tmp_path)
    v3 = sp.load_probe_settings(probes, sample_rate_hz=SR)
    yes, no = (lambda *_: True), (lambda *_: False)
    assert (
        sp.check_compare_settings(compare_path, v3, yes, None)
        == hashlib.sha256(compare_path.read_bytes()).hexdigest()
    )
    refused("missing_arguments", sp.check_compare_settings, None, v3, yes, None)
    refused("settings_not_tracked", sp.check_compare_settings, compare_path, v3, no, None)
    v2 = sp.load_probe_settings(ROOT / "configs/silence/probes.yaml", sample_rate_hz=SR)
    assert sp.check_compare_settings(None, v2, yes, None) is None
    refused("arguments_not_used", sp.check_compare_settings, compare_path, v2, yes, None)
    blank = tmp_path / "blank" / "compare_e1e2.yaml"
    blank.parent.mkdir()
    (blank.parent / "probes_e1e2.yaml").write_bytes(probes.read_bytes())
    blank.write_text(
        BLANK_TEXT.replace(
            "n_resamples: 10000, confidence_level", "n_resamples: 60, confidence_level"
        ),
        encoding="utf-8",
    )
    refused("compare_settings_incomplete", sp.check_compare_settings, blank, v3, yes, None)
    # The same bootstrap, but beside another probe file than the run's.
    other_probes, other = probe_config(tmp_path / "other")
    other_probes.write_text(
        other_probes.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8"
    )
    got = refused("compare_settings_invalid", sp.check_compare_settings, other, v3, yes, None)
    assert "probe settings file" in got.details["detail"]
    v3_other_boot = dataclasses.replace(v3, n_resamples=61)
    got = refused(
        "compare_settings_invalid",
        sp.check_compare_settings,
        compare_path,
        v3_other_boot,
        yes,
        None,
    )
    assert "bootstrap" in got.details["detail"]
