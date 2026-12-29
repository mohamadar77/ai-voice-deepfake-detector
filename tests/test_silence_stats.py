"""Statistics, the report and the command of probe-dev (WP3a, #84). Torch-free."""

from __future__ import annotations

import dataclasses
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_silence_run import (
    PER_GROUP,
    SCALES,
    Decodes,
    FakeScorer,
    make_preflight,
    select_rows,
    synth,
)

from voice_detector import silence_probes as sp
from voice_detector import silence_stats as st
from voice_detector import silence_store as ss
from voice_detector.bootstrap import BootstrapSpec, grouped_eer_bootstrap
from voice_detector.eval_supplementary import resample_weights
from voice_detector.exploration import find_private_content
from voice_detector.metrics import evaluate_clip_scores
from voice_detector.scoring import SCORE_DIRECTION

ROOT = Path(__file__).resolve().parents[1]
LIMITS = sp.load_probe_settings(
    ROOT / "configs" / "silence" / "probes.yaml", sample_rate_hz=16000
).readings


def diff(value, lower=None, upper=None):
    return {
        "difference": value,
        "ci_lower": value if lower is None else lower,
        "ci_upper": value if upper is None else upper,
    }


# -- test 15: readings, in fractions, at their boundaries ---------------------


@pytest.mark.parametrize(
    "pooled, attacks, expected",
    [
        (diff(0.03, 0.0101), {"A01": diff(0.0)}, "large"),  # >= 0.03 and lower > 0.01
        (diff(0.0299, 0.02), {"A01": diff(0.0)}, "inconclusive"),
        (diff(0.04, 0.01), {"A01": diff(0.0)}, "inconclusive"),  # lower must be > 0.01
        (diff(0.0, -0.01, 0.01), {"A01": diff(0.05, 0.0201)}, "large"),
        (diff(0.0, -0.01, 0.01), {"A01": diff(0.05, 0.02)}, "inconclusive"),
        (diff(0.0, -0.01, 0.01), {"A01": diff(0.0499, 0.03)}, "inconclusive"),
        (diff(0.01, 0.0, 0.02), {"A01": diff(0.03), "A02": diff(-0.01)}, "small"),
        (diff(0.01, 0.0, 0.0201), {"A01": diff(0.0)}, "inconclusive"),
        (diff(0.01, 0.0, 0.02), {"A01": diff(0.0301)}, "inconclusive"),
        (
            {"difference": 0.01, "ci_lower": 0.0, "ci_upper": None},
            {"A01": diff(0.0)},
            "inconclusive",
        ),  # no interval
    ],
)
def test_readings_use_fractions_and_their_boundaries(pooled, attacks, expected):
    assert st.reading({st.POOLED: pooled, **attacks}, LIMITS)["reading"] == expected


def test_a_reliance_of_four_points_is_large_not_small():
    """0.04 is 4 points: large. Limits read as points (3, 1) would call it small."""

    result = st.reading({st.POOLED: diff(0.04, 0.02, 0.06), "A01": diff(0.01)}, LIMITS)
    assert result["reading"] == "large" and result["large_pooled"]


# -- test 16: paired intervals ----------------------------------------------------


def clips_and_scores(n_speakers=8, per=12, seed=0):
    rng = np.random.default_rng(seed)
    ids, groups, speakers, scores = [], [], [], {}
    for s in range(n_speakers):
        for i in range(per):
            group = ("bonafide", "A01", "A02")[i % 3]
            clip_id = f"c{s}_{i}"
            ids.append(clip_id)
            groups.append(group)
            speakers.append(f"s{s}")
            scores[clip_id] = rng.normal(0.0 if group == "bonafide" else 1.0)
    return st.Clips(tuple(ids), tuple(groups), tuple(speakers)), scores


BOOT = st.Bootstrap(n_resamples=400, seed=3, confidence_level=0.95)


def test_a_constant_shift_gives_a_zero_width_interval():
    clips, scores = clips_and_scores()
    shifted = {c: v + 2.5 for c, v in scores.items()}
    result = st.paired_difference(clips, shifted, scores, BOOT)
    assert result["difference"] == 0.0
    assert result["ci_lower"] == result["ci_upper"] == 0.0


def test_a_real_difference_has_an_interval_around_it():
    clips, scores = clips_and_scores()
    worse = {c: v + (1.5 if c.endswith(("_0", "_3")) else 0.0) for c, v in scores.items()}
    result = st.paired_difference(clips, worse, scores, BOOT)
    assert result["ci_lower"] <= result["difference"] <= result["ci_upper"]
    assert result["ci_upper"] > result["ci_lower"]
    assert result["n_speakers"] == 8


def test_missing_scores_are_left_out_and_counted():
    clips, scores = clips_and_scores()
    some = {c: (None if c.endswith("_1") else v) for c, v in scores.items()}
    result = st.paired_difference(clips, some, scores, BOOT)
    assert result["n_excluded"] == {"minuend": 8, "subtrahend": 0}


def test_the_eer_is_the_metrics_eer():
    clips, scores = clips_and_scores()
    values = st.scores_of(clips, scores)
    expected = evaluate_clip_scores(
        list(clips.ids),
        ["bonafide" if g == "bonafide" else "spoof" for g in clips.groups],
        values,
        threshold=0.0,
        score_direction=SCORE_DIRECTION,
    ).eer
    assert st.eer(values, clips.is_spoof) == pytest.approx(expected, abs=1e-12)


# -- tests 17 and 18: the whole run on synthetic audio ------------------------------


def gated_preflight(tmp_path: Path, rows=None) -> sp.Preflight:
    """A preflight whose fake bundles record the fake scorer's own select metrics."""

    pre = make_preflight(tmp_path, rows=rows)
    pre.settings = dataclasses.replace(pre.settings, n_resamples=200)
    pre.tolerances = _tolerances()
    select = sorted(pre.select, key=lambda r: str(r["clip_id"]))
    for bundle in pre.bundles:
        scorer = FakeScorer(SCALES[bundle.pin.name])
        values = [
            float(np.mean(scorer.score_with_columns(synth(str(r["clip_id"]))).window_scores))
            for r in select
        ]
        bundle.descriptor.run_record["dev_select_metrics"] = evaluate_clip_scores(
            [str(r["clip_id"]) for r in select],
            [str(r["label"]) for r in select],
            np.array(values),
            threshold=0.0,
            score_direction=SCORE_DIRECTION,
        ).as_dict()
    return pre


def _tolerances():
    from voice_detector.eval_scoring import ParityTolerances

    return ParityTolerances(1e-5, 1e-4, 2)


def full_run(tmp_path: Path, rows=None) -> dict:
    pre = gated_preflight(tmp_path, rows=rows)
    pre.settings = dataclasses.replace(pre.settings, spoof_per_attack=PER_GROUP - 1)
    outcome = sp.run_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=lambda bundle: FakeScorer(SCALES[bundle.pin.name]),
        decode=Decodes(),
    )
    return outcome, json.loads(pre.report_path.read_text())


def test_the_whole_run_writes_a_report_with_no_private_content(tmp_path):
    outcome, report = full_run(tmp_path)
    assert outcome["status"] == "complete"
    assert set(outcome["readings"]) == {"m_a", "m_b"}
    assert report["schema_version"] == sp.REPORT_VERSION
    assert set(report) >= {
        "provenance",
        "subset",
        "room_tone",
        "gate",
        "edits",
        "models",
        "notes",
        "rerun_history",
    }
    assert all(entry["within_tolerance"] for entry in report["gate"].values())
    text = (tmp_path / "report.json").read_text()
    assert find_private_content(text) == []
    for clip in select_rows():
        assert clip["clip_id"] not in text and f'"{clip["speaker_id"]}"' not in text
    model = report["models"]["m_a"]
    assert set(model["conditions"]) == set(sp.CONDITIONS)
    assert set(model["all_clips"]["reliance"]) == {"pooled", "A01", "A02"}
    assert set(model["all_clips"]["h2"]) == {name for name, _, _ in sp.H2_CONTRASTS}
    assert model["all_clips"]["reading"]["reading"] in ("large", "small", "inconclusive")
    assert report["room_tone"]["note"] == sp.ROOM_TONE_NOTE
    assert not (tmp_path / "store" / ss.UNFINISHED_NAME).exists()


def test_the_report_does_not_depend_on_row_order(tmp_path):
    _, first = full_run(tmp_path / "a")
    rows = select_rows()
    random.Random(9).shuffle(rows)
    _, second = full_run(tmp_path / "b", rows=rows)
    assert first["models"] == second["models"]
    assert first["subset"] == second["subset"]
    assert first["edits"] == second["edits"]
    assert first["provenance"]["donor_sha256"] == second["provenance"]["donor_sha256"]


def test_the_own_point_is_chosen_once_on_natural(tmp_path):
    _, report = full_run(tmp_path)
    store = tmp_path / "store"
    for model in ("m_a", "m_b"):
        stats = report["models"][model]
        threshold = stats["own_5pct_point"]["threshold"]
        natural = {
            r["clip_id"]: float(r["score"])
            for r in ss.read_condition(store, "natural")
            if r["model"] == model
        }
        groups = {r["clip_id"]: r["group"] for r in ss.read_condition(store, "natural")}
        bona = [c for c in natural if groups[c] == "bonafide"]
        clips = st.Clips(
            tuple(natural), tuple(groups[c] for c in natural), tuple("s" for _ in natural)
        )
        assert threshold == st.own_threshold(clips, natural, 0.05)
        for condition in sp.CONDITIONS:
            rows = {
                r["clip_id"]: float(r["score"])
                for r in ss.read_condition(store, condition)
                if r["model"] == model
            }
            expected = float(np.mean([rows[c] >= threshold for c in bona]))
            got = stats["conditions"][condition]["bonafide"]["at_own_5pct_point"]
            assert got["false_alarm_rate"] == expected, condition


def test_own_threshold_reads_natural_scores_only():
    clips, scores = clips_and_scores()
    threshold = st.own_threshold(clips, scores, 0.05)
    bona = st.scores_of(clips.where(~clips.is_spoof), scores)
    assert (bona >= threshold).mean() <= 0.05
    shifted = {c: v + 10 for c, v in scores.items()}
    rates = st.rates(st.scores_of(clips, shifted), clips.is_spoof, threshold)
    assert rates["false_alarm_rate"] == 1.0  # the shifted condition keeps natural's point


# -- test 19: the command -------------------------------------------------------------


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    code = (
        "import json, sys\n"
        "from voice_detector.cli import main\n"
        f"code = main({list(args)!r})\n"
        "assert 'torch' not in sys.modules and 'torchaudio' not in sys.modules, 'torch imported'\n"
        "sys.exit(code)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=False
    )


def cli_args(tmp_path: Path, **override: str) -> list[str]:
    values = {
        "--probes": str(ROOT / "configs" / "silence" / "probes.yaml"),
        "--bundle": str(tmp_path / "cnn_clean_seed1"),
        "--bundle-pins": str(ROOT / "configs" / "silence" / "bundle_pins.yaml"),
        "--manifest-dir": str(tmp_path / "manifest"),
        "--reservation": str(ROOT / "reports" / "dev_reservation_frozen.json"),
        "--out-dir": str(tmp_path / "out" / "store"),
        "--report": str(tmp_path / "out" / "report.json"),
        **override,
    }
    return [item for pair in values.items() for item in pair]


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"--report": "{tmp}/out/store/report.json"}, "output_paths_overlap"),
        ({"--report": str(ROOT / "reports" / "silence_probes.json")}, "report_path_not_ignored"),
        ({"--max-clips": "0"}, "invalid_max_clips"),
    ],
)
def test_cli_refusals_are_json_and_import_no_torch(tmp_path, override, reason):
    override = {k: v.replace("{tmp}", str(tmp_path)) for k, v in override.items()}
    done = run_cli("probe-dev", *cli_args(tmp_path, **override))
    assert done.returncode == 1, done.stderr
    payload = json.loads(done.stdout)
    assert payload["status"] == "refused" and payload["reason"] == reason


def test_importing_the_modules_and_the_parser_imports_no_torch():
    code = (
        "import sys\n"
        "import voice_detector.silence_probes, voice_detector.silence_stats\n"
        "from voice_detector.cli import build_parser\n"
        "assert 'probe-dev' in build_parser()._subparsers._group_actions[0].choices\n"
        "assert 'torch' not in sys.modules and 'torchaudio' not in sys.modules\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=False
    )
    assert done.returncode == 0, done.stderr


# -- refusals after decoding starts ------------------------------------------------


def test_audio_that_differs_from_its_checksum_is_refused(tmp_path):
    import hashlib

    import soundfile

    path = tmp_path / "clip.flac"
    soundfile.write(path, synth("D_bonafide_01"), 16000)
    row = {"clip_id": "D_x", "local_path": str(path)}
    decode = sp.verified_decoder(16000)
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    assert decode({**row, "checksum_sha256": good}).size > 0
    with pytest.raises(sp.ProbeRefused) as caught:
        decode({**row, "checksum_sha256": "0" * 64})
    assert caught.value.reason == "audio_checksum_mismatch"


@pytest.mark.parametrize("leak", ["LA_D_1234567", "LA_0079", "/Users/someone/data/x.flac"])
def test_a_report_with_private_content_is_refused_and_not_written(tmp_path, leak):
    pre = make_preflight(tmp_path)
    with pytest.raises(sp.ProbeRefused) as caught:
        sp.write_report(
            {"models": {"m": {"note": f"worst clip {leak}"}}},
            report_path=pre.report_path,
            out_dir=pre.out_dir,
        )
    assert caught.value.reason == "private_content_in_report"
    assert not pre.report_path.exists()


# -- review fixes --------------------------------------------------------------------


def test_a_clip_missing_on_one_side_is_dropped_from_both():
    clips, scores = clips_and_scores()
    some = {c: (None if c == "c0_1" else v) for c, v in scores.items()}
    result = st.paired_difference(clips, some, scores, BOOT)
    assert result["difference"] == result["ci_lower"] == result["ci_upper"] == 0.0
    assert result["n_paired"] == result["n_clips"] - 1


def test_one_speaker_gives_a_difference_without_an_interval():
    clips, scores = clips_and_scores(n_speakers=1)
    result = st.paired_difference(clips, scores, scores, BOOT)
    assert result["difference"] == 0.0 and result["ci_lower"] is None


def test_a_smoke_run_gives_no_reading(tmp_path):
    pre = make_preflight(tmp_path, max_clips=PER_GROUP)
    pre.settings = dataclasses.replace(pre.settings, n_resamples=50)
    outcome = sp.run_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=lambda bundle: FakeScorer(SCALES[bundle.pin.name]),
        decode=Decodes(),
    )
    assert outcome["status"] == "smoke" and set(outcome["readings"].values()) == {None}
    report = json.loads(pre.report_path.read_text())
    for entry in report["models"].values():
        assert entry["all_clips"]["reading"] is None
        assert entry["without_silent_last_window"]["reading"] is None


# -- the bootstrap population is the paired speakers (#84) ---------------------------


def with_unpaired_speakers(n_paired: int, names: tuple[str, ...], side: int = 0):
    """``clips_and_scores`` plus speakers whose clips have no score on one side.

    The extra speaker names sort before ``s0``, so counting them would move every
    paired speaker's place in the draw.
    """

    clips, scores = clips_and_scores(n_speakers=n_paired)
    ids, groups, speakers = list(clips.ids), list(clips.groups), list(clips.speakers)
    minuend = {c: (v * 0.5 if c[-1] in "02468" else v) for c, v in scores.items()}
    subtrahend = dict(scores)
    for name in names:
        for i, group in enumerate(("bonafide", "A01", "A02")):
            clip_id = f"{name}_{i}"
            ids.append(clip_id)
            groups.append(group)
            speakers.append(name)
            minuend[clip_id], subtrahend[clip_id] = 0.5, 0.5
            (minuend, subtrahend)[side][clip_id] = None
    return st.Clips(tuple(ids), tuple(groups), tuple(speakers)), minuend, subtrahend


INTERVAL = ("difference", "ci_lower", "ci_upper", "n_valid_resamples", "n_speakers")


@pytest.mark.parametrize("side", [0, 1])
def test_a_speaker_without_paired_clips_is_not_resampled(side):
    clips, minuend, subtrahend = with_unpaired_speakers(8, ("a0", "a1", "a2"), side)
    result = st.paired_difference(clips, minuend, subtrahend, BOOT)
    paired = clips.where(np.array([not s.startswith("a") for s in clips.speakers]))
    expected = st.paired_difference(paired, minuend, subtrahend, BOOT)
    assert {k: result[k] for k in INTERVAL} == {k: expected[k] for k in INTERVAL}
    assert result["n_speakers"] == 8
    assert result["n_clips"] == len(clips.ids) and result["n_paired"] == len(paired.ids)


def test_one_paired_speaker_among_many_gets_no_interval():
    clips, minuend, subtrahend = with_unpaired_speakers(1, ("a0", "a1", "a2", "a3", "a4", "a5"))
    result = st.paired_difference(clips, minuend, subtrahend, BOOT)
    assert result["difference"] is not None and result["n_speakers"] == 1
    assert result["ci_lower"] is None and result["ci_upper"] is None
    assert result["n_valid_resamples"] == 0


def test_two_paired_speakers_get_an_interval():
    clips, scores = clips_and_scores(n_speakers=2)
    worse = {c: (v * 0.5 if c[-1] in "02468" else v) for c, v in scores.items()}
    result = st.paired_difference(clips, worse, scores, BOOT)
    assert result["n_speakers"] == 2 and result["ci_lower"] is not None


def test_a_speaker_with_bona_fide_clips_only_is_still_resampled():
    clips, scores = clips_and_scores(n_speakers=2)
    keep = np.array(
        [s == "s0" or g == "bonafide" for s, g in zip(clips.speakers, clips.groups, strict=True)]
    )
    result = st.paired_difference(clips.where(keep), scores, scores, BOOT)
    assert result["n_speakers"] == 2 and result["ci_lower"] is not None


def test_no_paired_clip_gives_no_difference_and_no_speaker():
    clips, scores = clips_and_scores()
    result = st.paired_difference(clips, dict.fromkeys(scores), scores, BOOT)
    assert result["difference"] is None and result["ci_lower"] is None
    assert result["n_speakers"] == 0 and result["n_paired"] == 0


def test_the_paired_bootstrap_is_deterministic():
    clips, minuend, subtrahend = with_unpaired_speakers(8, ("a0",))
    first = st.paired_difference(clips, minuend, subtrahend, BOOT)
    assert st.paired_difference(clips, minuend, subtrahend, BOOT) == first


def test_all_paired_speakers_keep_the_earlier_interval():
    """Values from c6af9d0, before the population fix."""

    clips, scores = clips_and_scores()
    worse = {c: (v * 0.5 if c[-1] in "02468" else v) for c, v in scores.items()}
    result = st.paired_difference(clips, worse, scores, BOOT)
    assert [result[k] for k in INTERVAL] == pytest.approx([0.015625, -0.046875, 0.0625, 400, 8])


# -- the report states the subset policy that was used (#84) --------------------------


@pytest.mark.parametrize(
    "inputs, smoke_cap, all_spoof, spoof_per_attack",
    [
        ({"max_clips": 5}, 5, True, 5),  # smoke implies all spoof, after the cap
        ({"max_clips": 5, "all_spoof": True}, 5, True, 5),
        ({"all_spoof": True}, None, True, PER_GROUP),
        ({}, None, False, 4),  # make_preflight declares 4 spoof clips per attack
    ],
)
def test_the_report_records_the_subset_policy_the_run_used(
    tmp_path, inputs, smoke_cap, all_spoof, spoof_per_attack
):
    pre = gated_preflight(tmp_path)
    pre.inputs = dataclasses.replace(pre.inputs, **inputs)
    pre.settings = dataclasses.replace(pre.settings, n_resamples=50)
    outcome = sp.run_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=lambda bundle: FakeScorer(SCALES[bundle.pin.name]),
        decode=Decodes(),
    )
    report = json.loads(pre.report_path.read_text())
    assert outcome["status"] == report["status"] == ("smoke" if smoke_cap else "complete")
    subset = report["subset"]
    assert (subset["all_spoof"], subset["max_clips_per_group"]) == (all_spoof, smoke_cap)
    counts = {group: entry["n_clips"] for group, entry in subset["groups"].items()}
    bonafide = smoke_cap or PER_GROUP
    assert counts == {"bonafide": bonafide, "A01": spoof_per_attack, "A02": spoof_per_attack}


# -- intervals on every value (design 5.1) ----------------------------------------


def test_an_eer_interval_is_the_grouped_eer_bootstraps():
    clips, scores = clips_and_scores()
    values = st.scores_of(clips, scores)
    resampler = st.Resampler(BOOT)
    point, draws = resampler.metric(clips, values, "eer")
    expected = grouped_eer_bootstrap(
        ["spoof" if s else "bonafide" for s in clips.is_spoof],
        values,
        clips.speakers,
        spec=BootstrapSpec(
            BOOT.confidence_level, BOOT.n_resamples, BOOT.seed, "speaker", "percentile"
        ),
    )
    got = resampler.interval(draws)
    assert point == pytest.approx(expected.point_estimate)
    interval = (expected.ci_lower, expected.ci_upper)
    assert (got["ci_lower"], got["ci_upper"]) == pytest.approx(interval)


def test_a_resampled_median_is_the_median_of_the_repeated_clips():
    clips, scores = clips_and_scores(n_speakers=5, per=7)
    values = st.scores_of(clips, scores)
    member = clips.is_spoof
    draws = st.Resampler(BOOT).median(clips, values, member)
    weights = resample_weights(5, BOOT.n_resamples, BOOT.seed)
    speaker = np.array([int(s[1:]) for s in clips.speakers])
    for b in range(0, BOOT.n_resamples, 37):
        repeated = np.repeat(values[member], weights[b][speaker[member]])
        assert draws[b] == pytest.approx(np.median(repeated))


def test_a_shared_resampler_gives_the_same_report_as_separate_ones():
    clips, scores = clips_and_scores()
    other = {c: (v * 0.5 if c[-1] in "02468" else v) for c, v in scores.items()}
    shared = st.Resampler(BOOT)
    kwargs = {"own": 0.5, "frozen": 0.0}
    for condition in (scores, other, scores):
        assert st.by_group_metrics(clips, condition, scores, boot=shared, **kwargs) == (
            st.by_group_metrics(clips, condition, scores, boot=BOOT, **kwargs)
        )


@pytest.mark.parametrize("keep", ["none", "bonafide", "one speaker"])
def test_a_group_without_both_classes_or_speakers_reports_none(keep):
    clips, scores = clips_and_scores()
    mask = {
        "none": [False for _ in clips.ids],
        "bonafide": [g == "bonafide" for g in clips.groups],
        "one speaker": [s == "s0" for s in clips.speakers],
    }[keep]
    chosen = clips.where(np.array(mask, dtype=bool))
    out = st.by_group_metrics(chosen, scores, scores, own=0.0, frozen=0.0, boot=BOOT)
    block = out[st.POOLED]
    assert block["eer_interval"]["ci_lower"] is None
    assert (block["eer"] is None) == (keep != "one speaker")
    if keep == "none":
        assert block["roc_auc"] is None and block["at_own_5pct_point"]["confusion"]["tn"] == 0
    if keep == "bonafide":
        assert block["at_own_5pct_point"]["detection_rate"] is None
        assert block["at_own_5pct_point"]["false_alarm_rate"] is not None
    json.dumps(out, allow_nan=False)


def test_the_tone_contrast_is_fake_minus_real_on_the_same_clips():
    ids = ("b0", "b1", "s0", "s1", "b2", "b3", "s2", "s3")
    clips = st.Clips(ids, ("bonafide", "bonafide", "A01", "A01") * 2, ("x",) * 4 + ("y",) * 4)
    real = {"b0": 0, "b1": 0, "b2": 0, "b3": 1, "s0": 1, "s1": 1, "s2": 1, "s3": 1}
    fake = {"b0": 1, "b1": 0, "b2": 0, "b3": 1, "s0": 0, "s1": 0, "s2": 0, "s3": 1}
    out = st.tone_contrast(clips, fake, real, threshold=0.5, boot=BOOT)
    assert out["false_alarm_rate"]["difference"] == 0.5 - 0.25
    assert out["detection_rate"]["difference"] == 0.25 - 1.0
    assert out["eer"]["difference"] == pytest.approx(
        st.eer(st.scores_of(clips, fake), clips.is_spoof)
        - st.eer(st.scores_of(clips, real), clips.is_spoof)
    )
    assert out["detection_rate"]["ci_lower"] is not None
