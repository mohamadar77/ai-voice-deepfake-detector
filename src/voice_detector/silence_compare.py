"""compare-silence (#84, WP3c): E1 against E2 from probe-dev stores, aggregates only.

Torch-free: it reads ``probe-dev`` stores and no bundle, manifest or audio. It
prints the reading the records declared before any run (design 5.3 and 6.2 to
6.5, revision 2 sections 4 to 6) and names the next step from the stage tables
in docs/reproduction.md. Every rule has three states: ``pass``, ``fail`` and
``not_readable``. A value that cannot be computed is never read as a pass or a
fail: the outcome is then ``no_reading``, which names no next step.

A higher score means more likely synthetic. Everything here is a score-level
metric on development ``select`` clips; nothing is calibrated, and a score
proves nothing about authenticity.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice_detector.silence_store import (
    ProbeRefused,
    StoredRun,
    atomic_write,
    canonical_json,
    load_store,
)

COMPARE_VERSION = "silence-compare-v1"
REPORT_VERSION = "silence-compare-report-v1"
PROBES_V3 = "silence-probes-v3"
NATURAL_BEST, SHUFFLE_BEST = "natural_best", "shuffle_best"
ARM_OF_STAGE = {"e1": "control", "e2": "treated"}
# The settings hashes two stores must share. bundle_pins and catalog are left out:
# E2's pins are added after E1 is probed, and a rebuilt catalog changes its bytes.
PAIRED_SETTINGS = (
    "probes",
    "edge_policy",
    "evaluation_protocol",
    "robustness_spec",
    "cnn_study",
    "reservation",
    "manifest",
    "compare",
)
PASS, FAIL, NOT_READABLE, NOT_TESTABLE = "pass", "fail", "not_readable", "not_testable"
SHOWN_SMALL = "meets the 6.2 rule and is small"
NOT_SHOWN_SMALL = "meets the 6.2 rule; not shown to be small"
SEAM_NOTE = "A seam cue that helps detect fakes was not ruled out."
I8_NOTE = "I8 is the variant to design next; this approves no building."
NOT_AVAILABLE = {
    "eer_by_tile_count": "the store does not hold tiles per treated window",
    "codec_and_noise": "not probed by silence-probes-v3",
    "peak_level": "not in the store",
}
NOTES = (
    "Scores, not calibrated probabilities. A score does not prove authenticity, "
    "identify a speaker, or verify spoken claims.",
    "Development select clips only. Shuffle-best was chosen on select clips with other "
    "donors, so both arms are optimistic and 'small at shuffle-best' most of all.",
    "Two seeds cannot show that the variant is better in general; every seed, the "
    "interval and the counts are reported. With 8 spoof speakers in select, per-attack "
    "intervals are wide.",
    "E2 against E1 measures the whole recipe (the edge treatment, the source of the "
    "statistics and the order of augmentation), not the edges alone.",
    "The trim and seam guard rails read point estimates, as recorded; only 6.2 reads intervals.",
    "Not an official ASVspoof result.",
)
# Every key the report can hold, scanned for private content before any statistic;
# a test holds the reports' keys to this list.
REPORT_WORDS = """
    column_split e1_eer_rise e2_eer_rise e2_reliance_reading edge_column_mean
    n_clips_with_edges speech_column_mean
    acceptable accuracy all attack_eer bonafide bootstrap bundle_hash bundle_pins_sha256
    catalog_sha256 ci_lower ci_upper class_gap codec_and_noise collapse compare_settings_sha256
    confidence_level continue_to_e2 costly described_only detail detection_rate
    detection_rate_interval detection_rise difference donor_bonafide donor_spoof e1 e1_rise e2
    e2_minus_e1 e2_reliance e2_reliance_at_most_max e2_reliance_wording e2_rise eer
    eer_by_length_seconds eer_by_tile_count fail false_alarm_rate false_alarm_rate_interval
    false_alarm_rise false_alarms free_rise frozen_threshold git_commit i8_trigger
    ignored_models inconclusive issue joblib large librosa median_shift_over_class_gap minuend
    model models n_clips n_excluded n_paired n_resamples n_select_clips n_speakers
    n_subset_clips n_valid_resamples natural natural_best natural_detection
    natural_plus_reliance_e2_minus_e1 next no_reading no_retry_at_most_one_e3 not_available
    not_readable not_testable not_triggered note notes numba numpy outcome own_5pct_point
    owner_decides_costly pairs parts_met pass passed_by pauses_inside_speech peak_level
    per_attack_descriptive per_seed phase1_family_mean_rise phase1_source_report_sha256 pooled
    primary probe_settings_sha256 provenance read reading reads reliance reliance_e2_minus_e1
    replaced_report_sha256 report_git_commit report_library_versions reported rise role rows
    run_id schema_version scikit-learn scipy seam seam_e1_reported seed select_eer
    shares_and_cap shuffle_best shuffle_test_by_donor_class small soundfile soxr spoof stage
    stage3 state stop_collapse stop_control_broken stop_crop_fix_enough stop_epoch_rule_enough
    store_sha256 stores subtrahend tell_owner_one_seed tone_fake_minus_tone_real
    tone_false_alarm_rise torch torchaudio treated treated_minus_natural_eer
    treated_minus_treated_no_fill triggered trim trim-20 trim-30 trim-40 trims unit
"""
OUTCOMES = {
    "no_reading": "A gated value could not be computed: no next step is named.",
    "stop_control_broken": "Stop: the control is broken; find out why.",
    "stop_crop_fix_enough": "Stop: the crop fix was enough.",
    "stop_epoch_rule_enough": "Stop before E2: the epoch rule was enough.",
    "tell_owner_one_seed": "Tell the owner before E2: 6.2 needs both seeds.",
    "continue_to_e2": "E2 may follow, after the owner's yes.",
    "stop_collapse": "Stop: collapse.",
    "no_retry_at_most_one_e3": "No new settings and no retry; at most one E3 variant.",
    "owner_decides_costly": "Costly: the owner decides.",
    "stage3": "Stage 3 may follow, after the owner's yes.",
    "described_only": "Stage 3 is described only: no next step is named.",
}


# ---------------------------------------------------------------------------
# Settings: configs/silence/compare_e1e2.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompareSettings:
    version: str
    declared_on: str
    probes_sha256: str
    checkpoint_compared: str
    n_resamples: int
    confidence_level: float
    bootstrap_seed: int
    stage1_family: str
    stage1_seeds: tuple[int, ...]
    control_broken_select_eer: float
    stage2_family: str
    stage2_seeds: tuple[int, ...]
    stage3_pairs: tuple[tuple[str, int], ...]
    e2_reliance_max: float
    small_reading_upper: float
    acceptable: Mapping[str, float]
    collapse: Mapping[str, float]
    trims: tuple[str, ...]
    free_rise: float
    share_of_e1: float
    share_of_phase1: float
    max_rise: float
    trim_attacks: tuple[str, ...]
    phase1_rise: Mapping[str, Mapping[str, float]] | None  # family, trim; None until supplied
    phase1_source_sha256: str | None
    seam_max_rise: float
    not_testable_above_detection: float
    tone_false_alarm_rise: float
    length_bins_seconds: tuple[float | None, ...]
    sha256: str
    path: Path
    probes_path: Path

    @property
    def complete(self) -> bool:
        return self.phase1_rise is not None


def _invalid(detail: str) -> ProbeRefused:
    return ProbeRefused("compare_settings_invalid", detail=detail)


def _keys(raw: Any, keys: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != set(keys):
        raise _invalid(f"{where} needs exactly {', '.join(keys)}")
    return raw


def _fraction(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid(f"{where} must be a number")
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise _invalid(f"{where} must be between 0 and 1")
    return float(value)


def _seed(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _invalid(f"{where} must be a non-negative whole number")
    return value


def _seeds(value: Any, where: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or len(set(map(str, value))) != len(value):
        raise _invalid(f"{where} must be a list of different seeds")
    return tuple(_seed(v, where) for v in value)


def _family(value: Any, where: str) -> str:
    if value not in ("clean", "augmented"):
        raise _invalid(f"{where} must be clean or augmented")
    return str(value)


def _sha(value: Any, where: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")):
        raise _invalid(f"{where} must be a SHA-256 in lowercase hex")
    return value


def _phase1(raw: Mapping[str, Any], trims: Sequence[str], share: float, cap: float) -> tuple:
    """The Phase 1 rises, all null or all set; half of each must be the cap or more."""

    families = ("clean", "augmented")
    values = [raw[f][t] for f in families for t in trims]
    if all(v is None for v in values) and raw["source_report_sha256"] is None:
        return None, None
    out: dict[str, dict[str, float]] = {}
    for family in families:
        out[family] = {}
        for trim in trims:
            value = _fraction(raw[family][trim], f"phase1_family_mean_rise.{family}.{trim}")
            if share * value < cap:
                raise _invalid(
                    f"phase1_family_mean_rise.{family}.{trim}: half of it is under "
                    f"{cap}, which revision 2 section 5 rules out; is it already halved?"
                )
            out[family][trim] = value
    return out, _sha(raw["source_report_sha256"], "phase1_family_mean_rise.source_report_sha256")


def load_compare_settings(path: Path) -> CompareSettings:
    """Read and check every value; refuse ``compare_settings_invalid`` otherwise."""

    import yaml

    path = Path(path)
    try:
        data = path.read_bytes()
        raw = yaml.safe_load(data)
    except (OSError, yaml.YAMLError) as exc:
        raise _invalid(f"cannot read the settings: {type(exc).__name__}") from exc
    top = (
        *("version", "declared_on", "probes", "checkpoint_compared", "bootstrap"),
        *("stage1", "stage2", "stage3", "primary", "accuracy", "trim", "seam"),
        *("i8_trigger", "length_bins_seconds"),
    )
    raw = _keys(raw, top, "the settings")
    if raw["version"] != COMPARE_VERSION:
        raise _invalid(f"version must be {COMPARE_VERSION}")
    if not isinstance(raw["declared_on"], str):
        raise _invalid("declared_on must be a quoted date")
    probes = raw["probes"]
    if not isinstance(probes, str) or "/" in probes:
        raise _invalid("probes names a file beside this one")
    probes_path = path.parent / probes
    try:
        probes_bytes = probes_path.read_bytes()
        probe_raw = yaml.safe_load(probes_bytes)
    except (OSError, yaml.YAMLError) as exc:
        raise _invalid(f"cannot read {probes}: {type(exc).__name__}") from exc
    if not isinstance(probe_raw, Mapping) or probe_raw.get("version") != PROBES_V3:
        raise _invalid(f"probes must be a {PROBES_V3} file")
    if raw["checkpoint_compared"] != SHUFFLE_BEST:
        raise _invalid("checkpoint_compared must be shuffle_best (design 5.3)")

    boot = _keys(raw["bootstrap"], ("n_resamples", "confidence_level", "seed"), "bootstrap")
    probe_boot = probe_raw.get("bootstrap", {})
    for key in ("n_resamples", "confidence_level", "seed"):
        if boot[key] != probe_boot.get(key):
            raise _invalid(f"bootstrap.{key} differs from {probes}")
    n_resamples = boot["n_resamples"]
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise _invalid("bootstrap.n_resamples must be a positive whole number")

    s1 = _keys(raw["stage1"], ("family", "seeds", "control_broken_select_eer"), "stage1")
    s2 = _keys(raw["stage2"], ("family", "seeds"), "stage2")
    s3 = _keys(raw["stage3"], ("pairs",), "stage3")
    if not isinstance(s3["pairs"], list) or not s3["pairs"]:
        raise _invalid("stage3.pairs must be a list")
    pairs = tuple(
        (
            _family(_keys(p, ("family", "seed"), "stage3.pairs")["family"], "stage3.pairs"),
            _seed(p["seed"], "stage3.pairs"),
        )
        for p in s3["pairs"]
    )
    if len(set(pairs)) != len(pairs):
        raise _invalid("stage3.pairs repeats a pair")

    primary = _keys(raw["primary"], ("e2_reliance_max", "small_reading_upper"), "primary")
    accuracy = _keys(raw["accuracy"], ("acceptable", "collapse"), "accuracy")
    acceptable = _keys(accuracy["acceptable"], ("pooled", "attack"), "accuracy.acceptable")
    collapse = _keys(accuracy["collapse"], ("pooled", "attack"), "accuracy.collapse")
    limits = {
        name: {k: _fraction(v, f"accuracy.{name}.{k}") for k, v in group.items()}
        for name, group in (("acceptable", acceptable), ("collapse", collapse))
    }
    if any(limits["acceptable"][k] > limits["collapse"][k] for k in ("pooled", "attack")):
        raise _invalid("accuracy.acceptable must not be above accuracy.collapse")

    trim = _keys(
        raw["trim"],
        (
            *("conditions", "free_rise", "share_of_e1", "share_of_phase1", "max_rise"),
            *("attacks", "phase1_family_mean_rise"),
        ),
        "trim",
    )
    trims = trim["conditions"]
    declared_trims = set(probe_raw.get("trims", {}))
    if not isinstance(trims, list) or not trims or set(trims) != declared_trims:
        raise _invalid(f"trim.conditions must be the trims of {probes}")
    attacks = trim["attacks"]
    if (
        not isinstance(attacks, list)
        or not attacks
        or not all(isinstance(a, str) and a.startswith("A") for a in attacks)
    ):
        raise _invalid("trim.attacks must name attacks")
    p1 = _keys(
        trim["phase1_family_mean_rise"],
        ("source_report_sha256", "source_path", "clean", "augmented"),
        "trim.phase1_family_mean_rise",
    )
    for family in ("clean", "augmented"):
        _keys(p1[family], trims, f"trim.phase1_family_mean_rise.{family}")
    share_p1 = _fraction(trim["share_of_phase1"], "trim.share_of_phase1")
    max_rise = _fraction(trim["max_rise"], "trim.max_rise")
    phase1, source = _phase1(p1, trims, share_p1, max_rise)

    seam = _keys(raw["seam"], ("max_rise", "not_testable_above_detection"), "seam")
    i8 = _keys(raw["i8_trigger"], ("tone_false_alarm_rise",), "i8_trigger")
    bins = raw["length_bins_seconds"]
    if (
        not isinstance(bins, list)
        or len(bins) < 2
        or bins[-1] is not None
        or not all(isinstance(b, int | float) and not isinstance(b, bool) for b in bins[:-1])
        or any(b >= c for b, c in zip(bins[:-2], bins[1:-1], strict=True))
    ):
        raise _invalid("length_bins_seconds must rise and end with null")

    return CompareSettings(
        version=raw["version"],
        declared_on=raw["declared_on"],
        probes_sha256=hashlib.sha256(probes_bytes).hexdigest(),
        checkpoint_compared=raw["checkpoint_compared"],
        n_resamples=n_resamples,
        confidence_level=_fraction(boot["confidence_level"], "bootstrap.confidence_level"),
        bootstrap_seed=_seed(boot["seed"], "bootstrap.seed"),
        stage1_family=_family(s1["family"], "stage1.family"),
        stage1_seeds=_seeds(s1["seeds"], "stage1.seeds"),
        control_broken_select_eer=_fraction(
            s1["control_broken_select_eer"], "stage1.control_broken_select_eer"
        ),
        stage2_family=_family(s2["family"], "stage2.family"),
        stage2_seeds=_seeds(s2["seeds"], "stage2.seeds"),
        stage3_pairs=pairs,
        e2_reliance_max=_fraction(primary["e2_reliance_max"], "primary.e2_reliance_max"),
        small_reading_upper=_fraction(
            primary["small_reading_upper"], "primary.small_reading_upper"
        ),
        acceptable=limits["acceptable"],
        collapse=limits["collapse"],
        trims=tuple(trims),
        free_rise=_fraction(trim["free_rise"], "trim.free_rise"),
        share_of_e1=_fraction(trim["share_of_e1"], "trim.share_of_e1"),
        share_of_phase1=share_p1,
        max_rise=max_rise,
        trim_attacks=tuple(attacks),
        phase1_rise=phase1,
        phase1_source_sha256=source,
        seam_max_rise=_fraction(seam["max_rise"], "seam.max_rise"),
        not_testable_above_detection=_fraction(
            seam["not_testable_above_detection"], "seam.not_testable_above_detection"
        ),
        tone_false_alarm_rise=_fraction(
            i8["tone_false_alarm_rise"], "i8_trigger.tone_false_alarm_rise"
        ),
        length_bins_seconds=tuple(None if b is None else float(b) for b in bins),
        sha256=hashlib.sha256(data).hexdigest(),
        path=path,
        probes_path=probes_path,
    )


# ---------------------------------------------------------------------------
# Stores: one model per role, and proof that the stores scored the same audio
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Role:
    stage: str
    arm: str
    family: str
    seed: int
    checkpoint_role: str

    def text(self) -> str:
        return f"{self.stage}/{self.family}/{self.seed}/{self.checkpoint_role}"


@dataclass(frozen=True)
class Model:
    """One model of one store, as the rules read it."""

    role: Role
    name: str
    stored: StoredRun


def _not_paired(field: str, **details: Any) -> ProbeRefused:
    return ProbeRefused("stores_not_paired", field=field, **details)


def _role(stored: StoredRun, name: str) -> Role:
    entry = stored.run["bundles"][name]
    if not all(entry.get(k) for k in ("stage", "arm", "checkpoint_role")):
        raise ProbeRefused(
            "store_without_roles",
            model=name,
            hint="probe-dev records stage, arm and checkpoint role in silence-probes-v3 runs",
        )
    role = Role(
        entry["stage"], entry["arm"], entry["family"], int(entry["seed"]), entry["checkpoint_role"]
    )
    if ARM_OF_STAGE.get(role.stage) != role.arm:
        raise ProbeRefused("wrong_stage_models", model=name, detail="the arm is not its stage's")
    return role


def check_store(stored: StoredRun, settings: CompareSettings) -> None:
    """One store, on its own: a full v3 run scored under these settings."""

    run = stored.run
    if run["smoke"] or run["max_clips_per_group"] is not None:
        raise ProbeRefused("smoke_store", hint="a smoke run is not evidence")
    if run["probes_sha256"] != settings.probes_sha256:
        raise _not_paired("probes_sha256", hint="the store was not scored with probes_e1e2.yaml")
    if run["settings_sha256"].get("compare") != settings.sha256:
        raise _not_paired(
            "settings_sha256.compare",
            hint="read the stores with the compare settings their probe run recorded",
        )
    if not run["tracked_files_clean"]:
        raise _not_paired("tracked_files_clean")
    if run.get("code_state_after_scoring") and not run["code_state_after_scoring"]["clean"]:
        raise _not_paired("code_state_after_scoring")
    edits = run.get("edit_sha256")
    if not isinstance(edits, Mapping) or set(edits) != set(stored.scores):
        raise _not_paired("edit_sha256", hint="every condition needs its edit fingerprint")
    check_donors(stored)


def check_donors(stored: StoredRun) -> None:
    """Draw the donors again from facts.csv and hold them to the recorded hashes."""

    from voice_detector.silence_probes import donor_hash, draw_donor_ids

    rows = []
    for clip_id in stored.ids:
        group = stored.select[clip_id]["group"]
        rows.append(
            {
                "clip_id": clip_id,
                "label": "bonafide" if group == "bonafide" else "spoof",
                "attack_id": None if group == "bonafide" else group,
                "official_split": "development",
                "development_role": "select",
            }
        )
    short_core = [c for c in stored.ids if stored.select[c]["short_core"] == "1"]
    seed = stored.run["seeds"]["probe"]
    for condition in ("shuffle-control", "shuffle-test"):
        try:
            drawn = donor_hash(draw_donor_ids(rows, short_core, seed, condition))
        except ValueError as exc:
            raise _not_paired("donor_sha256", condition=condition, detail=str(exc)) from exc
        if drawn != stored.run["donor_sha256"][condition]:
            raise _not_paired(
                "donor_sha256", condition=condition, detail="donors drawn again differ"
            )


def pair_stores(stores: Sequence[StoredRun]) -> None:
    """Every store holds the same clips, edits and settings; their commits may differ."""

    first = stores[0]
    for other in stores[1:]:
        a, b = first.run, other.run
        same = {
            "all_spoof": (a["all_spoof"], b["all_spoof"]),
            "subset_sha256": (a["subset_sha256"], b["subset_sha256"]),
            "donor_sha256": (a["donor_sha256"], b["donor_sha256"]),
            "room_tone": (
                {k: v["sha256"] for k, v in a["room_tone"].items()},
                {k: v["sha256"] for k, v in b["room_tone"].items()},
            ),
            "seeds": (a["seeds"], b["seeds"]),
            "sample_rate_hz": (a["sample_rate_hz"], b["sample_rate_hz"]),
            "edit_sha256": (a["edit_sha256"], b["edit_sha256"]),
            "facts": (first.select, other.select),
            "edits": (first.edits, other.edits),
        }
        for key in PAIRED_SETTINGS:
            same[f"settings_sha256.{key}"] = (
                a["settings_sha256"].get(key),
                b["settings_sha256"].get(key),
            )
        for field, (left, right) in same.items():
            if left != right:
                raise _not_paired(field)


def models_of(stores: Sequence[StoredRun]) -> list[Model]:
    return [Model(_role(s, name), name, s) for s in stores for name in s.run["models"]]


def pick(models: Sequence[Model], required: Sequence[Role]) -> tuple[dict[Role, Model], list[str]]:
    """The model of each required role; others are ignored and listed by role."""

    by_role: dict[Role, list[Model]] = {}
    for model in models:
        by_role.setdefault(model.role, []).append(model)
    if repeated := sorted(r.text() for r, ms in by_role.items() if len(ms) > 1):
        raise ProbeRefused("wrong_stage_models", repeated=repeated)
    if missing := [r.text() for r in required if r not in by_role]:
        raise ProbeRefused("wrong_stage_models", missing=missing)
    ignored = sorted(r.text() for r in by_role if r not in required)
    return {r: by_role[r][0] for r in required}, ignored


# ---------------------------------------------------------------------------
# Statistics of one model
# ---------------------------------------------------------------------------


class View:
    """One model's scores, its own 5% point and the clips the rules read."""

    def __init__(
        self,
        model: Model,
        settings: CompareSettings,
        boot: Any,
        target_fpr: float,
        readings: Any,
    ) -> None:
        from voice_detector import silence_stats as st

        stored = model.stored
        self.model, self.boot, self.settings = model, boot, settings
        self.readings = readings  # design 5.1's limits, from the probe settings
        self.clips = st.Clips(stored.ids, stored.groups, stored.speakers)
        self.scores = {c: stored.scores[c][model.name] for c in stored.scores}
        self.own = st.own_threshold(self.clips, self.scores["natural"], target_fpr)
        ids = tuple(stored.select)
        self.whole = st.Clips(
            ids,
            tuple(stored.select[c]["group"] for c in ids),
            tuple(stored.select[c]["speaker_id"] for c in ids),
        )
        self.whole_natural = stored.natural_select[model.name]

    def difference(self, group: str, a: str, b: str, metric: str = "eer") -> dict[str, Any]:
        from voice_detector import silence_stats as st

        return st.paired_difference(
            self.clips.group(group),
            self.scores[a],
            self.scores[b],
            self.boot,
            metric=metric,
            threshold=self.own,
        )

    def reliance(self) -> dict[str, Any]:
        from voice_detector import silence_stats as st

        return {
            g: self.difference(g, "shuffle-test", "shuffle-control")
            for g in st.groups_of(self.clips)
        }

    def reliance_reading(self, reliance: Mapping[str, Any] | None = None) -> str:
        """``reading()``'s large, small or inconclusive; ``not_readable`` if a value is missing.

        "Inconclusive" is a result; a reliance that could not be computed is not.
        """

        from voice_detector import silence_stats as st

        reliance = self.reliance() if reliance is None else reliance
        pooled = reliance[st.POOLED]
        needed = [_value(pooled, k) for k in ("difference", "ci_lower", "ci_upper")]
        attacks = [r for g, r in reliance.items() if g != st.POOLED]
        needed += [_value(r, k) for r in attacks for k in ("difference", "ci_lower")]
        if not attacks or any(v is None for v in needed):
            return NOT_READABLE
        return st.reading(reliance, self.readings)["reading"]

    def whole_eer(self) -> dict[str, Any]:
        """Natural EER on the whole select role, pooled and per attack, with intervals."""

        from voice_detector import silence_stats as st

        out = {}
        for group in st.groups_of(self.whole):
            clips = self.whole.group(group)
            values = st.scores_of(clips, self.whole_natural)
            point, draws = self.boot.metric(clips, values, "eer")
            out[group] = {
                "eer": st.finite(point),
                **self.boot.interval(draws),
                "n_clips": len(clips.ids),
                "n_speakers": len(set(clips.speakers)),
            }
        return out


def _value(entry: Mapping[str, Any] | None, key: str = "difference") -> float | None:
    if entry is None:
        return None
    value = entry.get(key)
    return value if value is not None and math.isfinite(value) else None


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


def primary(e1: View, e2: View, settings: CompareSettings) -> dict[str, Any]:
    """6.2 on the E0 subset, pooled: (a) natural EER plus reliance, (b) reliance, (c) ≤ 2 points."""

    from voice_detector import silence_stats as st

    def accuracy_without_cue(view: View, sign: float) -> list:
        s = view.scores
        return [
            (sign, s["natural"], "eer", 0.0),
            (sign, s["shuffle-test"], "eer", 0.0),
            (-sign, s["shuffle-control"], "eer", 0.0),
        ]

    def reliance_terms(view: View, sign: float) -> list:
        s = view.scores
        return [(sign, s["shuffle-test"], "eer", 0.0), (-sign, s["shuffle-control"], "eer", 0.0)]

    def parts(group: str) -> dict[str, Any]:
        clips = e2.clips.group(group)
        return {
            "natural_plus_reliance_e2_minus_e1": st.combined_difference(
                clips, accuracy_without_cue(e2, 1.0) + accuracy_without_cue(e1, -1.0), e2.boot
            ),
            "reliance_e2_minus_e1": st.combined_difference(
                clips, reliance_terms(e2, 1.0) + reliance_terms(e1, -1.0), e2.boot
            ),
        }

    pooled = parts(st.POOLED)
    reliance = e2.reliance()
    e2_reliance = reliance[st.POOLED]
    e2_reading = e2.reliance_reading(reliance)
    return {
        **primary_reading(
            pooled["natural_plus_reliance_e2_minus_e1"],
            pooled["reliance_e2_minus_e1"],
            e2_reliance,
            settings,
            e2_reading=e2_reading,
        ),
        "pooled": pooled,
        "e2_reliance": e2_reliance,
        "e2_reliance_reading": e2_reading,
        "per_attack_descriptive": {g: parts(g) for g in e2.clips.attacks()},
    }


def below_zero(entry: Mapping[str, Any]) -> bool | None:
    """A paired difference and its whole interval below 0; None if either is missing."""

    point, upper = _value(entry), _value(entry, "ci_upper")
    return None if point is None or upper is None else (point < 0 and upper < 0)


def primary_reading(
    natural_plus_reliance: Mapping[str, Any],
    reliance: Mapping[str, Any],
    e2_reliance: Mapping[str, Any],
    settings: CompareSettings,
    *,
    e2_reading: str,
) -> dict[str, Any]:
    """6.2's three parts from the pooled differences: (a) and (b) below 0, (c) ≤ 2 points.

    The word "small" keeps its stricter meaning (revision 2, section 5): ``reading()``'s
    small, so the pooled upper bound at most 2 points and every attack at most 3.
    """

    point = _value(e2_reliance)
    met = {
        "natural_plus_reliance_e2_minus_e1": below_zero(natural_plus_reliance),
        "reliance_e2_minus_e1": below_zero(reliance),
        "e2_reliance_at_most_max": None if point is None else point <= settings.e2_reliance_max,
    }
    if any(v is None for v in met.values()):
        state = NOT_READABLE
    else:
        state = PASS if all(met.values()) else FAIL
    wording = None
    if met["e2_reliance_at_most_max"]:
        upper = _value(e2_reliance, "ci_upper")
        small = (
            e2_reading == "small" and upper is not None and upper <= settings.small_reading_upper
        )
        wording = SHOWN_SMALL if small else NOT_SHOWN_SMALL
    return {"state": state, "parts_met": met, "e2_reliance_wording": wording}


def accuracy(e1: View, e2: View, settings: CompareSettings) -> dict[str, Any]:
    """6.3 on the whole select role: acceptable, costly or collapse, beside E2 − E1."""

    from voice_detector import silence_stats as st

    eers = e2.whole_eer()
    reading = accuracy_reading(
        eers[st.POOLED]["eer"], {g: v["eer"] for g, v in eers.items() if g != st.POOLED}, settings
    )
    versus = {
        g: st.paired_difference(e2.whole.group(g), e2.whole_natural, e1.whole_natural, e2.boot)
        for g in st.groups_of(e2.whole)
    }
    return {
        "state": NOT_READABLE if reading == NOT_READABLE else "read",
        "reading": reading,
        "e2": eers,
        "e1": e1.whole_eer(),
        "e2_minus_e1": versus,
    }


def accuracy_reading(
    pooled: float | None, attacks: Mapping[str, float | None], settings: CompareSettings
) -> str:
    """6.3: acceptable, costly or collapse; ``not_readable`` if a value is missing."""

    if pooled is None or not attacks or any(v is None for v in attacks.values()):
        return NOT_READABLE
    if pooled > settings.collapse["pooled"] or any(
        v > settings.collapse["attack"] for v in attacks.values()
    ):
        return "collapse"
    if pooled <= settings.acceptable["pooled"] and all(
        v <= settings.acceptable["attack"] for v in attacks.values()
    ):
        return "acceptable"
    return "costly"


def trim_false_alarms(
    rise: float | None, e1_rise: float | None, phase1: float | None, settings: CompareSettings
) -> dict[str, Any]:
    """6.4, false alarms: the free rise, or half of E1's, half of Phase 1's and the cap."""

    if rise is not None and rise <= settings.free_rise:
        return {"state": PASS, "passed_by": "free_rise"}
    if rise is None or e1_rise is None or phase1 is None:
        return {"state": NOT_READABLE, "passed_by": None}
    ok = (
        rise <= settings.share_of_e1 * e1_rise
        and rise <= settings.share_of_phase1 * phase1
        and rise <= settings.max_rise
    )
    return {"state": PASS if ok else FAIL, "passed_by": "shares_and_cap" if ok else None}


def trim_attack(rise: float | None, e1_rise: float | None, settings: CompareSettings) -> str:
    """6.4, A04 and A05 EER: the free rise, or at most half of E1's."""

    if rise is not None and rise <= settings.free_rise:
        return PASS
    if rise is None or e1_rise is None:
        return NOT_READABLE
    return PASS if rise <= settings.share_of_e1 * e1_rise else FAIL


def trim_guard(e1: View, e2: View, settings: CompareSettings) -> dict[str, Any]:
    """6.4 at each model's own 5% point, under every trim."""

    from voice_detector import silence_stats as st

    phase1 = None if settings.phase1_rise is None else settings.phase1_rise[e2.model.role.family]
    out: dict[str, Any] = {}
    states = []
    for trim in settings.trims:
        r2 = e2.difference(st.POOLED, trim, "natural", "false_alarm_rate")
        r1 = e1.difference(st.POOLED, trim, "natural", "false_alarm_rate")
        p1 = None if phase1 is None else phase1[trim]
        fa = trim_false_alarms(_value(r2), _value(r1), p1, settings)
        fa |= {"e2_rise": r2, "e1_rise": r1, "phase1_family_mean_rise": p1}
        per_attack = {}
        for attack in settings.trim_attacks:
            if attack not in e2.clips.attacks():
                per_attack[attack] = {"state": NOT_READABLE, "detail": "no clip of this attack"}
                continue
            a2 = e2.difference(attack, trim, "natural")
            a1 = e1.difference(attack, trim, "natural")
            state = trim_attack(_value(a2), _value(a1), settings)
            per_attack[attack] = {"state": state, "e2_eer_rise": a2, "e1_eer_rise": a1}
        states += [fa["state"], *(v["state"] for v in per_attack.values())]
        out[trim] = {"false_alarms": fa, "attack_eer": per_attack}
    return {"state": _combine(states), "trims": out}


def seam_guard(view: View, settings: CompareSettings) -> dict[str, Any]:
    """6.5 treated minus natural at the own point. "Not testable" never blocks."""

    from voice_detector import silence_stats as st

    fa = view.difference(st.POOLED, "treated", "natural", "false_alarm_rate")
    rise = _value(fa)
    states = [seam_part(None, rise, settings)]
    per_attack = {}
    for attack in view.clips.attacks():
        clips = view.clips.group(attack)
        natural = st.rates(st.scores_of(clips, view.scores["natural"]), clips.is_spoof, view.own)[
            "detection_rate"
        ]
        diff = view.difference(attack, "treated", "natural", "detection_rate")
        state = seam_part(natural, _value(diff), settings, detection=True)
        per_attack[attack] = {"state": state, "natural_detection": natural, "rise": diff}
        if state != NOT_TESTABLE:
            states.append(state)
    untestable = sorted(a for a, v in per_attack.items() if v["state"] == NOT_TESTABLE)
    return {
        "state": _combine(states),
        "false_alarm_rise": fa,
        "detection_rise": per_attack,
        "not_testable": untestable,
        "note": SEAM_NOTE if untestable else None,
    }


def seam_part(
    natural_detection: float | None,
    rise: float | None,
    settings: CompareSettings,
    *,
    detection: bool = False,
) -> str:
    """6.5: a rise of at most 3 points. An attack detected above 97% is "not testable"."""

    if detection:
        if natural_detection is None:
            return NOT_READABLE
        if natural_detection > settings.not_testable_above_detection:
            return NOT_TESTABLE
    if rise is None:
        return NOT_READABLE
    return PASS if rise <= settings.seam_max_rise else FAIL


def _combine(states: Sequence[str]) -> str:
    if NOT_READABLE in states:
        return NOT_READABLE
    return FAIL if FAIL in states else PASS


def median_shift_over_gap(view: View) -> dict[str, Any]:
    """(median treated − natural shift of a class) / (median natural spoof − median bona fide)."""

    import numpy as np

    from voice_detector import silence_stats as st

    natural = st.scores_of(view.clips, view.scores["natural"])
    shift = st.scores_of(view.clips, view.scores["treated"]) - natural
    spoof = view.clips.is_spoof
    if not spoof.any() or spoof.all():
        return {"bonafide": None, "spoof": None, "class_gap": None}
    gap = float(np.median(natural[spoof]) - np.median(natural[~spoof]))
    if not gap > 0:
        return {"bonafide": None, "spoof": None, "class_gap": gap, "state": NOT_READABLE}
    return {
        "bonafide": float(np.median(shift[~spoof])) / gap,
        "spoof": float(np.median(shift[spoof])) / gap,
        "class_gap": gap,
    }


def by_donor_class(view: View) -> dict[str, Any]:
    """Shuffle-test false alarms and detection split by the donor's class (revision 2, 5)."""

    from voice_detector import silence_stats as st
    from voice_detector.silence_probes import draw_donor_ids

    stored = view.model.stored
    rows = [
        {
            "clip_id": c,
            "label": "bonafide" if g == st.BONAFIDE else "spoof",
            "attack_id": None if g == st.BONAFIDE else g,
            "official_split": "development",
            "development_role": "select",
        }
        for c, g in zip(stored.ids, stored.groups, strict=True)
    ]
    short_core = [c for c in stored.ids if stored.select[c]["short_core"] == "1"]
    donors = draw_donor_ids(rows, short_core, stored.run["seeds"]["probe"], "shuffle-test")
    group_of = dict(zip(stored.ids, stored.groups, strict=True))
    out = {}
    import numpy as np

    for donor_class in ("bonafide", "spoof"):
        keep = np.array(
            [
                (group_of[donors[c]] == st.BONAFIDE) == (donor_class == "bonafide")
                for c in stored.ids
            ]
        )
        clips = view.clips.where(keep)
        values = st.scores_of(clips, view.scores["shuffle-test"])
        entry: dict[str, Any] = {"n_clips": len(clips.ids)}
        for name in st.RATES:
            point, draws = view.boot.metric(clips, values, name, view.own)
            entry[name] = st.finite(point)
            entry[f"{name}_interval"] = view.boot.interval(draws)
        out[f"donor_{donor_class}"] = entry
    return out


def by_length(view: View, settings: CompareSettings) -> dict[str, Any]:
    """Natural and treated EER by clip length, in the declared bins (reported only)."""

    import numpy as np

    from voice_detector import silence_stats as st

    stored = view.model.stored
    rate = float(stored.run["sample_rate_hz"])
    seconds = np.array([int(stored.select[c]["n_samples"]) / rate for c in stored.ids])
    bins = settings.length_bins_seconds
    out = {}
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        keep = (seconds >= low) & (True if high is None else seconds < high)
        keep = np.asarray(keep, dtype=bool)
        clips = view.clips.where(keep)
        name = f"{low:g}-" + ("" if high is None else f"{high:g}") + "s"
        entry: dict[str, Any] = {"n_clips": len(clips.ids)}
        for condition in ("natural", "treated"):
            point, draws = view.boot.metric(
                clips, st.scores_of(clips, view.scores[condition]), "eer"
            )
            entry[condition] = {"eer": st.finite(point), **view.boot.interval(draws)}
        out[name] = entry
    return out


def reported(view: View, settings: CompareSettings) -> dict[str, Any]:
    """Values reported beside the rules and never gated."""

    from voice_detector import silence_stats as st

    groups = st.groups_of(view.clips)
    return {
        "treated_minus_natural_eer": {g: view.difference(g, "treated", "natural") for g in groups},
        "treated_minus_treated_no_fill": {
            g: {
                "eer": view.difference(g, "treated", "treated-no-fill"),
                "false_alarm_rate": view.difference(
                    g, "treated", "treated-no-fill", "false_alarm_rate"
                ),
            }
            for g in groups
        },
        "median_shift_over_class_gap": median_shift_over_gap(view),
        "tone_fake_minus_tone_real": st.tone_contrast(
            view.clips,
            view.scores["tone-fake"],
            view.scores["tone-real"],
            threshold=view.own,
            boot=view.boot,
        ),
        "shuffle_test_by_donor_class": by_donor_class(view),
        "eer_by_length_seconds": by_length(view, settings),
        # 6.5 "pauses inside speech" and 5.4's choice of E3: natural, by group.
        "column_split": st.column_means(
            view.clips, view.model.stored.column_means[view.model.name]
        ),
    }


def i8_trigger(primary_result: Mapping[str, Any], e2: View, settings: CompareSettings) -> dict:
    """Revision 2 section 4: E2 misses 6.2 (c) and fake tone raises false alarms by 3 points."""

    from voice_detector import silence_stats as st

    met = primary_result["parts_met"]["e2_reliance_at_most_max"]
    tone = e2.difference(st.POOLED, "tone-fake", "tone-real", "false_alarm_rate")
    state = i8_state(met, _value(tone), settings)
    return {
        "state": state,
        "reads": "6.2 (c): E2's reliance point estimate",
        "tone_false_alarm_rise": tone,
        "note": I8_NOTE if state == "triggered" else None,
    }


def i8_state(met: bool | None, tone_rise: float | None, settings: CompareSettings) -> str:
    """Triggered only when 6.2 (c) is missed and fake tone raises false alarms by 3 points."""

    if met is None:
        return NOT_READABLE
    if met:
        return "not_triggered"
    if tone_rise is None:
        return NOT_READABLE
    return "triggered" if tone_rise >= settings.tone_false_alarm_rise else "not_triggered"


def describe(view: View) -> dict[str, Any]:
    stored = view.model.stored
    entry = stored.run["bundles"][view.model.name]
    return {
        "model": view.model.name,
        "role": view.model.role.text(),
        "bundle_hash": entry["bundle_hash"],
        "own_5pct_point": view.own,
        "frozen_threshold": float(entry["frozen_threshold"]),
        "n_subset_clips": len(view.clips.ids),
        "n_select_clips": len(view.whole.ids),
    }


# ---------------------------------------------------------------------------
# Stages and their outcome rows
# ---------------------------------------------------------------------------


def stage1(views: Mapping[Role, View], settings: CompareSettings) -> dict[str, Any]:
    """E1's readings at both checkpoints, and its natural-best select EER, per seed.

    Q8: a broken control first, then "small" at natural-best in any seed, then
    "small" at shuffle-best only, in both seeds or in one. Every matching row is listed.
    """

    from voice_detector import silence_stats as st

    per_seed = {}
    for seed in settings.stage1_seeds:
        nb = views[Role("e1", "control", settings.stage1_family, seed, NATURAL_BEST)]
        sb = views[Role("e1", "control", settings.stage1_family, seed, SHUFFLE_BEST)]
        whole = nb.whole_eer()
        per_seed[str(seed)] = {
            "natural_best": {
                **describe(nb),
                "reliance": (rel_nb := nb.reliance()),
                "reading": nb.reliance_reading(rel_nb),
                "select_eer": whole,
            },
            "shuffle_best": {
                **describe(sb),
                "reliance": (rel_sb := sb.reliance()),
                "reading": sb.reliance_reading(rel_sb),
            },
        }
    seeds = [
        (
            s["natural_best"]["select_eer"][st.POOLED]["eer"],
            s["natural_best"]["reading"],
            s["shuffle_best"]["reading"],
        )
        for s in per_seed.values()
    ]
    return {"per_seed": per_seed, "rows": stage1_rows(seeds, settings)}


def stage1_rows(
    seeds: Sequence[tuple[float | None, str, str]], settings: CompareSettings
) -> list[str]:
    """Q8, from ``(natural-best select EER, natural-best reading, shuffle-best reading)``."""

    if any(eer is None or NOT_READABLE in (nb, sb) for eer, nb, sb in seeds):
        return ["no_reading"]
    rows = []
    if any(eer > settings.control_broken_select_eer for eer, _, _ in seeds):
        rows.append("stop_control_broken")
    if any(nb == "small" for _, nb, _ in seeds):
        rows.append("stop_crop_fix_enough")
    shuffle_only = [sb == "small" and nb != "small" for _, nb, sb in seeds]
    if all(shuffle_only):
        rows.append("stop_epoch_rule_enough")
    elif any(shuffle_only):
        rows.append("tell_owner_one_seed")
    return rows or ["continue_to_e2"]


def compare_pair(e1: View, e2: View, settings: CompareSettings) -> dict[str, Any]:
    first = primary(e1, e2, settings)
    return {
        "e1": describe(e1),
        "e2": describe(e2),
        "primary": first,
        "accuracy": accuracy(e1, e2, settings),
        "trim": trim_guard(e1, e2, settings),
        "seam": seam_guard(e2, settings),
        "seam_e1_reported": seam_guard(e1, settings),
        "reported": {"e2": reported(e2, settings), "e1": reported(e1, settings)},
        "i8_trigger": i8_trigger(first, e2, settings),
    }


def stage2_rows(pairs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Q9: no reading, then collapse, then a failure, then costly, then stage 3.

    Every matching row is listed, so a costly result that also fails shows both.
    """

    gated = [p[k]["state"] for p in pairs.values() for k in ("primary", "accuracy", "trim", "seam")]
    if NOT_READABLE in gated:
        return ["no_reading"]
    readings = [p["accuracy"]["reading"] for p in pairs.values()]
    rows = []
    if "collapse" in readings:
        rows.append("stop_collapse")
    if FAIL in gated:
        rows.append("no_retry_at_most_one_e3")
    if "costly" in readings:
        rows.append("owner_decides_costly")
    return rows or ["stage3"]


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompareInputs:
    settings_path: Path
    stage: int
    store_dirs: tuple[Path, ...]
    report_path: Path


def check_report_target(report_path: Path) -> str | None:
    """The report goes to an ignored path; an earlier compare report may be replaced.

    Returns the hash of the report it replaces, if any.
    """

    from voice_detector.silence_probes import writes_into_repository

    report_path = Path(report_path).resolve()
    if report_path.is_dir() or writes_into_repository(report_path, directory=False):
        raise ProbeRefused(
            "report_target_invalid",
            hint="the report is generated output: write it to an ignored path such as artifacts/",
        )
    if not report_path.exists():
        return None
    data = report_path.read_bytes()
    try:
        earlier = json.loads(data)
    except ValueError:
        earlier = None
    if not isinstance(earlier, Mapping) or earlier.get("schema_version") != REPORT_VERSION:
        raise ProbeRefused("report_exists", hint="the file there is not a compare-silence report")
    return hashlib.sha256(data).hexdigest()


def _scan(text: str, hostnames: Sequence[str]) -> None:
    from voice_detector.silence_probes import _private

    found = sorted({k for host in (None, *hostnames) for k in _private(text, host)})
    if found:
        raise ProbeRefused("private_content_in_report", kinds=found)


def run_compare(
    inputs: CompareInputs,
    *,
    code_state: Callable[[], Any] | None = None,
    is_tracked: Callable[[Path, Path | None], bool] | None = None,
) -> dict[str, Any]:
    """Load, check and pair the stores, apply the stage's rules, write one report."""

    from voice_detector import silence_stats as st
    from voice_detector.silence_probes import _is_tracked, require_clean_tree

    if inputs.stage not in (1, 2, 3):
        raise ProbeRefused("invalid_stage", stage=inputs.stage)
    if not inputs.store_dirs:
        raise ProbeRefused("missing_arguments", missing=["--store"])
    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    require_clean_tree(state)
    root = None if state.root is None else Path(state.root)
    settings = load_compare_settings(inputs.settings_path)
    tracked = is_tracked or _is_tracked
    for path in (settings.path, settings.probes_path):
        if not tracked(path, root):
            raise ProbeRefused(
                "settings_not_tracked",
                file=path.name,
                hint="pass the committed files under configs/silence/",
            )
    if inputs.stage in (2, 3) and not settings.complete:
        raise ProbeRefused(
            "compare_settings_incomplete", hint="the Phase 1 trim rises are not declared"
        )
    replaced = check_report_target(inputs.report_path)

    stores = [load_store(Path(d)) for d in inputs.store_dirs]
    if len({s.sha256 for s in stores}) != len(stores):
        raise ProbeRefused("stores_not_paired", field="store", detail="a store is given twice")
    for stored in stores:
        check_store(stored, settings)
    pair_stores(stores)
    hostnames = sorted({str(s.run["hostname"]) for s in stores})
    fixed = {"words": REPORT_WORDS.split(), "notes": NOTES, "outcomes": OUTCOMES}
    _scan(canonical_json({**fixed, "not_available": NOT_AVAILABLE}), hostnames)

    from voice_detector.silence_probes import load_probe_settings

    probe = load_probe_settings(
        settings.probes_path, sample_rate_hz=int(stores[0].run["sample_rate_hz"])
    )
    if probe.sha256 != settings.probes_sha256:
        raise _not_paired("probes_sha256", hint="the probe settings changed while reading")
    boot = st.Resampler(
        st.Bootstrap(settings.n_resamples, settings.bootstrap_seed, settings.confidence_level)
    )
    models = models_of(stores)
    if inputs.stage == 1:
        required = [
            Role("e1", "control", settings.stage1_family, seed, cp)
            for seed in settings.stage1_seeds
            for cp in (NATURAL_BEST, SHUFFLE_BEST)
        ]
    else:
        pairs = (
            [(settings.stage2_family, seed) for seed in settings.stage2_seeds]
            if inputs.stage == 2
            else list(settings.stage3_pairs)
        )
        required = [
            Role(stage, ARM_OF_STAGE[stage], family, seed, settings.checkpoint_compared)
            for family, seed in pairs
            for stage in ("e1", "e2")
        ]
    chosen, ignored = pick(models, required)
    views = {
        role: View(model, settings, boot, probe.target_fpr, probe.readings)
        for role, model in chosen.items()
    }

    if inputs.stage == 1:
        body = stage1(views, settings)
        rows = body["rows"]
    else:
        compared = {}
        for family, seed in pairs:
            e1 = views[Role("e1", "control", family, seed, settings.checkpoint_compared)]
            e2 = views[Role("e2", "treated", family, seed, settings.checkpoint_compared)]
            compared[f"{family}/{seed}"] = compare_pair(e1, e2, settings)
        body = {"pairs": compared}
        rows = stage2_rows(compared) if inputs.stage == 2 else ["described_only"]

    report = {
        "schema_version": REPORT_VERSION,
        "issue": 84,
        "stage": inputs.stage,
        "outcome": {"rows": rows, "next": OUTCOMES[rows[0]], "all": [OUTCOMES[r] for r in rows]},
        **body,
        "ignored_models": ignored,
        "not_available": NOT_AVAILABLE,
        "notes": list(NOTES),
        "provenance": {
            "compare_settings_sha256": settings.sha256,
            "probe_settings_sha256": settings.probes_sha256,
            "phase1_source_report_sha256": settings.phase1_source_sha256,
            "bootstrap": {
                "unit": "speaker",
                "n_resamples": settings.n_resamples,
                "confidence_level": settings.confidence_level,
                "seed": settings.bootstrap_seed,
            },
            "stores": [
                {
                    "store_sha256": s.sha256,
                    "run_id": s.run["run_id"],
                    "git_commit": s.run["git_commit"],
                    "bundle_pins_sha256": s.run["settings_sha256"].get("bundle_pins"),
                    "catalog_sha256": s.run["settings_sha256"].get("catalog"),
                    "models": sorted(f"{m.role.text()}:{m.name}" for m in models if m.stored is s),
                }
                for s in stores
            ],
            "report_git_commit": str(state.commit),
            "replaced_report_sha256": replaced,
            "report_library_versions": _library_versions(),
        },
    }
    text = canonical_json(report)
    _scan(text, hostnames)
    atomic_write(Path(inputs.report_path).resolve(), text)
    return {
        "status": "compared",
        "stage": inputs.stage,
        "outcome": rows,
        "report_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "replaced_report_sha256": replaced,
    }


def _library_versions() -> dict[str, Any]:
    from voice_detector.runtime import scoring_library_versions

    return scoring_library_versions()
