"""Tests for the freeze record lifecycle (issue #35)."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import pytest
from conftest import manifest_row

from voice_detector.eval_report import _add_bonafide_pool, _filter_by_slice
from voice_detector.evaluation import (
    EVALUATION_SCHEMA_VERSION,
    TAG_SLICE_SCHEMA_VERSION,
    BootstrapSpec,
    CandidateDeclaration,
    FreezeRecord,
    FreezeState,
    SliceDefinition,
    create_draft,
    freeze_identity_hash,
    freeze_record,
    load_evaluation_spec,
    load_freeze_record,
    mark_reported,
    mark_scored,
    save_freeze_record,
    validate_freeze_record,
    verify_freeze_against_artifacts,
)
from voice_detector.metrics import METRICS_VERSION
from voice_detector.prediction_store import PredictionRow
from voice_detector.scoring import DECISION_RULE, SCORE_DIRECTION


def _candidate(candidate_id: str = "lr_C1.0", bundle_hash: str = "abc123") -> CandidateDeclaration:
    return CandidateDeclaration(
        candidate_id=candidate_id,
        model_family="logistic_regression",
        bundle_hash=bundle_hash,
        threshold=0.5,
        seed=20261004,
        run_label="C1.0",
        aggregation_rule="mean_window_decision_function",
    )


def _bootstrap() -> BootstrapSpec:
    return BootstrapSpec(
        confidence_level=0.95,
        n_resamples=100,
        seed=20261015,
        resampling_unit="speaker_id",
        method="percentile",
    )


def _draft_record(candidates: list[CandidateDeclaration] | None = None) -> FreezeRecord:
    return FreezeRecord(
        schema_version=EVALUATION_SCHEMA_VERSION,
        state=FreezeState.DRAFT.value,
        created_utc="2026-10-15T00:00:00+00:00",
        frozen_utc=None,
        scored_utc=None,
        reported_utc=None,
        candidates=candidates if candidates is not None else [_candidate()],
        slices=[SliceDefinition(
            slice_id="test_slice",
            description="test",
            clip_filter={"attack_id": "A07"},
            bonafide_pool="evaluation_all",
            partition="evaluation",
        )],
        conditions=["clean"],
        manifest_hash="deadbeef",
        config_hashes={"robustness_spec.yaml": "cafecafe"},
        bootstrap=_bootstrap(),
        metrics_version=METRICS_VERSION,
        score_direction=SCORE_DIRECTION,
        decision_rule=DECISION_RULE,
        git_commit="abc123",
        package_version="0.1.0",
    )


class TestStateTransitions:
    def test_draft_to_frozen_succeeds(self):
        draft = _draft_record()
        frozen = freeze_record(draft)
        assert frozen.state == FreezeState.FROZEN.value
        assert frozen.frozen_utc is not None

    def test_freeze_rejects_non_draft(self):
        draft = _draft_record()
        frozen = freeze_record(draft)
        with pytest.raises(ValueError, match="DRAFT"):
            freeze_record(frozen)

    def test_freeze_rejects_empty_candidates(self):
        draft = _draft_record(candidates=[])
        with pytest.raises(ValueError, match="no candidates"):
            freeze_record(draft)

    def test_scored_rejects_non_frozen(self):
        draft = _draft_record()
        with pytest.raises(ValueError, match="FROZEN"):
            mark_scored(draft, "hash123")

    def test_reported_rejects_non_scored(self):
        draft = _draft_record()
        frozen = freeze_record(draft)
        with pytest.raises(ValueError, match="SCORED"):
            mark_reported(frozen, "hash456")

    def test_full_lifecycle(self):
        draft = _draft_record()
        frozen = freeze_record(draft)
        scored = mark_scored(frozen, "pred_hash")
        reported = mark_reported(scored, "report_hash")

        assert reported.state == FreezeState.REPORTED.value
        assert reported.predictions_hash == "pred_hash"
        assert reported.report_hash == "report_hash"
        assert reported.scored_utc is not None
        assert reported.reported_utc is not None


class TestConventionValidation:
    def test_freeze_rejects_wrong_metrics_version(self):
        draft = FreezeRecord(
            **{**_draft_record().as_dict(),
               "metrics_version": "metrics-v99",
               "candidates": _draft_record().candidates,
               "slices": _draft_record().slices,
               "bootstrap": _draft_record().bootstrap}
        )
        with pytest.raises(ValueError, match="metrics_version mismatch"):
            freeze_record(draft)

    def test_freeze_rejects_wrong_score_direction(self):
        draft = FreezeRecord(
            **{**_draft_record().as_dict(),
               "score_direction": "lower_more_spoof",
               "candidates": _draft_record().candidates,
               "slices": _draft_record().slices,
               "bootstrap": _draft_record().bootstrap}
        )
        with pytest.raises(ValueError, match="score_direction mismatch"):
            freeze_record(draft)


class TestPersistence:
    def test_record_round_trip(self, tmp_path: Path):
        draft = _draft_record()
        frozen = freeze_record(draft)
        path = tmp_path / "freeze.json"
        save_freeze_record(frozen, path)
        loaded = load_freeze_record(path)

        assert loaded.state == frozen.state
        assert loaded.manifest_hash == frozen.manifest_hash
        assert loaded.candidates[0].candidate_id == frozen.candidates[0].candidate_id
        assert loaded.bootstrap.n_resamples == frozen.bootstrap.n_resamples

    def test_save_allows_forward_transition(self, tmp_path: Path):
        draft = _draft_record()
        frozen = freeze_record(draft)
        path = tmp_path / "freeze.json"
        save_freeze_record(frozen, path)

        scored = mark_scored(frozen, "hash")
        save_freeze_record(scored, path)

        loaded = load_freeze_record(path)
        assert loaded.state == FreezeState.SCORED.value

    def test_save_refuses_backward_transition(self, tmp_path: Path):
        draft = _draft_record()
        frozen = freeze_record(draft)
        scored = mark_scored(frozen, "hash")
        path = tmp_path / "freeze.json"
        save_freeze_record(scored, path)

        with pytest.raises(ValueError, match="refusing to overwrite"):
            save_freeze_record(frozen, path)

    def test_save_allows_idempotent_rewrite(self, tmp_path: Path):
        draft = _draft_record()
        frozen = freeze_record(draft)
        path = tmp_path / "freeze.json"
        save_freeze_record(frozen, path)
        save_freeze_record(frozen, path)

    def test_load_rejects_corrupt_record(self, tmp_path: Path):
        path = tmp_path / "bad.json"
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            load_freeze_record(path)


class TestValidateRecord:
    def test_rejects_wrong_schema(self):
        raw = _draft_record().as_dict()
        raw["schema_version"] = "wrong-v1"
        with pytest.raises(ValueError, match="schema_version"):
            validate_freeze_record(raw)

    def test_rejects_invalid_state(self):
        raw = _draft_record().as_dict()
        raw["state"] = "INVALID"
        with pytest.raises(ValueError, match="state"):
            validate_freeze_record(raw)


class TestVerifyAgainstArtifacts:
    def test_detects_manifest_change(self, tmp_path: Path):
        draft = _draft_record()
        frozen = freeze_record(draft)
        rows = [manifest_row("clip1", speaker_id="SPK1", official_split="evaluation")]
        with pytest.raises(ValueError, match="manifest hash mismatch"):
            verify_freeze_against_artifacts(frozen, rows, tmp_path, tmp_path)

    def test_detects_config_change(self, tmp_path: Path):
        from voice_detector.manifest import compute_manifest_hash

        rows = [manifest_row("clip1", speaker_id="SPK1", official_split="evaluation")]
        real_hash = compute_manifest_hash(rows)

        config_dir = tmp_path / "configs"
        config_dir.mkdir()
        (config_dir / "robustness_spec.yaml").write_text("v1", encoding="utf-8")
        (config_dir / "evaluation_protocol.yaml").write_text("v1", encoding="utf-8")

        draft = FreezeRecord(
            **{**_draft_record().as_dict(),
               "manifest_hash": real_hash,
               "config_hashes": {
                   "evaluation_protocol.yaml": "wronghash",
                   "robustness_spec.yaml": "wronghash",
               },
               "candidates": [],
               "slices": _draft_record().slices,
               "bootstrap": _draft_record().bootstrap}
        )

        with pytest.raises(ValueError, match="hash mismatch"):
            verify_freeze_against_artifacts(draft, rows, config_dir, tmp_path)


class TestSliceDefinitions:
    def test_attack_groups_are_disjoint(self):
        import yaml

        spec_path = Path("configs/evaluation_protocol.yaml")
        if not spec_path.exists():
            pytest.skip("evaluation_protocol.yaml not found")
        with open(spec_path) as fh:
            spec = yaml.safe_load(fh)

        all_attacks: list[str] = []
        for group in spec["attack_groups"].values():
            all_attacks.extend(group["attacks"])

        assert len(all_attacks) == len(set(all_attacks)), "attack groups overlap"
        assert "A16" not in spec["attack_groups"]["evaluation_unseen"]["attacks"]
        assert "A19" not in spec["attack_groups"]["evaluation_unseen"]["attacks"]

    def test_duration_bins_cover_all_durations(self):
        import yaml

        spec_path = Path("configs/evaluation_protocol.yaml")
        if not spec_path.exists():
            pytest.skip("evaluation_protocol.yaml not found")
        with open(spec_path) as fh:
            spec = yaml.safe_load(fh)

        bins = spec["duration_bins"]
        assert bins[0]["lower"] == 0
        assert bins[-1]["upper"] is None

        for i in range(len(bins) - 1):
            assert bins[i]["upper"] == bins[i + 1]["lower"], (
                f"gap between bin {bins[i]['bin_id']} and {bins[i + 1]['bin_id']}"
            )


def _tag_spec() -> dict:
    return {
        "version": "evaluation-v2",
        "bootstrap": _bootstrap().as_dict(),
        "conditions": ["clean"],
        "primary_slice": "vcc",
        "clip_tags": {
            "sha256": "a" * 64,
            "values": {
                "source": ["asvspoof", "vcc2018"],
                "codec": ["nocodec", "mp3_low"],
                "vocoder": ["neural"],
                "attack_id": ["A07", "A16"],
            },
        },
        "tag_slices": [
            {"slice_id": "vcc", "where": {"source": ["vcc2018"]}},
            {"slice_id": "pooled", "description": "Everything"},
            {
                "slice_id": "unseen_neural",
                "where": {"source": ["asvspoof"]},
                "spoof_where": {"vocoder": ["neural"]},
                "attack_ids": ["A07"],
            },
        ],
    }


def _draft_from(spec: dict, tmp_path: Path) -> FreezeRecord:
    rows = [manifest_row("clip1", speaker_id="SPK1", official_split="evaluation")]
    return create_draft(
        [_candidate()], rows, tmp_path, evaluation_spec=spec,
        preprocessing_fingerprint="mfcc-test", reservation_record_sha256="b" * 64,
    )


class TestTagSliceRecord:
    def test_tag_slices_make_a_v2_record_that_round_trips(self, tmp_path: Path):
        frozen = freeze_record(_draft_from(_tag_spec(), tmp_path))

        assert frozen.schema_version == TAG_SLICE_SCHEMA_VERSION == "evaluation-v2"
        assert [s.slice_id for s in frozen.slices] == ["vcc", "pooled", "unseen_neural"]
        assert {(s.partition, s.bonafide_pool) for s in frozen.slices} == {
            ("evaluation", "same_partition")
        }
        assert frozen.slices[1].clip_filter == {}
        assert frozen.slices[2].clip_filter == {
            "where": {"source": ["asvspoof"]},
            "spoof_where": {"vocoder": ["neural"]},
            "attack_ids": ["A07"],
        }

        assert (frozen.clip_tags_sha256, frozen.primary_slice) == ("a" * 64, "vcc")

        path = save_freeze_record(frozen, tmp_path / "freeze.json")
        assert load_freeze_record(path, allow_tag_slices=True) == frozen

    def test_a_caller_that_cannot_read_tags_does_not_load_the_record(self, tmp_path: Path):
        """The commands must fail before they can change the record's state."""

        frozen = freeze_record(_draft_from(_tag_spec(), tmp_path))
        path = save_freeze_record(frozen, tmp_path / "freeze.json")
        with pytest.raises(ValueError, match="cannot handle evaluation-v2"):
            load_freeze_record(path)

    def test_a_spec_without_tag_slices_stays_v1(self, tmp_path: Path):
        spec = {
            "bootstrap": _bootstrap().as_dict(),
            "duration_bins": [{"bin_id": "all", "lower": 0, "upper": None,
                               "upper_inclusive": False}],
        }
        draft = _draft_from(spec, tmp_path)
        assert draft.schema_version == "evaluation-v1"
        assert "clip_tags_sha256" not in draft.as_dict()

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({}, "no slices"),
            ({"primary_slice": "vcc"}, "no tag_slices"),
            ({"clip_tags": {}}, "no tag_slices"),
            ({"version": "evaluation-v2"}, "no tag_slices"),
        ],
    )
    def test_a_spec_that_would_freeze_no_slices_is_refused(
        self, tmp_path: Path, extra: dict, message: str
    ):
        spec = {"bootstrap": _bootstrap().as_dict(), **extra}
        with pytest.raises(ValueError, match=message):
            _draft_from(spec, tmp_path)

    def test_a_repeated_setting_is_refused(self, tmp_path: Path):
        path = tmp_path / "spec.yaml"
        path.write_text(
            "tag_slices:\n- slice_id: a\n  where: {source: [x]}\n  where: {codec: [y]}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="duplicate key 'where' at line 4"):
            load_evaluation_spec(path)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda s: s.update(duration_bins=[{"bin_id": "x"}]), "tag_slices only"),
            (lambda s: s.update(attack_groups={"g": {}}), "tag_slices only"),
            (lambda s: s["clip_tags"].update(sha256="A" * 64), "sha256"),
            (lambda s: s.pop("clip_tags"), "sha256"),
            (lambda s: s["clip_tags"]["values"].update(speaker=["x"]), "clip_tags.values"),
            (lambda s: s.update(primary_slice="nope"), "primary_slice"),
            (lambda s: s["tag_slices"].append({"slice_id": "vcc"}), "duplicate"),
            (lambda s: s["tag_slices"][0].update(spoof_were={}), "unknown key"),
            (lambda s: s["tag_slices"][0].update(where={"speaker": ["x"]}), "where takes only"),
            (lambda s: s["tag_slices"][0].update(where={"vocoder": ["neural"]}), "takes only"),
            (
                lambda s: s["tag_slices"][0].update(spoof_where={"source": ["vcc2018"]}),
                "spoof_where takes only",
            ),
            (lambda s: s["tag_slices"][2].pop("where"), "attack_ids needs a where"),
            (
                lambda s: s["tag_slices"][2].update(where={"codec": ["nocodec"]}),
                "attack_ids needs a where that names the dataset",
            ),
            (
                lambda s: s.update(tag_slices=[{"slice_id": "vcc"}]),
                "primary_slice 'vcc' needs a where",
            ),
            (
                lambda s: s["tag_slices"][0].update(where={"codec": ["nocodec"]}),
                "primary_slice 'vcc' needs a where",
            ),
            (lambda s: s.update(conditions="clean"), "conditions"),
            (lambda s: s["tag_slices"][0].update(where={"source": ["vcc2019"]}), "vcc2019"),
            (lambda s: s["tag_slices"][0].update(where={"source": "vcc2018"}), "non-empty list"),
            (lambda s: s["tag_slices"][0].update(spoof_where={}), "mapping"),
            (lambda s: s["tag_slices"][2].update(attack_ids=["A99"]), "A99"),
            (lambda s: s["tag_slices"][2].update(spoof_where={"vocoder": ["x"]}), "clip_tags"),
            (lambda s: s.update(tag_slice=s.pop("tag_slices")), "no tag_slices"),
            (lambda s: s.update(condtions=s.pop("conditions")), "unknown setting"),
            (lambda s: s.pop("conditions"), "conditions"),
            (lambda s: s.update(version="evaluation-v1"), "version"),
            (lambda s: s.update(tag_slices=[]), "non-empty list"),
            (lambda s: s["tag_slices"][1].update(slice_id=None), "slice_id"),
            (lambda s: s["clip_tags"]["values"].update(codec="nocodec mp3_low"), "codec must"),
            (lambda s: s["clip_tags"]["values"].update(vocoder=[False]), "vocoder must"),
            (lambda s: s["clip_tags"]["values"].update(attack_id=[None]), "attack_id must"),
            (lambda s: s["tag_slices"].append({"slice_id": "forgot_where"}), "same filter"),
            (
                lambda s: s["tag_slices"].append(
                    {"slice_id": "copied", "where": {"source": ["vcc2018", "vcc2018"]}}
                ),
                "same filter",
            ),
        ],
    )
    def test_a_faulty_spec_is_refused(self, tmp_path: Path, change, message: str):
        spec = copy.deepcopy(_tag_spec())
        change(spec)
        with pytest.raises(ValueError, match=message):
            _draft_from(spec, tmp_path)

    def test_a_v1_record_may_not_select_on_tags(self, tmp_path: Path):
        raw = _draft_from(_tag_spec(), tmp_path).as_dict()
        raw["schema_version"] = "evaluation-v1"
        del raw["clip_tags_sha256"], raw["primary_slice"]
        with pytest.raises(ValueError, match="evaluation-v2"):
            validate_freeze_record(raw)

    @pytest.mark.parametrize("field", ["clip_tags_sha256", "primary_slice"])
    def test_a_v1_record_may_not_carry_tag_fields(self, field: str):
        raw = {**_draft_record().as_dict(), field: "a" * 64}
        with pytest.raises(ValueError, match="evaluation-v2"):
            validate_freeze_record(raw)

    def test_a_v1_record_with_an_unknown_filter_is_refused_on_load(self):
        raw = _draft_record().as_dict()
        raw["slices"][0]["clip_filter"] = {"codec": "mp3"}
        with pytest.raises(ValueError, match="unknown slice filter"):
            validate_freeze_record(raw)

    def test_the_planned_slices_build_and_reload(self, tmp_path: Path):
        """The 35 DF slices of the design, with the value names of the DF keys."""

        codecs = ["nocodec", "low_mp3", "high_mp3", "low_m4a", "high_m4a", "low_ogg",
                  "high_ogg", "mp3m4a", "oggm4a"]
        vocoders = ["neural_vocoder_autoregressive", "neural_vocoder_nonautoregressive",
                    "traditional_vocoder", "waveform_concatenation", "unknown"]
        attacks = [f"A{i:02d}" for i in range(7, 20)]
        vcc = {"source": ["vcc2018", "vcc2020"]}
        la = {"source": ["asvspoof"]}
        slices = [
            {"slice_id": "vcc", "where": vcc},
            {"slice_id": "vcc2018", "where": {"source": ["vcc2018"]}},
            {"slice_id": "vcc2020", "where": {"source": ["vcc2020"]}},
            {"slice_id": "la2019", "where": la},
            {"slice_id": "la2019_unseen", "where": la,
             "attack_ids": [a for a in attacks if a not in ("A16", "A19")]},
            {"slice_id": "la2019_known", "where": la, "attack_ids": ["A16", "A19"]},
            {"slice_id": "la2019_nocodec", "where": {**la, "codec": ["nocodec"]}},
            {"slice_id": "pooled"},
            *({"slice_id": f"codec_{c}", "where": {"codec": [c]}} for c in codecs),
            *({"slice_id": f"vcc_{c}", "where": {**vcc, "codec": [c]}} for c in codecs),
            *({"slice_id": v, "spoof_where": {"vocoder": [v]}} for v in vocoders),
            *(
                {"slice_id": f"vcc_{v}", "where": vcc, "spoof_where": {"vocoder": [v]}}
                for v in vocoders
                if v != "waveform_concatenation"
            ),
        ]
        spec = _tag_spec()
        spec["clip_tags"]["values"] = {
            "source": ["asvspoof", "vcc2018", "vcc2020"], "codec": codecs,
            "vocoder": ["bonafide", *vocoders], "attack_id": attacks,
        }
        spec["tag_slices"] = slices

        frozen = freeze_record(_draft_from(spec, tmp_path))

        assert len(frozen.slices) == 35
        path = save_freeze_record(frozen, tmp_path / "freeze.json")
        assert load_freeze_record(path, allow_tag_slices=True) == frozen

    def test_filters_that_differ_only_in_attacks_are_different_slices(self, tmp_path: Path):
        spec = _tag_spec()
        where = {"source": ["asvspoof"]}
        spec["tag_slices"] = [
            {"slice_id": "vcc", "where": where, "attack_ids": ["A07"]},
            {"slice_id": "other", "where": where, "attack_ids": ["A16"]},
        ]
        assert len(_draft_from(spec, tmp_path).slices) == 2

        spec["tag_slices"] = [
            {"slice_id": "vcc", "where": where, "attack_ids": ["A07", "A16"]},
            {"slice_id": "other", "where": where, "attack_ids": ["A16", "A07"]},
        ]
        with pytest.raises(ValueError, match="same filter"):
            _draft_from(spec, tmp_path)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda r: r.pop("clip_tags_sha256"), "clip_tags_sha256"),
            (lambda r: r.update(primary_slice="nope"), "primary_slice"),
            (lambda r: r.update(slices=[]), "at least one"),
            (lambda r: r["slices"][0].update(bonafide_pool="evaluation_all"), "no pool"),
            (lambda r: r["slices"][0].update(partition="all"), "no pool"),
            (lambda r: r["slices"][0]["clip_filter"].update(where={}), "empty or malformed"),
            (lambda r: r["slices"][0]["clip_filter"].update(codec="x"), "unknown filter key"),
            (lambda r: r["slices"][0]["clip_filter"].update(where={"speaker": ["x"]}),
             "empty or malformed"),
            (lambda r: r["slices"][0]["clip_filter"].update(where={"source": "vcc2018"}),
             "empty or malformed"),
            (lambda r: r["slices"][2]["clip_filter"].update(spoof_where={"source": ["x"]}),
             "empty or malformed"),
            (lambda r: r["slices"][2]["clip_filter"].update(attack_ids=[]),
             "empty or malformed"),
            (lambda r: r["slices"][2]["clip_filter"].pop("where"), "attack_ids needs a where"),
            (
                lambda r: r["slices"][2]["clip_filter"].update(where={"codec": ["nocodec"]}),
                "attack_ids needs a where",
            ),
            (lambda r: r.update(primary_slice="pooled"), "primary_slice 'pooled' needs a where"),
            (lambda r: r.update(conditions="clean"), "conditions"),
            (lambda r: r.pop("conditions"), "conditions"),
            (lambda r: r["slices"][1].update(clip_filter=r["slices"][0]["clip_filter"]),
             "same filter"),
        ],
    )
    def test_a_loaded_v2_record_is_checked_too(self, tmp_path: Path, change, message: str):
        raw = copy.deepcopy(_draft_from(_tag_spec(), tmp_path).as_dict())
        change(raw)
        with pytest.raises(ValueError, match=message):
            validate_freeze_record(raw, allow_tag_slices=True)


class TestPhase1RecordUnchanged:
    """The locked Phase 1 record must keep its identity and its slice membership."""

    def test_identity_and_the_clips_each_slice_selects(self):
        record = load_freeze_record(Path("reports/evaluation_freeze_g2.json"))
        assert record.schema_version == "evaluation-v1"
        assert freeze_identity_hash(record) == (
            "9f3ee9c2f1c185a5cbf2b62933ccacd57e48cb9c3b170e27ab476b6390ba5204"
        )

        attacks = [None] + [f"A{i:02d}" for i in range(1, 20)]
        rows = [
            PredictionRow(
                clip_id=f"c{i:04d}", candidate_id="m", condition="clean", clip_score=0.5,
                label="bonafide" if attack is None else "spoof", speaker_id="s",
                attack_id=attack, official_split=split, duration_seconds=duration,
                n_windows=1, threshold=0.5, decision=True,
            )
            for i, (split, attack, duration) in enumerate(itertools.product(
                ["development", "evaluation"], attacks, [0.5, 1.0, 2.0, 4.0, 10.0, 12.0]
            ))
        ]
        selected = {}
        for s in record.slices:
            got = _filter_by_slice(rows, s.clip_filter, s.partition)
            if s.bonafide_pool != "same_partition":
                got = _add_bonafide_pool(got, rows, s.bonafide_pool, s.partition)
            selected[s.slice_id] = sorted(p.clip_id for p in got)

        assert len(selected) == 27
        digest = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
        assert digest == (
            "a2118fec6f9930a5f47492f99424325e0c2ebed86ef95efce7c94f80437bc1ae"
        )


_PINS = {
    "analysis_fields_sha256": "c" * 64,
    "preprocessing_fingerprint": "mfcc-v2;sr=16000",
    "reservation_record_sha256": "d" * 64,
}


class TestRecordPins:
    def test_a_record_holds_all_three_or_none(self):
        raw = _draft_record().as_dict()
        assert not set(_PINS) & set(raw)
        assert validate_freeze_record({**raw, **_PINS}).analysis_fields_sha256 == "c" * 64
        for name in _PINS:
            partial = {**raw, **_PINS}
            del partial[name]
            with pytest.raises(ValueError, match="all of"):
                validate_freeze_record(partial)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("analysis_fields_sha256", "C" * 64),
            ("analysis_fields_sha256", "c" * 63),
            ("preprocessing_fingerprint", ""),
            ("reservation_record_sha256", 7),
        ],
    )
    def test_a_malformed_pin_is_refused(self, name: str, value: object):
        with pytest.raises(ValueError, match="all of"):
            validate_freeze_record({**_draft_record().as_dict(), **_PINS, name: value})

    def test_an_unknown_field_is_refused_rather_than_dropped(self):
        with pytest.raises(ValueError, match="unknown field"):
            validate_freeze_record({**_draft_record().as_dict(), "manifest_sha": "x"})

    def test_a_v2_record_needs_the_pins(self, tmp_path: Path):
        raw = _draft_from(_tag_spec(), tmp_path).as_dict()
        for name in _PINS:
            del raw[name]
        with pytest.raises(ValueError, match="needs"):
            validate_freeze_record(raw, allow_tag_slices=True)


class TestAnalysisFieldsHash:
    def test_formula_and_what_it_covers(self):
        from voice_detector.manifest import compute_analysis_fields_hash, compute_manifest_hash

        rows = [
            manifest_row("b", speaker_id="S2", official_split="evaluation"),
            manifest_row("a", speaker_id="S1", official_split="evaluation", attack_id="A07"),
        ]
        expected = compute_analysis_fields_hash(rows)
        assert expected == hashlib.sha256(
            b'["a","A07","S1",null,3.0]\n["b",null,"S2",null,3.0]\n'
        ).hexdigest()
        assert compute_analysis_fields_hash(list(reversed(rows))) == expected
        assert compute_analysis_fields_hash(
            [{**rows[0], "duration_seconds": 3}, rows[1]]
        ) == expected
        for field, value in (("attack_id", "A08"), ("speaker_id", "S9"),
                             ("source_id", "r1"), ("duration_seconds", 2.0)):
            changed = [{**rows[0], field: value}, rows[1]]
            assert compute_analysis_fields_hash(changed) != expected, field
            assert compute_manifest_hash(changed) == compute_manifest_hash(rows)
        moved = [{**rows[0], "local_path": "elsewhere.flac"}, rows[1]]
        assert compute_analysis_fields_hash(moved) == expected
