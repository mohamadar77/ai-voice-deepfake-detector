"""Tests for the ASVspoof 2021 DF manifest builder.

Everything is synthetic: metadata and file map rows made here, and tiny generated FLAC
files. The file map has the columns of the real one; the codec, vocoder and recording
names are examples, not the real release's.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from conftest import full_manifest_rows, manifest_row

from voice_detector import cli, reservation
from voice_detector import df_manifest as df
from voice_detector import manifest as mm
from voice_detector.cli import main
from voice_detector.eval_preflight import check_declared_values, check_slices, check_tags
from voice_detector.evaluation import BootstrapSpec, SliceDefinition, compute_config_hashes
from voice_detector.tags import clip_tags_sha256, read_clip_tags

LAYOUT = df.SourceMapLayout(
    n_fields=5, trial_field=0, recording_fields=(1, 4), header_rows=1, delimiter="\t"
)
MAP_HEADER = ["ASVspoof_ID", "VCTK_ID", "TTS_VC_target_speaker", "TTS_text", "VC_source_VCTK_ID"]
SPEAKERS = {
    "asvspoof": ("LA_0201", "LA_0202"),
    "vcc2018": ("V18_A", "V18_B"),
    "vcc2020": ("V20_A", "V20_B"),
}
EXPECTED = df.DfExpectations(
    metadata_rows=26,
    clips={(source, label): 4 for source in SPEAKERS for label in ("bonafide", "spoof")},
    clips_without_recording={("asvspoof", "spoof"): 4},
    speakers=6,
    vcc_speakers=4,
    vcc_spoof_speakers=4,
    vcc_recordings={"vcc2018": 2, "vcc2020": 2},
    la_no_codec_clips={"bonafide": 2, "spoof": 2},
    codecs=frozenset({"nocodec", "codec_a"}),
    vocoders=frozenset({"class_a", "class_b"}),
    bonafide_attack="-",
    bonafide_vocoder="bonafide",
    metadata_sha256=None,
    source_map_sha256=None,
)


def _map_text(rows: list[list[str]]) -> str:
    return "".join("\t".join(row) + "\n" for row in [MAP_HEADER, *rows])


def _metadata() -> tuple[list[list[str]], list[list[str]]]:
    """Rows of the trial metadata and of the file map.

    Every speaker has one real and one fake trial per codec. A converted voice comes
    from the other speaker's recording; the fakes of the 2019 part are text-to-speech and
    have no recording.
    """

    trials: list[list[str]] = []
    recordings: list[list[str]] = []
    for source, speakers in SPEAKERS.items():
        for speaker, other in (speakers, speakers[::-1]):
            for codec, suffix in (("nocodec", "_HUB"), ("codec_a", "_SPO")):
                for label in ("bonafide", "spoof"):
                    fake = label == "spoof"
                    clip_id = f"DF_E_{len(trials):03d}"
                    attack = ("A07" if source == "asvspoof" else f"{source}_T1") if fake else "-"
                    vocoder = "class_a" if source == "asvspoof" else "class_b"
                    trials.append([
                        speaker, clip_id, codec, source, attack, label, "notrim", "eval",
                        vocoder if fake else "bonafide", "-", "-", "-", "-",
                    ])
                    if source == "asvspoof":
                        suffix = ""
                    if not fake:
                        row = [clip_id, f"{speaker}/r1{suffix}", "-", "-", "-"]
                    elif source == "asvspoof":
                        row = [clip_id, "-", speaker, "A text to speak.", "-"]
                    else:
                        row = [clip_id, "-", speaker, "-", f"{other}/r1{suffix}"]
                    recordings.append(row)
    for subset, trim in (("progress", "notrim"), ("hidden", "trim")):
        trials.append([
            "V99", f"DF_{subset}", "other_codec", "other", "-", "bonafide", trim, subset,
            "-", "-", "-", "-", "-",
        ])
    return trials, recordings


def _write_flac(path: Path, *, rate: int = 16000, channels: int = 1, seed: int = 0) -> None:
    samples = np.random.default_rng(seed).normal(0, 0.1, (rate // 4, channels))
    sf.write(str(path), samples, rate, subtype="PCM_16", format="FLAC")


@pytest.fixture
def made(tmp_path: Path) -> SimpleNamespace:
    """A complete synthetic input, and ``build`` to run the builder on it."""

    trials, recordings = _metadata()
    audio = tmp_path / "audio"
    audio.mkdir()
    for seed, row in enumerate(trials):
        if row[7] == "eval":
            _write_flac(audio / f"{row[1]}.flac", seed=seed)
    _write_flac(audio / "DF_progress.flac")

    spec = reservation.load_reservation_spec(
        Path(__file__).parents[1] / "configs/dev_reservation.yaml"
    )
    second = manifest_row("LA_E_3", speaker_id="LA_0202", official_split="evaluation")
    plan = reservation.plan_reservation([*full_manifest_rows(), second], spec)
    la_rows = [{**row, "local_path": f"la/{row['clip_id']}.flac"} for row in plan.rows]
    la_catalog = mm.write_manifest_sqlite(
        la_rows,
        tmp_path / "la.sqlite",
        meta={"reservation_forced": "false", "dataset": "ASVspoof 2019 LA"},
    )
    out = tmp_path / "phase2" / "manifest"
    metadata_path, map_path = tmp_path / "trial_metadata.txt", tmp_path / "map.txt"

    def build(trials=trials, recordings=recordings, **changes):
        metadata_path.write_text("".join(" ".join(row) + "\n" for row in trials))
        map_path.write_text(_map_text(recordings))
        return df.build_df_manifest(**{
            "metadata_path": metadata_path,
            "source_maps": [(map_path, LAYOUT)],
            "audio_dirs": [audio],
            "la_catalog": la_catalog,
            "la_manifest_hash": mm.compute_manifest_hash(la_rows),
            "out_dir": out,
            "expected": EXPECTED,
            **changes,
        })

    return SimpleNamespace(
        build=build, trials=trials, recordings=recordings, audio=audio, out=out,
        la_rows=la_rows, la_catalog=la_catalog, plan=plan, tmp=tmp_path,
        metadata_path=metadata_path, map_path=map_path,
    )


def _refused(made, reason: str, **build) -> dict:
    """The build is refused with ``reason`` and leaves nothing behind."""

    with pytest.raises(df.DfManifestRefused) as caught:
        made.build(**build)
    assert caught.value.reason == reason, caught.value
    json.dumps(caught.value.details)  # the command prints them
    assert not made.out.exists()
    assert not made.out.parent.exists() or not list(made.out.parent.iterdir())
    return caught.value.details


def _with(rows: list[list[str]], index: int, field: int, value: str) -> list[list[str]]:
    changed = [list(row) for row in rows]
    changed[index][field] = value
    return changed


# --- a good build -----------------------------------------------------------


def test_the_manifest_holds_la_development_and_the_df_eval_trials(made):
    result = made.build()
    rows, meta = mm.read_manifest_sqlite(made.out / "manifest.sqlite")
    by_split = {split: [r for r in rows if r["official_split"] == split] for split in
                ("train", "development", "evaluation")}

    assert not by_split["train"]
    wanted = [r for r in made.la_rows if r["official_split"] == "development"]
    assert by_split["development"] == sorted(wanted, key=lambda r: r["clip_id"])
    evaluation = {r["clip_id"]: r for r in by_split["evaluation"]}
    assert set(evaluation) == {t[1] for t in made.trials if t[7] == "eval"}
    assert all(r["development_role"] is None for r in evaluation.values())

    fake = evaluation["DF_E_009"]  # V18_A's voice, converted from V18_B's recording
    assert (fake["speaker_id"], fake["label"], fake["attack_id"], fake["source_id"]) == (
        "V18_A", "spoof", "vcc2018_T1", "V18_B_r1",
    )
    path = made.audio / "DF_E_009.flac"
    assert fake["checksum_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (fake["duration_seconds"], fake["sample_rate_hz"], fake["channels"]) == (0.25, 16000, 1)
    assert fake["local_path"] == str(path.resolve())

    assert result["manifest_hash"] == meta["manifest_hash"] == mm.compute_manifest_hash(rows)
    assert result["total_clips"] == len(rows) == int(meta["total_clips"])
    assert meta["reservation_forced"] == "false"
    assert "2021 DF" in meta["dataset"]
    assert result["df_counts"]["rows_left_out"] == {"hidden/trim": 1, "progress/notrim": 1}
    summary = (made.out / "manifest_summary.json").read_text()
    assert summary == meta["summary_json"]
    assert json.loads(summary)["clip_tags_sha256"] == result["clip_tags_sha256"]
    assert str(made.tmp) not in (made.out / "manifest.csv").read_text()


def test_df_audio_paths_do_not_depend_on_the_la_root(made, monkeypatch):
    monkeypatch.setenv(mm.LA_ROOT_ENV_VAR, "/somewhere/LA")
    made.build()
    rows, _ = mm.read_manifest_sqlite(made.out / "manifest.sqlite")
    paths = {r["clip_id"]: mm.resolve_local_path(r["local_path"]) for r in rows}
    assert paths["DF_E_000"].is_file()
    assert paths["LA_0001_D_B0"] == Path("/somewhere/LA/la/LA_0001_D_B0.flac")


def test_the_tags_pass_the_checks_of_the_evaluation_commands(made):
    result = made.build()
    catalog = made.out / "manifest.sqlite"
    rows, _ = mm.read_manifest_sqlite(catalog)
    tags = read_clip_tags(catalog)

    check_tags(rows, tags, result["clip_tags_sha256"])
    check_declared_values(
        {"clip_tags": {"values": {
            "source": list(SPEAKERS),
            "codec": sorted(EXPECTED.codecs),
            "vocoder": sorted(EXPECTED.vocoders),
        }}},
        tags,
    )
    filters = {
        "vcc": {"where": {"source": ["vcc2018", "vcc2020"]}},
        "la_nocodec": {"where": {"source": ["asvspoof"], "codec": ["nocodec"]}},
        "class_b": {"spoof_where": {"vocoder": ["class_b"]}},
    }
    counts = check_slices(
        [SliceDefinition(name, "", f, "", "evaluation") for name, f in filters.items()],
        "vcc",
        BootstrapSpec(0.95, 50, 1, "speaker_id", "percentile"),
        rows,
        tags,
    )
    assert (counts["vcc"]["n_bonafide"], counts["vcc"]["n_spoof"]) == (8, 8)
    assert counts["vcc"]["n_source_recordings"] == 4
    assert counts["la_nocodec"]["n_clips_without_source_recording"] == 2
    assert counts["class_b"]["n_spoof"] == 8


def test_a_missing_value_is_null_in_the_tags(made):
    made.build()
    conn = sqlite3.connect(made.out / "manifest.sqlite")
    query = "SELECT attack_id, vocoder, source_recording FROM clip_tags WHERE clip_id = ?"
    assert conn.execute(query, ("DF_E_000",)).fetchone() == (None, None, "LA_0201_r1")
    assert conn.execute(query, ("DF_E_001",)).fetchone() == ("A07", "class_a", None)
    conn.close()


def test_the_output_does_not_depend_on_the_order_of_the_inputs(made):
    first = made.build()
    second = made.build(
        trials=made.trials[::-1], recordings=made.recordings[::-1], out_dir=made.tmp / "again"
    )
    for name in ("manifest_hash", "clip_tags_sha256", "df_counts"):
        assert first[name] == second[name]
    csv = [(d / "manifest.csv").read_bytes() for d in (made.out, made.tmp / "again")]
    assert csv[0] == csv[1]
    # The hash covers the tags and nothing else.
    changed = read_clip_tags(made.out / "manifest.sqlite")
    changed["DF_E_009"] = dataclasses.replace(changed["DF_E_009"], codec="nocodec_2")
    assert clip_tags_sha256(changed) != first["clip_tags_sha256"]


def test_several_maps_with_their_own_layouts_and_audio_folders(made):
    second_dir = made.tmp / "part2"
    second_dir.mkdir()
    second_map = second_dir / made.map_path.name  # the same file name in another folder
    (made.audio / "DF_E_005.flac").rename(second_dir / "DF_E_005.flac")
    named = [(row[0], row[4] if row[1] == "-" else row[1]) for row in made.recordings[8:]]
    second_map.write_text("recording,trial\n" + "".join(f"{b},{a}\n" for a, b in named))
    layout = df.SourceMapLayout(
        2, trial_field=1, recording_fields=(0,), header_rows=1, delimiter=","
    )
    made.build(
        recordings=made.recordings[:8],
        source_maps=[(made.map_path, LAYOUT), (second_map, layout)],
        audio_dirs=[made.audio, second_dir],
    )
    assert len(read_clip_tags(made.out / "manifest.sqlite")) == 24
    summary = json.loads((made.out / "manifest_summary.json").read_text())
    assert {m["sha256"] for m in summary["df_source_maps"]} == {
        mm.file_checksum(made.map_path), mm.file_checksum(second_map)
    }


def test_bona_fide_trials_may_carry_another_placeholder(made):
    trials = [list(row) for row in made.trials]
    for row in trials:
        if row[5] == "bonafide":
            row[4], row[8] = "real", "natural"
    expected = dataclasses.replace(EXPECTED, bonafide_attack="real", bonafide_vocoder="natural")
    changed = made.build(trials=trials, expected=expected, out_dir=made.tmp / "other")
    assert changed["clip_tags_sha256"] == made.build()["clip_tags_sha256"]
    # A fake is never without an attack, whatever the real ones carry.
    details = _refused_again(made, trials=_with(trials, 1, 4, "-"), expected=expected)
    assert details["attack"] == "-"


def _refused_again(made, **build) -> dict:
    with pytest.raises(df.DfManifestRefused, match="attack_label_conflict") as caught:
        made.build(out_dir=made.tmp / "third", **build)
    return caught.value.details


def test_absent_map_entries_and_repeated_audio_are_reported(made):
    (made.audio / "DF_E_001.flac").write_bytes((made.audio / "DF_E_000.flac").read_bytes())
    fakes = {row[1] for row in made.trials if row[3] == "asvspoof" and row[5] == "spoof"}
    result = made.build(recordings=[row for row in made.recordings if row[0] not in fakes])
    assert result["df_counts"]["clips_absent_from_map"] == 4
    summary = json.loads((made.out / "manifest_summary.json").read_text())
    assert summary["df_repeated_audio"] == 1


# --- the file map -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a/b", "a_b"),
        ("a/b_HUB", "a_b"),
        ("a_b_SPO", "a_b"),
        ("a_HUB_b", "a_HUB_b"),
        ("a_SPO_HUB", "a_SPO"),
        ("-", None),
    ],
)
def test_a_recording_has_one_spelling(raw, expected):
    assert df.normalize_recording(raw) == expected


def test_the_caller_states_the_map_layout():
    layout = df.SourceMapLayout(
        3, trial_field=2, recording_fields=(0,), header_rows=1, delimiter=","
    )
    text = "recording,x,trial\nr/1_HUB, y ,DF_1\n\n-,y,DF_2\n"
    assert df.parse_source_map(text, layout, "m") == {"DF_1": "r_1", "DF_2": None}


@pytest.mark.parametrize(
    "wrong",
    [
        (2, 0, (), 0, None),
        (2, 0, (0,), 0, None),
        (3, 0, (1, 1), 0, None),
        (2, 0, (2,), 0, None),
        (3, 0, (1, 3), 0, None),
        (2, -1, (0,), 0, None),
        (2, 0, (1,), -1, None),
    ],
)
def test_an_impossible_map_layout_is_refused(wrong):
    with pytest.raises(ValueError):
        df.SourceMapLayout(*wrong)


def test_the_recording_is_read_from_whichever_column_holds_it():
    text = _map_text([
        ["DF_1", "p1_001", "-", "-", "-"],
        ["DF_2", "-", "p2", "-", "p1/002_HUB"],
        ["DF_3", "-", "p2", "A text to speak.", "-"],
    ])
    assert df.parse_source_map(text, LAYOUT, "m") == {
        "DF_1": "p1_001", "DF_2": "p1_002", "DF_3": None,
    }


@pytest.mark.parametrize("column", [1, 4])
def test_reading_only_one_recording_column_is_refused(made, column):
    made.build(out_dir=made.tmp / "good")  # writes the inputs
    layout = dataclasses.replace(LAYOUT, recording_fields=(column,))
    with pytest.raises(df.DfManifestRefused, match="counts_mismatch"):
        df.load_df_trials(made.metadata_path, [(made.map_path, layout)], EXPECTED)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda m: [*m, m[0]], "duplicate_map_entry"),
        (lambda m: [["DF_E_000"], *m[1:]], "source_map_layout"),
        (lambda m: _with(m, 0, 1, "_HUB"), "source_map_layout"),
        (lambda m: _with(m, 9, 1, "V18_A/r1"), "source_map_layout"),  # both columns filled
        (lambda m: _with(m, 9, 1, "V18_B/r1"), "source_map_layout"),  # the same one twice
        (lambda m: m[1:], "counts_mismatch"),  # a real trial without a recording
        (lambda m: _with(m, 9, 4, "-"), "counts_mismatch"),  # a VCC fake without one
        (lambda m: _with(m, 1, 4, "V18_A/r1"), "counts_mismatch"),  # a 2019 fake with one
        (lambda m: _with(m, 0, 1, "V18_A/r1"), "recording_in_two_sources"),
        # As many recordings as expected, but one occurs on fakes only.
        (lambda m: _with(_with(m, 8, 1, "V18_B/r1"), 10, 1, "V18_B/r1"), "counts_mismatch"),
    ],
)
def test_a_wrong_file_map_is_refused(made, change, reason):
    _refused(made, reason, recordings=change(made.recordings))


def test_a_trial_in_two_maps_or_a_map_given_twice_is_refused(made):
    second = made.tmp / "map2.txt"
    second.write_text(_map_text([["DF_E_000", "x", "-", "-", "-"]]))
    for path in (second, made.map_path):
        maps = [(made.map_path, LAYOUT), (path, LAYOUT)]
        _refused(made, "duplicate_map_entry", source_maps=maps)


# --- the trial metadata -----------------------------------------------------


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda t: [t[0][:12], *t[1:]], "metadata_layout"),
        (lambda t: [[*t[0], "x"], *t[1:]], "metadata_layout"),
        (lambda t: [*t, t[0]], "duplicate_trial"),
        (lambda t: _with(t, 24, 1, "DF_E_000"), "duplicate_trial"),  # in another subset
        (lambda t: _with(t, 0, 7, "Eval"), "unknown_value"),
        (lambda t: _with(t, 0, 3, "vcc2022"), "unknown_value"),
        (lambda t: _with(t, 0, 2, "codec_b"), "unknown_value"),
        (lambda t: _with(t, 1, 8, "class_c"), "unknown_value"),
        (lambda t: _with(t, 1, 8, "-"), "unknown_value"),  # a fake without a vocoder class
        (lambda t: _with(t, 0, 8, "class_a"), "unknown_value"),  # a real one with a class
        (lambda t: _with(t, 0, 5, "genuine"), "unknown_value"),
        (lambda t: _with(t, 0, 4, "A07"), "attack_label_conflict"),
        (lambda t: _with(t, 1, 4, "-"), "attack_label_conflict"),
        (lambda t: _with(t, 0, 0, "-"), "speaker_missing"),
        (lambda t: _with(t, 0, 6, "trim"), "counts_mismatch"),  # left out, so one too few
        (lambda t: t[1:], "counts_mismatch"),
        (lambda t: t[:-1], "counts_mismatch"),
        (lambda t: _with(t, 0, 0, "LA_0203"), "counts_mismatch"),
    ],
)
def test_wrong_trial_metadata_is_refused(made, change, reason):
    _refused(made, reason, trials=change(made.trials))


@pytest.mark.parametrize(
    "field",
    [
        f.name
        for f in dataclasses.fields(df.DfExpectations)
        if f.type != "str" and not f.name.endswith("_sha256")
    ],
)
def test_every_expected_count_is_checked(made, field):
    value = getattr(EXPECTED, field)
    if isinstance(value, int):
        wrong = value + 1
    elif isinstance(value, frozenset):
        wrong = value | {"not_present"}
    else:
        first = next(iter(value))
        wrong = {**value, first: value[first] + 1}
    details = _refused(
        made, "counts_mismatch", expected=dataclasses.replace(EXPECTED, **{field: wrong})
    )
    assert field in details


def test_the_input_files_must_have_the_expected_hashes(made):
    made.build(out_dir=made.tmp / "good")  # writes the inputs
    hashes = {
        "metadata_sha256": mm.file_checksum(made.metadata_path),
        "source_map_sha256": frozenset({mm.file_checksum(made.map_path)}),
    }
    expected = dataclasses.replace(EXPECTED, **hashes)
    made.build(expected=expected, out_dir=made.tmp / "same")

    # Two real trials of one speaker swap their codecs: every count stays the same.
    swapped = _with(_with(made.trials, 8, 2, "codec_a"), 10, 2, "nocodec")
    made.build(trials=swapped, out_dir=made.tmp / "unnoticed")
    details = _refused(made, "input_hash_mismatch", trials=swapped, expected=expected)
    assert details["expected"] == hashes["metadata_sha256"]

    # A row that moves its recording to the other column.
    moved = _with(_with(made.recordings, 9, 4, "-"), 9, 1, made.recordings[9][4])
    details = _refused(made, "input_hash_mismatch", recordings=moved, expected=expected)
    assert details["expected"] == sorted(hashes["source_map_sha256"])


def test_the_metadata_can_be_checked_without_audio(made):
    made.build()
    checked = df.load_df_trials(made.metadata_path, [(made.map_path, LAYOUT)], EXPECTED)
    assert len(checked.trials) == 24
    assert checked.counts["clips"]["vcc2018/spoof"] == 4
    assert checked.metadata_sha256 == mm.file_checksum(made.metadata_path)
    assert checked.source_maps == (
        {"file": "map.txt", "sha256": mm.file_checksum(made.map_path)},
    )


def test_the_real_release_needs_its_codec_and_vocoder_names():
    codecs = ["nocodec", *(f"c{i}" for i in range(8))]
    vocoders = [f"v{i}" for i in range(5)]
    real = {"bonafide_attack": "-", "bonafide_vocoder": "x"}
    # Plan section 6. A typo in the module would look like a fault of the real files.
    assert df.expected_df_eval(codecs, vocoders, **real) == df.DfExpectations(
        metadata_rows=611829,
        clips={
            ("asvspoof", "bonafide"): 7939,
            ("asvspoof", "spoof"): 73856,
            ("vcc2018", "bonafide"): 3780,
            ("vcc2018", "spoof"): 182403,
            ("vcc2020", "bonafide"): 3150,
            ("vcc2020", "spoof"): 262800,
        },
        clips_without_recording={("asvspoof", "spoof"): 56997},
        speakers=93,
        vcc_speakers=26,
        vcc_spoof_speakers=14,
        vcc_recordings={"vcc2018": 420, "vcc2020": 350},
        la_no_codec_clips={"bonafide": 386, "spoof": 3453},
        codecs=frozenset(codecs),
        vocoders=frozenset(vocoders),
        **real,
        metadata_sha256="70e0e7d5964562cb0166e79143f73beaeaf77ee18e799fa4156355a57006d800",
        source_map_sha256=frozenset({
            "ac89dc6525c8f339800553c4006743e967efaed14ec33c6298bb722c667367fd",
            "f9faba9e43870b5cf30493332d30b7b98f602ea306989c9eabdde87a68fb70e4",
        }),
    )
    for wrong in ((codecs[:8], vocoders), (codecs, vocoders[:4]), (["c8", *codecs[1:]], vocoders)):
        with pytest.raises(ValueError, match="9 codec"):
            df.expected_df_eval(*wrong, **real)


# --- the LA manifest --------------------------------------------------------


def _la(made, change) -> dict:
    """Builder arguments for an LA manifest with changed rows and a matching hash."""

    rows = [change(dict(row)) for row in made.la_rows]
    catalog = mm.write_manifest_sqlite(rows, made.tmp / "la2.sqlite")
    return {"la_catalog": catalog, "la_manifest_hash": mm.compute_manifest_hash(rows)}


def _split(split: str, **fields):
    return lambda row: {**row, **fields} if row["official_split"] == split else row


def _dev(**fields):
    return _split("development", **fields)


def test_another_la_manifest_is_refused(made):
    details = _refused(made, "la_manifest_hash_mismatch", la_manifest_hash="0" * 64)
    assert details["got"] == mm.compute_manifest_hash(made.la_rows)
    _refused(made, "la_catalog_not_found", la_catalog=made.tmp / "none.sqlite")
    text, empty = made.tmp / "text.sqlite", made.tmp / "empty.sqlite"
    text.write_text("not a database, but long enough to be read as a broken one" * 20)
    sqlite3.connect(empty).close()
    empty.touch()
    for catalog in (text, empty):
        _refused(made, "la_catalog_invalid", la_catalog=catalog)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_dev(development_role=None), "la_rows_incomplete"),
        (_dev(speaker_id=None), "la_rows_incomplete"),
        (_dev(local_path=None), "la_rows_incomplete"),
        (_dev(official_split="train", development_role=None), "la_development_empty"),
        (_dev(duration_seconds=0), "la_rows_invalid"),
        (_dev(speaker_id="V18_A"), "speaker_overlap"),
        (_split("train", speaker_id="V18_A"), "speaker_overlap"),
        (_split("train", speaker_id=None), "la_speakers_unknown"),
        (_split("train", official_split="evaluation"), "la_speakers_unknown"),
        (_split("evaluation", speaker_id="LA_0201"), "la_speaker_not_in_evaluation"),
        (
            lambda r: {**r, "clip_id": "DF_E_000"} if r["clip_id"] == "LA_0001_D_B0" else r,
            "clip_id_overlap",
        ),
    ],
)
def test_unusable_la_rows_are_refused_before_audio_is_read(made, change, reason, monkeypatch):
    monkeypatch.setattr(df, "_find_audio", None)
    _refused(made, reason, **_la(made, change))


# --- the audio --------------------------------------------------------------


def _cut(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def _damage(path: Path) -> None:
    """The header stays good, so only a full decode finds it."""

    data = bytearray(path.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 50] = bytes(50)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize(
    "spoil",
    [
        _cut,
        _damage,
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(b"not audio"),
        lambda path: _write_flac(path, rate=8000),
        lambda path: _write_flac(path, channels=2),
        lambda path: sf.write(str(path), np.zeros(0), 16000, format="FLAC"),
    ],
    ids=["cut", "damaged", "empty_file", "not_audio", "8_kHz", "stereo", "no_samples"],
)
def test_bad_audio_is_refused(made, spoil):
    names = [f"DF_E_{i:03d}" for i in range(3, 10)]
    for name in names:
        spoil(made.audio / f"{name}.flac")
    details = _refused(made, "audio_unreadable")
    assert details["n"] == 7
    assert [text.split(":")[0] for text in details["files"]] == names  # every one of them


def test_a_long_list_of_bad_files_is_shortened_in_the_message_only():
    refusal = df.DfManifestRefused("audio_unreadable", files=[f"f{i}" for i in range(9)])
    assert len(refusal.details["files"]) == 9
    assert "'f4', 'and 4 more'" in str(refusal) and "f5" not in str(refusal)


def test_a_read_error_is_not_reported_as_bad_audio(made, monkeypatch):
    def lost(path):
        raise OSError(errno.EIO, "disk gone")

    monkeypatch.setattr(df, "_decode_fully", lost)
    with pytest.raises(OSError, match="disk gone"):
        made.build()
    assert not made.out.exists()


def test_missing_or_repeated_audio_is_refused(made):
    copy = made.tmp / "copy"
    copy.mkdir()
    _write_flac(copy / "DF_E_001.flac")
    assert _refused(made, "audio_found_twice", audio_dirs=[made.audio, copy])["n"] == 1
    _refused(made, "audio_dir_not_found", audio_dirs=[made.tmp / "none"])
    (made.audio / "DF_E_001.flac").unlink()
    assert _refused(made, "audio_missing")["examples"] == ["DF_E_001"]


# --- the output -------------------------------------------------------------


def test_an_existing_output_is_refused_and_kept(made):
    made.build()
    before = {p.name: p.read_bytes() for p in made.out.iterdir()}
    with pytest.raises(df.DfManifestRefused, match="output_exists"):
        made.build()
    assert {p.name: p.read_bytes() for p in made.out.iterdir()} == before
    assert list(made.out.parent.iterdir()) == [made.out]


def test_an_output_that_appears_during_the_build_is_kept(made, monkeypatch):
    def write(rows, path):
        made.out.mkdir()
        (made.out / "manifest.sqlite").write_text("another build")
        return path

    monkeypatch.setattr(df, "write_manifest_csv", write)
    with pytest.raises(df.DfManifestRefused, match="output_exists"):
        made.build()
    assert [p.name for p in made.out.iterdir()] == ["manifest.sqlite"]
    assert list(made.out.parent.iterdir()) == [made.out]


@pytest.mark.parametrize("step", ["write_clip_tags", "write_manifest_csv", "read_clip_tags"])
def test_a_build_that_fails_while_writing_leaves_nothing(made, monkeypatch, step):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(df, step, fail)
    with pytest.raises(OSError, match="disk full"):
        made.build()
    assert not list(made.out.parent.iterdir())


def test_what_was_written_is_checked_before_it_is_published(made, monkeypatch):
    write_rows, write_tags = df.write_manifest_sqlite, df.write_clip_tags
    monkeypatch.setattr(
        df, "write_manifest_sqlite", lambda rows, *a, **k: write_rows(rows[1:], *a, **k)
    )
    _refused(made, "self_check_failed")
    monkeypatch.setattr(df, "write_manifest_sqlite", write_rows)
    monkeypatch.setattr(
        df, "write_clip_tags", lambda path, tags: write_tags(path, dict(list(tags.items())[1:]))
    )
    _refused(made, "self_check_failed")


def test_a_failed_move_is_not_reported_as_an_existing_output(made, monkeypatch):
    def replace(self, target):
        raise OSError(errno.EXDEV, "another device")

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="another device"):
        made.build()
    assert not list(made.out.parent.iterdir())


def test_missing_inputs_are_refused(made):
    _refused(made, "input_not_found", metadata_path=made.tmp / "none.txt")
    _refused(made, "input_not_found", source_maps=[(made.tmp / "none.txt", LAYOUT)])
    binary = made.tmp / "keys.tar.gz"
    binary.write_bytes(b"\x1f\x8b\xff\xfe")
    _refused(made, "input_not_text", metadata_path=binary)


# --- the settings file ------------------------------------------------------

SETTINGS = Path(__file__).parents[1] / "configs/df/manifest.yaml"


def test_the_committed_settings_are_those_of_the_real_release():
    expected, layout, digest = df.load_df_settings(SETTINGS)
    assert expected == df.expected_df_eval(
        ["nocodec", "low_mp3", "high_mp3", "low_m4a", "high_m4a", "low_ogg", "high_ogg",
         "mp3m4a", "oggm4a"],
        ["neural_vocoder_autoregressive", "neural_vocoder_nonautoregressive",
         "traditional_vocoder", "waveform_concatenation", "unknown"],
        bonafide_attack="-",
        bonafide_vocoder="bonafide",
    )
    assert layout == LAYOUT
    assert digest == mm.file_checksum(SETTINGS)


def test_the_settings_sit_where_no_evaluation_freeze_pins_them():
    hashes = compute_config_hashes(SETTINGS.parents[1])
    assert hashes, "the freeze pins the top-level settings"
    assert SETTINGS.name not in hashes


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("version: df-manifest-v1", "version: df-manifest-v2"),
        ("version: df-manifest-v1", "version: df-manifest-v1\nversion: df-manifest-v1"),
        ("version: df-manifest-v1", "version: df-manifest-v1\nextra: 1"),
        ("version: df-manifest-v1", "version: [df-manifest-v1"),  # not YAML
        ("version: df-manifest-v1", ""),
        ("  - oggm4a", "  - oggm4a\n  - oggm4a"),
        ("  - oggm4a", ""),
        ("  - oggm4a", "  - no"),  # YAML reads a boolean
        ("  - unknown", "  - 5"),
        ('attack: "-"', "attack: null"),
        ('attack: "-"', 'attack: ""'),
        ("  vocoder: bonafide", ""),
        ("n_fields: 5", "n_fields: 4"),
        ("trial_field: 0", "trial_field: false"),
        ("trial_field: 0", 'trial_field: "0"'),
        ("[1, 4]", "4"),
        ("[1, 4]", "[]"),
        ("[1, 4]", "[1, 1]"),
        ("header_rows: 1", "header_rows: -1"),
        (r'delimiter: "\t"', 'delimiter: ""'),
        (r'delimiter: "\t"', "delimiter: 9"),
        ("n_fields: 5", 'n_fields: !!int ""'),  # PyYAML raises no YAMLError on these four
        ("n_fields: 5", "n_fields: !!bool x"),
        ("n_fields: 5", "n_fields: !!timestamp x"),
        ("n_fields: 5", "n_fields: " + "[" * 5000),
    ],
)
def test_wrong_settings_are_refused(tmp_path, old, new):
    text = SETTINGS.read_text(encoding="utf-8")
    assert text.count(old) == 1
    changed = tmp_path / "manifest.yaml"
    changed.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(df.DfManifestRefused) as caught:
        df.load_df_settings(changed)
    assert caught.value.reason == "settings_invalid"


def test_unreadable_settings_are_refused(tmp_path):
    (tmp_path / "binary.yaml").write_bytes(b"\xff\xfe")
    (tmp_path / "empty.yaml").touch()
    for name in ("none.yaml", "binary.yaml", "empty.yaml", "."):
        with pytest.raises(df.DfManifestRefused, match="settings_invalid"):
            df.load_df_settings(tmp_path / name)


# --- the command ------------------------------------------------------------


@pytest.fixture
def command(made, monkeypatch, capsys):
    """Run ``build-df-manifest`` on the synthetic input; give the exit code and the JSON.

    The counts and hashes of the synthetic input replace the real ones. The names still
    come from the settings file, so the test fails if they are not passed on.
    """

    made.build(out_dir=made.tmp / "direct")  # writes the text files, and to compare with
    text = SETTINGS.read_text(encoding="utf-8")
    names = text.index("codecs:"), text.index("# What a real trial holds")
    settings = made.tmp / "settings.yaml"
    settings.write_text(
        text[: names[0]]
        + "codecs: [nocodec, codec_a]\nvocoders: [class_a, class_b]\n"
        + text[names[1] :]
    )
    monkeypatch.setattr(
        df,
        "expected_df_eval",
        lambda codecs, vocoders, **bonafide: dataclasses.replace(
            EXPECTED, codecs=frozenset(codecs), vocoders=frozenset(vocoders), **bonafide
        ),
    )
    la_dir = made.tmp / "la"
    la_dir.mkdir()
    made.la_catalog.rename(la_dir / "manifest.sqlite")
    record = made.tmp / "reservation.json"
    record.write_text(json.dumps(reservation.build_reservation_record(made.plan)))
    text_files = ["--metadata", made.metadata_path, "--source-map", made.map_path]
    build = {
        "--audio-dir": made.audio, "--la-manifest-dir": la_dir,
        "--reservation": record, "--out-dir": made.out,
    }

    def run(*extra, settings=settings, text_files=text_files, **changes):
        chosen = {**build, **{f"--{k.replace('_', '-')}": v for k, v in changes.items()}}
        if "--metadata-only" in extra:
            chosen = {flag: v for flag, v in chosen.items() if flag not in build}
        flags = [item for pair in chosen.items() if pair[1] is not None for item in pair]
        capsys.readouterr()
        code = main([
            str(a) for a in
            ["build-df-manifest", "--settings", settings, *text_files, *flags, *extra]
        ])
        out, err = capsys.readouterr()
        return code, json.loads(out), err

    return SimpleNamespace(run=run, build=build, record=record, settings=settings, la_dir=la_dir)


def test_the_command_builds_what_the_module_builds(made, command):
    code, result, err = command.run()
    assert code == 0 and (result["status"], result["mode"]) == ("ok", "build")
    direct = json.loads((made.tmp / "direct" / "manifest_summary.json").read_text())
    for name in ("manifest_hash", "clip_tags_sha256", "df_counts"):
        assert result[name] == direct[name]
    assert result["settings_sha256"] == mm.file_checksum(command.settings)
    assert result["git_commit"] == mm.git_commit()
    assert "decoded 0 of 24 files" in err
    rows, _ = mm.read_manifest_sqlite(made.out / "manifest.sqlite")
    check_tags(rows, read_clip_tags(made.out / "manifest.sqlite"), result["clip_tags_sha256"])


def test_the_metadata_can_be_checked_with_the_command(made, command, monkeypatch):
    for name in ("_find_audio", "_load_la_development", "_decode_fully"):
        monkeypatch.setattr(df, name, None)
    code, result, _ = command.run("--metadata-only")
    assert code == 0 and result["mode"] == "metadata_only"
    assert result["df_counts"]["clips"]["vcc2018/spoof"] == 4
    assert result["df_metadata_sha256"] == mm.file_checksum(made.metadata_path)
    assert result["settings_sha256"] == mm.file_checksum(command.settings)
    assert not made.out.exists()


def test_other_development_roles_are_refused_before_audio_is_read(made, command, monkeypatch):
    """A catalog that fits its own hash, but not the frozen reservation."""

    swap = {"select": "threshold", "threshold": "select", None: None}
    rows = [{**r, "development_role": swap[r["development_role"]]} for r in made.la_rows]
    other = made.tmp / "other"
    other.mkdir()
    mm.write_manifest_sqlite(rows, other / "manifest.sqlite")
    monkeypatch.setattr(df, "_decode_fully", None)
    code, result, _ = command.run(la_manifest_dir=other)
    assert (code, result["reason"]) == (1, "la_manifest_hash_mismatch")
    assert result["got"] == mm.compute_manifest_hash(rows)
    assert not made.out.exists()


def test_the_real_settings_refuse_other_files(command, monkeypatch):
    monkeypatch.undo()  # the real counts and hashes again
    for extra in ((), ("--metadata-only",)):
        code, result, _ = command.run(*extra, settings=SETTINGS)
        assert (code, result["status"], result["reason"]) == (1, "refused", "input_hash_mismatch")


@pytest.mark.parametrize("flag", ["audio_dir", "la_manifest_dir", "reservation", "out_dir"])
def test_the_arguments_must_fit_the_mode(command, flag):
    name = f"--{flag.replace('_', '-')}"
    code, result, _ = command.run(**{flag: None})
    assert (code, result["reason"], result["missing"]) == (1, "missing_arguments", [name])
    code, result, _ = command.run("--metadata-only", name, command.build[name])
    assert (code, result["reason"], result["arguments"]) == (1, "arguments_not_used", [name])


def test_an_output_that_git_would_see_is_refused(command):
    target = Path(__file__).parents[1] / "reports" / "df_manifest_test"
    code, result, _ = command.run(out_dir=target)
    assert (code, result["reason"]) == (1, "out_dir_not_ignored")
    assert not target.exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda record: {k: v for k, v in record.items() if k != "manifest_hash_after"},
        lambda record: {**record, "manifest_hash_after": None},
        lambda record: {**record, "manifest_hash_after": "0" * 63},
        lambda record: {**record, "speakers": {}},
        lambda record: [],
    ],
)
def test_a_bad_reservation_record_is_refused(command, change):
    command.record.write_text(json.dumps(change(json.loads(command.record.read_text()))))
    code, result, _ = command.run()
    assert (code, result["reason"]) == (1, "reservation_invalid")


def test_a_missing_reservation_record_and_bad_settings_are_refused(made, command):
    none = made.tmp / "none"
    assert command.run(reservation=none)[1]["reason"] == "reservation_record_not_found"
    assert command.run(settings=none)[1]["reason"] == "settings_invalid"
    command.record.write_text("[" * 200_000)
    assert command.run()[1]["reason"] == "reservation_invalid"


def test_every_map_and_audio_folder_reaches_the_builder(made, command):
    header, *rows = made.map_path.read_text().splitlines(keepends=True)
    maps, folders = [], []
    clips = sorted(made.audio.glob("*.flac"))
    for part in range(2):
        maps.append(made.tmp / f"part{part}.txt")
        maps[part].write_text(header + "".join(rows[part::2]))
        folders.append(made.tmp / f"audio{part}")
        folders[part].mkdir()
        for clip in clips[part::2]:
            clip.rename(folders[part] / clip.name)
    text_files = ["--metadata", made.metadata_path]
    text_files += [item for path in maps for item in ("--source-map", path)]

    code, result, _ = command.run("--metadata-only", text_files=text_files)
    assert code == 0 and len(result["df_source_maps"]) == 2
    code, result, _ = command.run(
        "--audio-dir", folders[1], text_files=text_files, audio_dir=folders[0]
    )
    direct = json.loads((made.tmp / "direct" / "manifest_summary.json").read_text())
    assert (code, result["manifest_hash"]) == (0, direct["manifest_hash"])


@pytest.mark.parametrize("clean", [True, False])
def test_the_code_state_is_the_one_before_the_build(command, monkeypatch, clean):
    state = {"commit": "before", "clean": clean}
    monkeypatch.setattr(cli, "git_commit", lambda: state["commit"])
    monkeypatch.setattr(cli, "_tracked_files_clean", lambda: state["clean"])
    load = df.load_df_settings

    def change_the_checkout(path):
        state.update(commit="after", clean=not clean)
        return load(path)

    monkeypatch.setattr(df, "load_df_settings", change_the_checkout)
    code, result, _ = command.run()
    assert (code, result["git_commit"], result["tracked_files_clean"]) == (0, "before", clean)


@pytest.mark.parametrize("mode", [(), ("--metadata-only",)])
def test_the_text_files_are_always_needed(command, mode):
    code, result, _ = command.run(*mode, text_files=[])
    assert (code, result["reason"]) == (1, "missing_arguments")
    assert result["missing"] == ["--metadata", "--source-map"]


def test_unusable_paths_are_refused_before_decoding(made, command, monkeypatch):
    monkeypatch.setattr(df, "_decode_fully", None)
    loop = made.tmp / "loop"
    loop.symlink_to(loop)
    below_a_file = made.metadata_path / "manifest"
    for change, reason in [
        ({"out_dir": below_a_file}, "out_dir_unusable"),
        ({"out_dir": loop}, "out_dir_unusable"),
        ({"audio_dir": loop}, "audio_dir_unreadable"),
    ]:
        code, result, _ = command.run(**change)
        assert (code, result["reason"]) == (1, reason), change


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_a_lack_of_permission_is_refused_before_decoding(made, command, monkeypatch):
    monkeypatch.setattr(df, "_decode_fully", None)
    locked = made.tmp / "locked"
    locked.mkdir()
    secret = made.tmp / "secret.txt"
    secret.touch()
    for path in (locked, secret):
        path.chmod(0)
    try:
        for change, reason in [
            ({"text_files": ["--metadata", secret, "--source-map", made.map_path]},
             "input_unreadable"),
            ({"audio_dir": locked}, "audio_dir_unreadable"),
            ({"la_manifest_dir": locked}, "la_catalog_invalid"),
            ({"reservation": locked / "record.json"}, "reservation_invalid"),
            ({"out_dir": locked / "manifest"}, "out_dir_unusable"),
        ]:
            code, result, _ = command.run(**change)
            assert (code, result["reason"]) == (1, reason), change
    finally:
        locked.chmod(0o700)


def test_a_missing_git_is_refused_in_a_build_only(command, monkeypatch):
    monkeypatch.setenv("PATH", "")
    code, result, _ = command.run()
    assert (code, result["reason"]) == (1, "out_dir_unusable")
    assert "git" in result["detail"]
    code, result, _ = command.run("--metadata-only")
    assert (code, result["git_commit"]) == (0, "unknown")


def test_an_la_manifest_with_mixed_clip_ids_is_refused(command, made, monkeypatch):
    def rows_with_mixed_ids(path):
        return [{**made.la_rows[0], "clip_id": None}, made.la_rows[1]], {}

    monkeypatch.setattr(df, "read_manifest_sqlite", rows_with_mixed_ids)
    code, result, _ = command.run()
    assert (code, result["reason"]) == (1, "la_catalog_invalid")
