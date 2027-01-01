"""E0's report must not move when WP3c changes the store and probe-dev (#84).

The reference hash was taken on main at aee047d, before those changes, from a
synthetic v2 run. Only what differs between two runs of the same code, or
between machines, is left out: the run's ID, start time and timings, the store
hash that covers them, and the hardware and library versions.
"""

from __future__ import annotations

import hashlib
import json

from test_silence_rebuild import prepared, rebuild, score

from voice_detector.silence_probes import canonical_json

VARIES = (
    "run_id",
    "started_at",
    "seconds_per_condition",
    "store_sha256",
    "hardware",
    "library_versions",
    "report_library_versions",
    "package_version",
)
E0_AT_AEE047D = "f3089a70e4cb845766149ce74f487297a89fcad8ce69d297c93120f8462e1bf3"


def stable_hash(path) -> str:
    report = json.loads(path.read_text())
    for key in VARIES:
        report["provenance"].pop(key)
    return hashlib.sha256(canonical_json(report).encode()).hexdigest()


def test_e0s_report_is_the_one_main_built_before_wp3c(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    assert stable_hash(pre.report_path) == E0_AT_AEE047D


def test_a_v2_run_json_gains_none_of_the_v3_keys(tmp_path):
    from voice_detector.silence_store import load_store

    pre = prepared(tmp_path)
    score(pre)
    run = load_store(pre.out_dir).run
    assert "edit_sha256" not in run and "compare" not in run["settings_sha256"]
    for entry in run["bundles"].values():
        assert set(entry) == {"bundle_hash", "family", "seed", "frozen_threshold"}


def test_a_rebuild_from_the_store_gives_the_same_report(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    scored = json.loads(pre.report_path.read_text())
    rebuild(pre, reason="rebuilt for the comparison")
    rebuilt = json.loads(pre.report_path.read_text())
    for report in (scored, rebuilt):
        report.pop("report_history")
        report["provenance"].pop("report_library_versions")
        report["provenance"].pop("report_git_commit")
    assert rebuilt == scored
