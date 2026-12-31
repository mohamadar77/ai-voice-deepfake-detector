"""The E1 and E2 training runs (#84, WP4): settings, gates, treatment and checkpoint choices.

A study file of version ``cnn-study-v2`` declares the control arm (E1) and the
treated arm (E2) on top of the Phase 1 study. A Phase 1 run reads none of this.

PyTorch is never imported here: the gates run before it, and the tests load this
module without it. The training loop is in :mod:`voice_detector.cnn_train`.

Refusals raise :class:`~voice_detector.silence_store.ProbeRefused`, as the probe
and ``check-treatment`` commands do; the command prints them as JSON.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from voice_detector import edge_policy as ep
from voice_detector import silence_probes as sp
from voice_detector.crop_policy import MAX_WINDOW_SHORTFALL, crop_rng
from voice_detector.hashing import is_occupied
from voice_detector.reservation import ROLE_SELECT, validate_frozen_record
from voice_detector.silence_store import ProbeRefused

PHASE1_STUDY_VERSION = "cnn-study-v1"
STUDY_VERSION = "cnn-study-v2"

ARMS = ("control", "treated")
FAMILIES = sp.PIN_FAMILIES
CHECKPOINTS = sp.PIN_CHECKPOINTS

# The limits ``check-treatment`` passed under, beside the study file.
CHECK_SETTINGS_NAME = "check_treatment.yaml"
# The silence-trim settings ``check-treatment`` read, beside the base study.
ROBUSTNESS_NAME = "robustness_spec.yaml"

# The run folder.
STARTED_NAME = "run_started.json"
EPOCHS_DIR = "epochs"
NORM_NAME = "cnn_norm_stats.pt"
RESULT_DIR = "result"
STUDY_RUN_NAME = "study_run.json"


def bundle_name(arm: str, family: str, seed: int, checkpoint: str) -> str:
    """A bundle's folder name and ``run_label``. It is unique: pins name a bundle by it."""

    return f"cnn_{arm}_{family}_{seed}_{checkpoint}"


# ---------------------------------------------------------------------------
# Settings: configs/silence/cnn_study_e1e2.yaml
# ---------------------------------------------------------------------------

_TOP_KEYS = (
    "version",
    "declared_on",
    "base",
    "arms",
    "families",
    "selection",
    "seeds",
    "budget",
)
_SHUFFLE_KEYS = (
    "role",
    "metric",
    "bonafide",
    "spoof_per_attack",
    "subset_membership_seed",
    "expected_subset_sha256",
    "donor_seed",
    "cut",
)
_BUDGET_KEYS = ("max_runs", "max_device_hours_total", "max_device_hours_per_run")


@dataclass(frozen=True)
class StudySettings:
    """The declared study, with the Phase 1 study it builds on."""

    path: Path
    sha256: str
    base_path: Path
    base_sha256: str
    base: Mapping[str, Any]
    edge_policy_path: Path  # the treated arm's treatment and the shuffle metric's cut
    max_epochs: Mapping[str, int]  # by family
    patience: int
    spoof_per_attack: int
    membership_seed: int  # which clips the shuffle metric reads, and nothing else
    expected_subset_sha256: str
    donor_seed: int
    seeds: tuple[int, ...]

    def study_config(self, family: str) -> dict[str, Any]:
        """The base study with the family's ``max_epochs``: what one run trains by."""

        config = copy.deepcopy(dict(self.base))
        config["training"]["max_epochs"] = self.max_epochs[family]
        return config


def _invalid(detail: str) -> ProbeRefused:
    return ProbeRefused("study_invalid", detail=detail)


def _exact(value: Any, name: str, keys: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise _invalid(f"{name} needs exactly these keys: {', '.join(keys)}")
    return value


def _whole(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _invalid(f"{name} must be a whole number of at least {minimum}")
    return value


def _equals(section: Mapping[str, Any], name: str, **wanted: str) -> None:
    for key, value in wanted.items():
        if section[key] != value:
            raise _invalid(f"{name}.{key} must be {value}")


def _file_beside(study_path: Path, value: Any, name: str) -> Path:
    if not isinstance(value, str) or Path(value).name != value:
        raise _invalid(f"{name} must be the name of a file beside the study file")
    return study_path.parent / value


def _read_yaml(path: Path) -> dict[str, Any]:
    from voice_detector.evaluation import load_evaluation_spec

    try:
        raw = load_evaluation_spec(path)
    except (ValueError, OSError) as exc:
        raise _invalid(f"{path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise _invalid(f"{path.name} must be a mapping")
    return raw


def study_version(path: Path) -> str:
    """Which recipe the study file asks for. Any version but the two known is refused."""

    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise _invalid(f"{Path(path).name}: {exc}") from exc
    version = raw.get("version") if isinstance(raw, dict) else None
    if version in (None, PHASE1_STUDY_VERSION):
        return PHASE1_STUDY_VERSION
    if version == STUDY_VERSION:
        return STUDY_VERSION
    raise _invalid(
        f"version {version!r} is neither {PHASE1_STUDY_VERSION} nor {STUDY_VERSION}"
    )


def load_study(path: Path) -> StudySettings:
    """Read a ``cnn-study-v2`` file; refuse a missing, unknown or wrongly typed key."""

    path = Path(path).resolve()
    raw = _exact(_read_yaml(path), "the study", _TOP_KEYS)
    if raw["version"] != STUDY_VERSION:
        raise _invalid(f"version must be {STUDY_VERSION}")
    if not isinstance(raw["declared_on"], str):
        raise _invalid("declared_on must be text")
    if not isinstance(raw["base"], str):
        raise _invalid("base must be a path")
    base_path = (path.parent / raw["base"]).resolve()
    base = _read_yaml(base_path)
    if base.get("version") != PHASE1_STUDY_VERSION or not isinstance(base.get("training"), dict):
        raise _invalid(f"base must be a {PHASE1_STUDY_VERSION} study")

    arms = _exact(raw["arms"], "arms", ARMS)
    control = _exact(arms["control"], "arms.control", ("edge_policy",))
    treated = _exact(arms["treated"], "arms.treated", ("edge_policy",))
    if control["edge_policy"] is not None:
        raise _invalid("arms.control.edge_policy must be null")
    edge_policy_path = _file_beside(path, treated["edge_policy"], "arms.treated.edge_policy")

    families = _exact(raw["families"], "families", FAMILIES)
    max_epochs = {
        family: _whole(
            _exact(families[family], f"families.{family}", ("max_epochs",))["max_epochs"],
            f"families.{family}.max_epochs",
        )
        for family in FAMILIES
    }

    selection = _exact(raw["selection"], "selection", ("patience", "natural", "shuffle"))
    patience = _whole(selection["patience"], "selection.patience")
    if patience != base["training"].get("patience"):
        raise _invalid("selection.patience must equal the base study's training.patience")
    natural = _exact(selection["natural"], "selection.natural", ("role", "metric"))
    _equals(natural, "selection.natural", role="select", metric="clip_eer")
    shuffle = _exact(selection["shuffle"], "selection.shuffle", _SHUFFLE_KEYS)
    _equals(shuffle, "selection.shuffle", role="select", metric="clip_eer", bonafide="all")
    if _file_beside(path, shuffle["cut"], "selection.shuffle.cut") != edge_policy_path:
        raise _invalid("selection.shuffle.cut must be the treated arm's edge_policy file")
    expected = shuffle["expected_subset_sha256"]
    if not (
        isinstance(expected, str)
        and len(expected) == 64
        and not set(expected) - set("0123456789abcdef")
    ):
        raise _invalid("selection.shuffle.expected_subset_sha256 must be a SHA-256")

    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise _invalid("seeds must be a list of run seeds")
    seeds = tuple(_whole(seed, "seeds", minimum=0) for seed in seeds)
    if len(set(seeds)) != len(seeds):
        raise _invalid("a run seed appears twice")
    membership_seed = _whole(shuffle["subset_membership_seed"], "subset_membership_seed", minimum=0)
    donor_seed = _whole(shuffle["donor_seed"], "donor_seed", minimum=0)
    if donor_seed in (membership_seed, *seeds):
        raise _invalid("donor_seed must differ from the probe seed and from every run seed")

    budget = _exact(raw["budget"], "budget", _BUDGET_KEYS)
    for key in _BUDGET_KEYS:
        _whole(budget[key], f"budget.{key}")

    return StudySettings(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        base_path=base_path,
        base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
        base=base,
        edge_policy_path=edge_policy_path,
        max_epochs=max_epochs,
        patience=patience,
        spoof_per_attack=_whole(shuffle["spoof_per_attack"], "spoof_per_attack"),
        membership_seed=membership_seed,
        expected_subset_sha256=expected,
        donor_seed=donor_seed,
        seeds=seeds,
    )


# ---------------------------------------------------------------------------
# Gates: everything a study run can refuse before it trains
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StudyRun:
    """One run that passed every gate and claimed its folder."""

    study: StudySettings
    arm: str
    family: str
    seed: int
    out_dir: Path
    treatment: ep.TreatmentSettings
    edge_policy_sha256: str
    robustness_sha256: str | None
    check_report_sha256: str
    expected_pool_sha256: str | None  # the treated arm's, from the check report
    commit: str

    def bundle_name(self, checkpoint: str) -> str:
        return bundle_name(self.arm, self.family, self.seed, checkpoint)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_tree(
    paths: Sequence[Path],
    code_state: Callable[[], Any] | None,
    is_tracked: Callable[[Path, Path | None], bool] | None,
) -> str:
    """A clean tree and tracked settings files, so the commit names what ran."""

    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    if state.changed is None or state.changed:
        raise ProbeRefused(
            "tracked_files_changed",
            changed=list(state.changed) if state.changed is not None else "git cannot say",
            hint="a study run records the commit it ran on; commit or discard changes first",
        )
    root = None if state.root is None else Path(state.root)
    tracked = is_tracked or sp._is_tracked
    for path in paths:
        if not tracked(Path(path), root):
            raise ProbeRefused(
                "settings_not_tracked", file=Path(path).name, hint="pass the committed files"
            )
    return str(state.commit)


def read_check_report(
    path: Path,
    *,
    edge_policy_path: Path,
    check_settings_path: Path,
    reservation_sha256: str,
    robustness_path: Path,
    base_study_path: Path,
    catalog_rows_sha256: str,
    commit: str,
) -> tuple[str, str]:
    """``(report hash, pool hash)`` of a passed ``check-treatment`` report for this run.

    It must be of these settings, these manifest rows and the run's own commit, on a
    tree that stayed clean while it scored: after a later check of changed code has
    failed, an older passing report must not open the gate. The catalog file's own
    hash is not compared, as ``check-treatment`` does not compare it either.
    """

    from voice_detector.check_treatment import REPORT_VERSION

    def refused(detail: str) -> ProbeRefused:
        return ProbeRefused(
            "check_report_invalid",
            report=Path(path).name,
            detail=detail,
            hint="check-treatment must pass on these settings, at this commit, "
            "before an E1 or E2 run",
        )

    try:
        content = Path(path).read_bytes()
        report = json.loads(content)
        provenance = report["provenance"]
        hashes = provenance["settings_sha256"]
        after = provenance["code_state_after_scoring"]
        found = {
            "schema_version": report["schema_version"],
            "status": report["status"],
            "passed": report["passed"],
            "treatment_version": provenance["treatment_version"],
            "git_commit": provenance["git_commit"],
            "commit_after_scoring": after["commit"],
            "clean_after_scoring": after["clean"],
            "edge_policy": hashes["edge_policy"],
            "check_treatment": hashes["check_treatment"],
            "reservation": hashes["reservation"],
            "robustness_spec": hashes["robustness_spec"],
            "cnn_study": hashes["cnn_study"],
            "catalog_rows": hashes["catalog_rows"],
        }
        pool_sha256 = str(provenance["pool"]["sha256"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise refused(f"not a check-treatment report: {type(exc).__name__}") from exc
    wanted = {
        "schema_version": REPORT_VERSION,
        "status": "complete",
        "passed": True,
        "treatment_version": ep.EDGE_POLICY_VERSION,
        "git_commit": commit,
        "commit_after_scoring": commit,
        "clean_after_scoring": True,
        "edge_policy": _sha256(edge_policy_path),
        "check_treatment": _sha256(check_settings_path),
        "reservation": reservation_sha256,
        "robustness_spec": _sha256(robustness_path),
        "cnn_study": _sha256(base_study_path),
        "catalog_rows": catalog_rows_sha256,
    }
    for key, value in wanted.items():
        if found[key] != value or type(found[key]) is not type(value):
            raise refused(f"{key} differs from this run's")
    return hashlib.sha256(content).hexdigest(), pool_sha256


def check_rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """The ``catalog_rows`` hash ``check-treatment`` records, from the same manifest rows."""

    from voice_detector.check_treatment import rows_sha256

    train = [row for label in ep.LABELS for row in sp.pool_rows(rows, label)]
    return rows_sha256({"train": train, "select": sp.select_rows(rows)})


def select_rows_of(
    dev_rows: Sequence[Mapping[str, Any]], frozen_record: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The development ``select`` rows, by the speaker roles of the frozen record."""

    assignment = validate_frozen_record(frozen_record)
    return [
        {**row, "development_role": ROLE_SELECT}
        for row in dev_rows
        if assignment.get(str(row.get("speaker_id"))) == ROLE_SELECT
    ]


def shuffle_subset(
    select_rows: Sequence[Mapping[str, Any]], study: StudySettings
) -> list[Mapping[str, Any]]:
    """The clips of the shuffle metric: E0's subset, or a refusal."""

    subset = sp.draw_subset_rows(
        select_rows, spoof_per_attack=study.spoof_per_attack, seed=study.membership_seed
    )
    digest = sp.subset_hash(subset)
    if digest != study.expected_subset_sha256:
        raise ProbeRefused(
            "subset_mismatch",
            expected=study.expected_subset_sha256,
            found=digest,
            hint="the select rows are not the ones E0 drew its subset from",
        )
    return subset


def check_codec_length(
    robustness: Mapping[str, Any], *, sample_rate_hz: int, window_samples: int
) -> None:
    """Augmentation now runs on the finished window, so the codec must keep its length."""

    codec = robustness.get("training_augmentation", {}).get("transforms", {}).get("codec", {})
    if float(codec.get("probability", 0.5)) <= 0:
        return
    from voice_detector.augmentation import TransformationError, _probe_signal, codec_transform

    signal = _probe_signal(sample_rate_hz)
    signal = np.tile(signal, window_samples // signal.size + 1)[:window_samples]
    try:
        result = codec_transform(
            signal,
            sample_rate=sample_rate_hz,
            bitrate_kbps=int(codec.get("bitrate_kbps", 24)),
        )
    except TransformationError as exc:
        raise ProbeRefused("codec_unusable", detail=str(exc)) from exc
    if window_samples - result.waveform.size > MAX_WINDOW_SHORTFALL:
        raise ProbeRefused(
            "codec_unusable",
            detail=f"the codec returned {result.waveform.size} of {window_samples} samples",
        )


def claim_run_folder(out_dir: Path, marker: Mapping[str, Any]) -> None:
    """Take an empty folder for one run. What is left there is that run's record."""

    out_dir = Path(out_dir)
    if is_occupied(out_dir):
        raise ProbeRefused("run_folder_taken", out_dir=str(out_dir), hint="choose a new --out-dir")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / STARTED_NAME, "x", encoding="utf-8") as handle:
            json.dump(dict(marker), handle, indent=2, sort_keys=True)
    except FileExistsError as exc:
        raise ProbeRefused(
            "run_folder_taken", out_dir=str(out_dir), hint="choose a new --out-dir"
        ) from exc
    except OSError as exc:
        raise ProbeRefused("run_folder_unwritable", out_dir=str(out_dir), error=str(exc)) from exc


def preflight(
    study_path: Path,
    *,
    arm: str,
    seed: int,
    augmented: bool,
    edge_policy_path: Path | None,
    robustness_path: Path | None,
    check_report_path: Path,
    out_dir: Path,
    select_rows: Sequence[Mapping[str, Any]],
    reservation_sha256: str,
    catalog_rows_sha256: str,
    code_state: Callable[[], Any] | None = None,
    is_tracked: Callable[[Path, Path | None], bool] | None = None,
) -> StudyRun:
    """Every check that needs no training audio, then the claim of the run folder.

    The claim comes last: a refused command is not a failed run.
    """

    study = load_study(study_path)
    family = "augmented" if augmented else "clean"
    if arm not in ARMS:
        raise ProbeRefused("arm_invalid", arm=arm, known=list(ARMS))
    if arm == "treated":
        declared = study.edge_policy_path.resolve()
        if edge_policy_path is None or Path(edge_policy_path).resolve() != declared:
            raise ProbeRefused(
                "edge_policy_invalid",
                detail="the treated arm needs --edge-policy naming the study's own file",
                file=declared.name,
            )
    elif edge_policy_path is not None:
        raise ProbeRefused("edge_policy_invalid", detail="the control arm takes no --edge-policy")

    check_settings_path = study.path.parent / CHECK_SETTINGS_NAME
    # What check-treatment read for silence trimming; augmentation settings are recorded apart.
    check_robustness_path = study.base_path.parent / ROBUSTNESS_NAME
    settings_files = [
        study.path,
        study.base_path,
        study.edge_policy_path,
        check_settings_path,
        check_robustness_path,
    ]
    if augmented:
        settings_files.append(Path(robustness_path))
    commit = _check_tree(settings_files, code_state, is_tracked)
    if seed not in study.seeds:
        raise ProbeRefused("seed_not_declared", seed=seed, declared=list(study.seeds))

    mel = study.base.get("mel", {})
    try:
        treatment = ep.load_treatment_settings(
            study.edge_policy_path, sample_rate_hz=int(mel.get("sample_rate_hz", 0))
        )
    except (ValueError, OSError) as exc:
        raise ProbeRefused("edge_policy_invalid", detail=str(exc)) from exc
    if treatment.window_seconds != mel.get("window_seconds"):
        raise ProbeRefused(
            "edge_policy_invalid", detail="edge_policy window_seconds is not the CNN's window"
        )
    report_sha256, pool_sha256 = read_check_report(
        check_report_path,
        edge_policy_path=study.edge_policy_path,
        check_settings_path=check_settings_path,
        reservation_sha256=reservation_sha256,
        robustness_path=check_robustness_path,
        base_study_path=study.base_path,
        catalog_rows_sha256=catalog_rows_sha256,
        commit=commit,
    )
    shuffle_subset(select_rows, study)

    robustness_sha256 = None
    if augmented:
        robustness = _read_yaml(Path(robustness_path))
        robustness_sha256 = _sha256(robustness_path)
        check_codec_length(
            robustness,
            sample_rate_hz=treatment.sample_rate_hz,
            window_samples=treatment.window_samples,
        )

    run = StudyRun(
        study=study,
        arm=arm,
        family=family,
        seed=seed,
        out_dir=Path(out_dir),
        treatment=treatment,
        edge_policy_sha256=_sha256(study.edge_policy_path),
        robustness_sha256=robustness_sha256,
        check_report_sha256=report_sha256,
        expected_pool_sha256=pool_sha256 if arm == "treated" else None,
        commit=commit,
    )
    claim_run_folder(
        run.out_dir,
        {
            "git_commit": commit,
            "study_sha256": study.sha256,
            "arm": arm,
            "family": family,
            "seed": seed,
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    return run


# ---------------------------------------------------------------------------
# The treatment (design 4.2 and revision 2, 3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingTreatment:
    """One training window of a clip in one epoch, as ``check-treatment`` made it.

    No label is taken. A clip with a short core is shown as ``crop-v2`` cuts it,
    repeated to the window's length. It is picklable for DataLoader workers.
    """

    pool: ep.RoomTonePool
    settings: ep.TreatmentSettings
    run_seed: int

    def __call__(self, waveform: np.ndarray, clip_id: str, epoch: int) -> tuple[np.ndarray, bool]:
        """``(window, short core)``. ``epoch`` is counted from 0."""

        treated = ep.treat_window(
            waveform, ep.training_rng(self.run_seed, clip_id, epoch), self.pool, self.settings
        )
        if treated.window is not None:
            return treated.window, False
        length = self.settings.window_samples
        unit, _ = ep.natural_unit(waveform, crop_rng(self.run_seed, clip_id, epoch), length)
        return ep.tile_to(unit, length), True


def build_treatment(
    run: StudyRun,
    train_rows: Sequence[Mapping[str, Any]],
    decode: Callable[[Mapping[str, Any]], Any],
) -> tuple[TrainingTreatment | None, dict[str, Any] | None]:
    """The treated arm's treatment and what the record says of it; None, None for control.

    The room-tone pool comes from train bona fide alone and must be the one
    ``check-treatment`` checked.
    """

    if run.arm != "treated":
        return None, None
    bonafide = [row for row in train_rows if row["label"] == "bonafide"]
    try:
        pool = ep.build_room_tone_pool(bonafide, decode, label="bonafide", settings=run.treatment)
    except ValueError as exc:  # it wraps a decode error; show that refusal as it is
        if isinstance(exc.__cause__, ProbeRefused):
            raise exc.__cause__ from exc
        raise ProbeRefused("pool_rows_invalid", label="bonafide", detail=str(exc)) from exc
    if pool.sha256 != run.expected_pool_sha256:
        raise ProbeRefused(
            "pool_mismatch",
            checked=run.expected_pool_sha256,
            built=pool.sha256,
            hint="check-treatment checked another room-tone pool",
        )
    return TrainingTreatment(pool, run.treatment, run.seed), {
        "version": ep.EDGE_POLICY_VERSION,
        "sha256": run.edge_policy_sha256,
        "pool_sha256": pool.sha256,
        "pool_segments": len(pool),
        "pool_seconds": pool.provenance["total_seconds"],
    }


# ---------------------------------------------------------------------------
# The shuffle metric (design 5.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShuffleSet:
    """E0's subset with its ``shuffle-test`` edges, drawn once with the donor seed."""

    rows: tuple[Mapping[str, Any], ...]
    waveforms: Mapping[str, np.ndarray]  # by clip ID
    subset_sha256: str
    donor_sha256: str
    skipped: Mapping[str, int]  # clips that kept their natural audio, by reason

    def load(self, row: Mapping[str, Any]) -> np.ndarray:
        return self.waveforms[str(row["clip_id"])]


def build_shuffle_set(
    select_rows: Sequence[Mapping[str, Any]],
    study: StudySettings,
    treatment: ep.TreatmentSettings,
    decode: Callable[[Mapping[str, Any]], Any],
) -> ShuffleSet:
    """The ``shuffle-test`` condition of ``probe-dev``, with the donor seed for the probe seed."""

    subset = shuffle_subset(select_rows, study)
    natural = {str(row["clip_id"]): decode(row) for row in subset}
    short_core = [c for c, wave in natural.items() if not ep.cut_edges(wave, treatment).usable]
    donors = sp.draw_donor_ids(subset, short_core, study.donor_seed, "shuffle-test")
    edited: dict[str, np.ndarray] = {}
    skipped = {"short_core": 0, "no_edges": 0}
    for clip_id, waveform in natural.items():
        result = ep.swap_edges(waveform, natural[donors[clip_id]], treatment)
        if result.skipped is not None:
            skipped[result.skipped] += 1
        edited[clip_id] = result.waveform
    return ShuffleSet(
        tuple(subset), edited, sp.subset_hash(subset), sp.donor_hash(donors), skipped
    )


# ---------------------------------------------------------------------------
# Checkpoint choices and stopping (design 5.3)
# ---------------------------------------------------------------------------


@dataclass
class EpochChoices:
    """natural-best, shuffle-best and when to stop. Epochs are counted from 1.

    natural-best is the epoch the Phase 1 rule keeps: a strictly lower EER moves
    it, and after ``patience`` epochs without one it freezes, even if the run goes
    on for the shuffle metric. shuffle-best is the lowest shuffle EER of all
    epochs. The run stops when neither metric has improved for ``patience``
    epochs. Without a shuffle metric this is the Phase 1 rule.
    """

    patience: int
    max_epochs: int
    epochs_run: int = 0
    natural_epoch: int = -1
    natural_eer: float = float("inf")
    natural_stopped_at: int | None = None
    shuffle_epoch: int | None = None
    shuffle_eer: float = float("inf")
    _since_frozen_best: int = 0  # for the freeze
    _lowest_natural: float = float("inf")  # over every epoch, frozen or not
    _since_natural: int = 0
    _since_shuffle: int = 0

    def update(self, natural_eer: float, shuffle_eer: float | None) -> tuple[bool, bool]:
        """Take one epoch's metrics; returns whether it is the new natural and shuffle best."""

        self.epochs_run += 1
        new_natural = new_shuffle = False
        if natural_eer < self._lowest_natural:
            self._lowest_natural, self._since_natural = natural_eer, 0
        else:
            self._since_natural += 1
        if self.natural_stopped_at is None:
            if natural_eer < self.natural_eer:
                self.natural_eer, self.natural_epoch = natural_eer, self.epochs_run
                self._since_frozen_best = 0
                new_natural = True
            else:
                self._since_frozen_best += 1
                if self._since_frozen_best >= self.patience:
                    self.natural_stopped_at = self.epochs_run
        if shuffle_eer is not None:
            if shuffle_eer < self.shuffle_eer:
                self.shuffle_eer, self.shuffle_epoch = shuffle_eer, self.epochs_run
                self._since_shuffle = 0
                new_shuffle = True
            else:
                self._since_shuffle += 1
        return new_natural, new_shuffle

    @property
    def patience_reached(self) -> bool:
        if self._since_natural < self.patience:
            return False
        return self.shuffle_epoch is None or self._since_shuffle >= self.patience

    @property
    def stop_reason(self) -> str:
        return "patience" if self.patience_reached else "max_epochs"

    def selection_record(self) -> dict[str, Any]:
        """What the run record says about the choices."""

        return {
            "natural_best_epoch": self.natural_epoch,
            "shuffle_best_epoch": self.shuffle_epoch,
            "same_epoch": self.natural_epoch == self.shuffle_epoch,
            "patience": self.patience,
            "stopped_at": self.epochs_run,
            "natural_stopped_at": self.natural_stopped_at,
            "stop_reason": self.stop_reason,
            "possibly_unconverged": {
                "natural_best": self.natural_epoch == self.max_epochs,
                "shuffle_best": self.shuffle_epoch == self.max_epochs,
            },
        }
