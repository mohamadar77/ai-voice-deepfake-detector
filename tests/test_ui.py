"""Tests for the UI's HTTP client logic, run in-process against the ASGI app.

The FastAPI ``TestClient`` is an httpx-style client, so the UI functions can be
exercised against the real serving app with a fake scorer: no server, no model, no
dataset, and Streamlit is never imported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from serving_fakes import FAKE_MEL, FakeScorer, audio_bytes, make_settings

from voice_detector.serving.app import create_app
from voice_detector.ui import (
    ApiError,
    check_ready,
    content_type_for,
    decision_text,
    display_spectrogram,
    fetch_model_info,
    headline_rows,
    load_evaluation_summary,
    mel_from_model_info,
    robustness_rows,
    score_clip,
    score_outcome,
    spectrogram_figure,
)


def _client(scorer: FakeScorer | None) -> TestClient:
    return TestClient(create_app(make_settings(), scorer))


def test_content_type_mapping() -> None:
    assert content_type_for("clip.wav") == "audio/wav"
    assert content_type_for("CLIP.FLAC") == "audio/flac"
    assert content_type_for("mystery.bin") == "application/octet-stream"


def test_check_ready_true_with_scorer() -> None:
    readiness = check_ready(_client(FakeScorer()))
    assert readiness.ready is True
    assert readiness.model_version == "cnn:fake"
    assert readiness.preprocessing_version == "mel-v1"
    assert readiness.model_id == "cnn_fake"


def test_check_ready_false_without_scorer() -> None:
    readiness = check_ready(_client(None))
    assert readiness.ready is False
    assert readiness.detail == "The model is not ready."


def test_score_clip_returns_parsed_contract() -> None:
    result = score_clip(_client(FakeScorer(score=0.8, threshold=0.5)), "clip.wav", audio_bytes())
    assert result["decision"] == "flagged_spoof_like"
    assert result["score"] == 0.8
    assert result["model_version"] == "cnn:fake"
    assert result["request_id"]
    assert result["notice"]


def test_score_clip_raises_apierror_on_a_non_audio_upload() -> None:
    with pytest.raises(ApiError) as excinfo:
        score_clip(_client(FakeScorer()), "notes.txt", b"not audio")
    assert excinfo.value.status_code == 415


class _Response:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self._text = text

    def json(self):
        import json

        return json.loads(self._text)


class _StubClient:
    def __init__(self, status_code: int, text: str) -> None:
        self._response = _Response(status_code, text)

    def get(self, url, **kwargs):
        return self._response

    def post(self, url, **kwargs):
        return self._response


@pytest.mark.parametrize("text", ["<html>proxy error</html>", "[1, 2]", "{}"])
def test_a_malformed_api_response_is_reported_not_raised(text: str) -> None:
    client = _StubClient(200, text)
    with pytest.raises(ApiError, match="invalid response"):
        score_clip(client, "clip.wav", audio_bytes())
    if text == "{}":  # an object without the score fields; the other calls accept it
        return
    readiness = check_ready(client)
    assert readiness.ready is False and "invalid response" in readiness.detail
    assert fetch_model_info(client) is None


def test_score_clip_raises_apierror_without_scorer() -> None:
    with pytest.raises(ApiError) as excinfo:
        score_clip(_client(None), "clip.wav", audio_bytes())
    assert excinfo.value.status_code == 503


def test_fetch_model_info_returns_the_limitations() -> None:
    info = fetch_model_info(_client(FakeScorer()))
    assert info is not None and info["limitations"] == ["limitation one"]
    assert fetch_model_info(_client(None)) is None


def test_decision_text_never_says_authentic_or_fake() -> None:
    for decision in ("flagged_spoof_like", "not_flagged"):
        text = decision_text(decision).lower()
        assert "authentic" not in text and "fake" not in text and "real" not in text
    assert decision_text("anything else") == "Unknown decision"


# --- evaluation summary and spectrogram view -------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def test_summary_loads_and_matches_the_serving_candidate() -> None:
    summary = load_evaluation_summary()
    serving = yaml.safe_load((REPO / "configs" / "serving.yaml").read_text())
    assert summary["candidate_id"] == serving["model"]["candidate_id"]
    assert summary["threshold"] == pytest.approx(serving["model"]["expected_threshold"], abs=1e-6)


def test_summary_rejects_a_wrong_version(tmp_path: Path) -> None:
    bad = tmp_path / "summary.yaml"
    bad.write_text("version: other\n")
    with pytest.raises(ValueError):
        load_evaluation_summary(bad)


def test_summary_numbers_appear_in_the_source_document() -> None:
    """Every summary number must be copied from the REPORTED results document."""

    summary = load_evaluation_summary()
    doc = (REPO / summary["source_doc"]).read_text(encoding="utf-8")
    candidate_lines = [
        line for line in doc.splitlines() if line.startswith(f"| {summary['candidate_id']} |")
    ]
    assert candidate_lines
    for item in summary["headline"]:
        needle = f"{item['value']:.2f} [{item['ci'][0]:.2f}, {item['ci'][1]:.2f}]"
        assert any(needle in line for line in candidate_lines), needle
    robustness = summary["robustness"]
    for key in ("eer", "human_false_positive_rate", "synthetic_detection_rate"):
        formatted = [f"{value:.2f}" for value in robustness[key]]
        assert any(
            all(value in line for value in formatted) for line in candidate_lines
        ), (key, formatted)
    pooled = summary["pooled_clean"]
    confusion = pooled["confusion"]
    cells = (confusion["tn"], confusion["fp"], confusion["fn"], confusion["tp"])
    confusion_text = " / ".join(str(cell) for cell in cells)
    assert any(confusion_text in line for line in candidate_lines)


def test_summary_tables_carry_counts_and_stay_descriptive() -> None:
    summary = load_evaluation_summary()
    rows = headline_rows(summary)
    assert all(row["Human clips"] > 0 and row["Synthetic clips"] > 0 for row in rows)
    assert len(robustness_rows(summary)) == len(summary["robustness"]["conditions"])
    assert "significant" not in yaml.safe_dump(summary).lower()
    assert "not an official leaderboard result" in summary["framing"]


def _wav(seconds: float = 2.0, rate: int = 16000) -> bytes:
    import io

    import soundfile as sf

    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    noise = (0.1 * rng.standard_normal(int(seconds * rate))).astype("float32")
    sf.write(buffer, noise, rate, format="WAV")
    return buffer.getvalue()


def test_display_spectrogram_uses_the_shared_log_mel() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    spectrogram = display_spectrogram(_wav(2.0))
    assert spectrogram.shape[0] == 64
    assert spectrogram.shape[1] == 1 + 64000 // 160  # one repeat-padded 4 s window
    assert spectrogram.dtype.kind == "f" and bool(np.isfinite(spectrogram).all())


def test_display_spectrogram_rejects_non_audio() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    with pytest.raises(Exception):  # noqa: B017 - soundfile raises its own error type
        display_spectrogram(b"not audio")


def test_upload_to_display_flow() -> None:
    """Upload -> API score -> decision text -> spectrogram figure, on one clip."""

    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    data = audio_bytes()
    client = _client(FakeScorer(score=0.8, threshold=0.5))
    assert check_ready(client).ready
    result = score_clip(client, "clip.wav", data)
    assert decision_text(result["decision"]).startswith("Flagged")
    figure = spectrogram_figure(display_spectrogram(data))
    assert len(figure.axes) >= 1
    figure.clear()


# --- the picture is drawn with the model's own settings (#137) --------------


@pytest.fixture
def stub_melspec(monkeypatch: pytest.MonkeyPatch):
    """A MelSpec that needs no torchaudio, so the validation itself can be tested here.

    Without it every call returns ``None`` on a machine without torch, and a negative
    test would pass for the wrong reason.
    """

    import sys
    import types
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _StubMelSpec:
        sample_rate_hz: int
        n_fft: int
        hop_length: int
        n_mels: int
        fmin: float
        fmax: float
        window_seconds: float

    module = types.ModuleType("voice_detector.cnn_dataset")
    module.MelSpec = _StubMelSpec
    monkeypatch.setitem(sys.modules, "voice_detector.cnn_dataset", module)
    return _StubMelSpec


def test_mel_from_model_info_reads_the_settings_with_a_stubbed_melspec(stub_melspec) -> None:
    # The positive control for the table below: with MelSpec importable, a good payload
    # must not be None, so a None there means the validation refused it.
    assert mel_from_model_info({"mel": dict(FAKE_MEL)}) == stub_melspec(**FAKE_MEL)


@pytest.mark.parametrize(
    "mel",
    [
        {**FAKE_MEL, "fmax": 9000.0},  # above Nyquist at 16 kHz
        {**FAKE_MEL, "fmin": 9000.0},  # fmin above fmax
        {**FAKE_MEL, "n_mels": -64},
        {**FAKE_MEL, "hop_length": 0},
        {**FAKE_MEL, "n_fft": 400.5},  # not a whole number
        {**FAKE_MEL, "window_seconds": float("inf")},
        {**FAKE_MEL, "fmax": float("nan")},
        {**FAKE_MEL, "sample_rate_hz": 10**400},  # float() raises OverflowError
        {**FAKE_MEL, "n_mels": None},
        {**FAKE_MEL, "window_seconds": 1e6},  # a window the page could not allocate
        {**FAKE_MEL, "window_seconds": 60.1},
        {**FAKE_MEL, "n_fft": 100_000},  # wider than one 4 s window at 16 kHz
        {**FAKE_MEL, "hop_length": 100_000},
        {**FAKE_MEL, "n_fft": True},  # float(True) is 1.0, which is not a transform size
        {**FAKE_MEL, "n_mels": False},
        {key: value for key, value in FAKE_MEL.items() if key != "fmax"},
    ],
)
def test_the_validation_itself_refuses_bad_settings(mel, stub_melspec) -> None:
    # With MelSpec importable, only the checks in mel_from_model_info can return None.
    assert mel_from_model_info({"mel": mel}) is None


def test_the_page_blames_the_api_when_the_drawing_library_is_there(stub_melspec) -> None:
    # The stub stands in for torchaudio, which this machine does not have: with the
    # library importable, a blank space really does mean the API told us nothing.
    from voice_detector.ui import no_spectrogram_message

    message = no_spectrogram_message()
    # Both halves: settings that never arrived, and settings the bounds refused.
    assert "display settings" in message
    assert "unavailable or unusable" in message


def test_the_page_blames_itself_when_the_drawing_library_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Saying "the model's display settings are unavailable" here would send a reader to
    # the API for a fault that is in this build.
    import sys

    from voice_detector.ui import no_spectrogram_message

    monkeypatch.setitem(sys.modules, "voice_detector.cnn_dataset", None)
    message = no_spectrogram_message()
    assert "this build cannot draw one" in message
    assert "display settings" not in message


def test_mel_from_model_info_raises_on_nothing_a_server_could_send(stub_melspec) -> None:
    # Its docstring promises this, and score_outcome relies on it: a display setting
    # must never cost a clip that was scored.
    for payload in (
        {"mel": {**FAKE_MEL, "sample_rate_hz": 10**400}},
        {"mel": {**FAKE_MEL, "n_fft": "four hundred"}},
        {"mel": {**FAKE_MEL, "fmin": object()}},
        {"mel": {1: 2}},
        {"mel": [FAKE_MEL]},
    ):
        assert mel_from_model_info(payload) is None


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        {"mel": None},
        {"mel": "nonsense"},
        {"mel": {**FAKE_MEL, "n_mels": None}},
        {"mel": {key: value for key, value in FAKE_MEL.items() if key != "fmax"}},
        {"mel": {**FAKE_MEL, "fmax": 9000.0}},  # above Nyquist at 16 kHz
        {"mel": {**FAKE_MEL, "fmin": 9000.0}},  # fmin above fmax
        {"mel": {**FAKE_MEL, "n_mels": -64}},
        {"mel": {**FAKE_MEL, "hop_length": 0}},
        {"mel": {**FAKE_MEL, "window_seconds": float("inf")}},
        {"mel": {**FAKE_MEL, "fmax": float("nan")}},
        {"mel": {**FAKE_MEL, "n_fft": 400.5}},
    ],
)
def test_mel_from_model_info_returns_none_for_anything_it_cannot_trust(info) -> None:
    # No picture is the honest answer; MelSpec's defaults need not be this bundle's.
    assert mel_from_model_info(info) is None


def test_mel_from_model_info_reads_the_published_settings() -> None:
    pytest.importorskip("torchaudio")  # MelSpec lives beside torchaudio
    from voice_detector.cnn_dataset import MelSpec

    assert mel_from_model_info({"mel": dict(FAKE_MEL)}) == MelSpec(**FAKE_MEL)
    assert mel_from_model_info({"mel": {**FAKE_MEL, "fmin": 0.0}}) == MelSpec(
        **{**FAKE_MEL, "fmin": 0.0}
    )


def test_score_outcome_draws_no_spectrogram_when_the_api_publishes_no_mel() -> None:
    # The score still stands; only the picture goes.
    client = _client(FakeScorer(describe_mel=False))
    outcome = score_outcome(lambda _url: client, "", "clip.wav", audio_bytes())

    assert outcome.result is not None and outcome.error is None
    assert outcome.mel is None
    assert outcome.spectrogram is None


def test_score_outcome_keeps_the_score_when_model_info_cannot_be_fetched() -> None:
    import httpx

    client = _client(FakeScorer())

    class _NoModelInfo:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, *args, **kwargs):
            return client.post(*args, **kwargs)

        def get(self, url, **kwargs):
            if url == "/model":
                raise httpx.ReadTimeout("timed out")
            return client.get(url, **kwargs)

    outcome = score_outcome(lambda _url: _NoModelInfo(), "", "clip.wav", audio_bytes())

    assert outcome.result is not None and outcome.error is None
    assert outcome.mel is None and outcome.spectrogram is None


def test_a_hostile_model_payload_does_not_cost_a_scored_clip() -> None:
    # The fetch happens before /predict, so anything it raised would lose a clip the page
    # had already taken out of Streamlit, and /predict would never be called.
    client = _client(FakeScorer())

    class _HostileModelInfo:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, *args, **kwargs):
            return client.post(*args, **kwargs)

        def get(self, url, **kwargs):
            if url == "/model":
                return _FakeResponse({"mel": {**FAKE_MEL, "sample_rate_hz": 10**400}})
            return client.get(url, **kwargs)

    outcome = score_outcome(lambda _url: _HostileModelInfo(), "", "clip.wav", audio_bytes())

    assert outcome.result is not None and outcome.error is None
    assert outcome.mel is None and outcome.spectrogram is None


class _FakeResponse:
    """Just enough of an httpx response for ``fetch_model_info``."""

    status_code = 200

    def __init__(self, payload: object) -> None:
        self._payload = payload

    def json(self) -> object:
        return self._payload


def test_score_outcome_uses_the_apis_mel_not_the_defaults() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    client = _client(FakeScorer(mel={**FAKE_MEL, "n_mels": 40}))

    outcome = score_outcome(lambda _url: client, "", "clip.wav", audio_bytes())

    assert outcome.mel is not None and outcome.mel.n_mels == 40
    assert outcome.spectrogram is not None and outcome.spectrogram.shape[0] == 40


def test_the_figure_labels_the_window_the_model_actually_uses() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from voice_detector.cnn_dataset import MelSpec

    mel = MelSpec(**{**FAKE_MEL, "window_seconds": 3.0})
    figure = spectrogram_figure(display_spectrogram(_wav(2.0), mel), mel)

    assert "3 s window" in figure.axes[0].get_xlabel()
    figure.clear()
