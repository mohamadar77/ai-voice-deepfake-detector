"""The serving API, exercised in-process with a fake scorer and synthetic audio."""

from __future__ import annotations

import io
import json
import logging
import struct
import tempfile
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from conftest import requires_librosa
from fastapi.testclient import TestClient
from serving_fakes import BUNDLE_HASH, FAKE_MEL, FakeScorer, audio_bytes, make_settings
from starlette import formparsers

from voice_detector.preprocessing import AudioConfig, load_waveform
from voice_detector.scoring import DECISION_RULE, SCORE_DIRECTION
from voice_detector.serving.app import create_app
from voice_detector.serving.service import decision_from_label

SCORE_KEYS = {
    "schema_version", "request_id", "score", "score_direction", "threshold", "decision",
    "decision_rule", "n_windows", "duration_seconds", "source_sample_rate_hz", "model_id",
    "model_version", "preprocessing_version", "aggregation_rule", "bundle_hash",
    "processing_ms", "warnings", "notice",
}
FORBIDDEN_KEYS = {"label", "probability", "confidence", "prob", "verdict", "authentic"}


def _client(scorer: FakeScorer | None = None, **sections) -> TestClient:
    return TestClient(create_app(make_settings(**sections), scorer))


def _post(client: TestClient, data: bytes, name: str = "clip.wav"):
    return client.post("/predict", files={"file": (name, data, "audio/wav")})


def test_health_is_alive_without_a_model():
    with _client(None) as client:
        assert client.get("/health").json() == {"status": "alive"}


def test_not_ready_without_a_model_and_predict_is_503():
    with _client(None) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["code"] == "model_not_ready"
        assert client.get("/model").status_code == 503
        assert _post(client, audio_bytes(2.0)).status_code == 503


def test_ready_and_model_info():
    with _client(FakeScorer(threshold=0.25)) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json() == {
            "status": "ready",
            "model_id": "cnn_fake",
            "model_version": "cnn:fake",
            "preprocessing_version": "mel-v1",
        }
        info = client.get("/model").json()
        assert info["threshold"] == 0.25
        assert info["bundle_hash"] == BUNDLE_HASH
        assert info["score_direction"] == SCORE_DIRECTION
        assert info["decision_rule"] == DECISION_RULE
        assert info["notice"].startswith("NOTICE")
        assert info["limitations"] == ["limitation one"]
        assert info["hints_provisional"] is True
        assert info["threshold_basis"]["target_fpr"] == 0.05
        assert "/" not in info["model_id"]  # no filesystem paths


def test_predict_returns_exactly_the_documented_fields():
    with _client(FakeScorer(score=1.5, threshold=0.0)) as client:
        response = _post(client, audio_bytes(2.0))
    assert response.status_code == 200
    body = response.json()
    assert set(body) == SCORE_KEYS
    assert not (FORBIDDEN_KEYS & set(body))
    assert body["decision"] == "flagged_spoof_like"
    assert body["score"] == 1.5 and body["threshold"] == 0.0
    assert body["score_direction"] == SCORE_DIRECTION
    assert body["decision_rule"] == DECISION_RULE
    assert body["duration_seconds"] == 2.0 and body["source_sample_rate_hz"] == 16000
    assert body["bundle_hash"] == BUNDLE_HASH and body["model_id"] == "cnn_fake"
    assert body["notice"].startswith("NOTICE")
    assert response.headers["x-request-id"] == body["request_id"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_decision_boundary_is_float64_and_inclusive():
    score = 0.1234567890123
    above = float(np.nextafter(score, np.inf))
    with _client(FakeScorer(score=score, threshold=score)) as client:
        assert _post(client, audio_bytes(2.0)).json()["decision"] == "flagged_spoof_like"
    with _client(FakeScorer(score=score, threshold=above)) as client:
        assert _post(client, audio_bytes(2.0)).json()["decision"] == "not_flagged"


def test_label_mapping_is_total_and_neutral():
    assert decision_from_label("spoof") == "flagged_spoof_like"
    assert decision_from_label("bonafide") == "not_flagged"
    with pytest.raises(ValueError):
        decision_from_label("authentic")


def test_same_upload_gives_the_same_response_apart_from_request_data():
    data = audio_bytes(3.0, seed=4)
    with _client(FakeScorer()) as client:
        first = _post(client, data).json()
        second = _post(client, data).json()
    for key in ("request_id", "processing_ms"):
        first.pop(key)
        second.pop(key)
    assert first == second


@requires_librosa
def test_the_scorer_receives_the_shared_decoders_waveform():
    data = audio_bytes(2.0, sample_rate=48000, channels=2)
    scorer = FakeScorer()
    with _client(scorer) as client:
        assert _post(client, data).status_code == 200
    expected = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=16000))
    assert np.array_equal(scorer.last_waveform, expected)


def test_short_tail_window_and_clip_warnings():
    # 4.03 s: a 4 s window plus a 0.03 s tail that is its own window (>= n_fft samples).
    with _client(FakeScorer()) as client:
        body = _post(client, audio_bytes(4.03)).json()
    assert body["n_windows"] == 2
    assert "short_tail_window" in [w["code"] for w in body["warnings"]]
    with _client(FakeScorer()) as client:
        long_body = _post(client, audio_bytes(11.0)).json()
    assert "long_clip" in [w["code"] for w in long_body["warnings"]]


def _clipped_wav() -> bytes:
    t = np.arange(32000) / 16000
    data = np.clip(2.0 * np.sin(2 * np.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, data, 16000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def test_clipping_and_low_level_warnings():
    with _client(FakeScorer()) as client:
        clipped = _post(client, _clipped_wav()).json()
        quiet = _post(client, audio_bytes(2.0, amplitude=0.002)).json()
    assert "clipping" in [w["code"] for w in clipped["warnings"]]
    assert "low_level" in [w["code"] for w in quiet["warnings"]]


def test_silent_audio_is_rejected():
    silent = io.BytesIO()
    sf.write(silent, np.zeros(32000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    scorer = FakeScorer()
    with _client(scorer) as client:
        response = _post(client, silent.getvalue())
    assert response.status_code == 422 and response.json()["code"] == "silent_audio"
    assert scorer.calls == 0


def test_short_clip_is_rejected_with_a_fixed_message():
    with _client(FakeScorer()) as client:
        response = _post(client, audio_bytes(0.5))
    assert response.status_code == 422
    assert response.json()["code"] == "duration_out_of_range"


def _wav_with_format_tag(tag: int) -> bytes:
    fmt = struct.pack("<HHIIHH", tag, 1, 16000, 32000, 2, 16)
    data = b"\x00" * 4000
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data))
    body = b"WAVE" + chunks + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_unsupported_and_undecodable_uploads():
    flac = audio_bytes(4.0, fmt="FLAC", subtype="PCM_16")
    with _client(FakeScorer()) as client:
        aiff = _post(client, audio_bytes(2.0, fmt="AIFF"), "x.aiff")
        junk = _post(client, b"not audio", "x.wav")
        mp3_in_wav = _post(client, _wav_with_format_tag(0x0055), "x.wav")
        cut_flac = _post(client, flac[: len(flac) // 2], "x.flac")
        no_fmt = _post(client, b"RIFF\x04\x00\x00\x00WAVE", "x.wav")
        empty = _post(client, b"", "x.wav")
    # Anything that is not WAV or FLAC, or a compressed WAV encoding: 415.
    for response in (aiff, junk, mp3_in_wav):
        assert response.status_code == 415 and response.json()["code"] == "unsupported_format"
    # A WAV or FLAC that cannot be read: 400.
    for response in (cut_flac, no_fmt):
        assert response.status_code == 400 and response.json()["code"] == "undecodable_audio"
    assert empty.status_code == 422 and empty.json()["code"] == "empty_audio"


def test_request_shape_is_enforced():
    with _client(FakeScorer()) as client:
        two = client.post(
            "/predict",
            files=[("file", ("a.wav", audio_bytes(2.0))), ("file", ("b.wav", audio_bytes(2.0)))],
        )
        extra = client.post(
            "/predict", files={"file": ("a.wav", audio_bytes(2.0))}, data={"note": "hi"}
        )
        none = client.post("/predict", data={"x": "y"})
        wrong_name = client.post("/predict", files={"audio": ("a.wav", audio_bytes(2.0))})
    for response in (two, extra, none, wrong_name):
        assert response.status_code == 400
        assert response.json()["code"] == "invalid_request"


def test_oversize_upload_is_rejected_before_scoring():
    scorer = FakeScorer()
    with _client(scorer, input={"max_upload_bytes": 5000, "multipart_overhead_bytes": 1000}) as c:
        response = _post(c, audio_bytes(2.0))  # ~64 kB
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"
    assert scorer.calls == 0


def test_a_non_finite_score_is_unscorable_not_a_500():
    with _client(FakeScorer(score=float("nan"))) as client:
        response = _post(client, audio_bytes(2.0))
    assert response.status_code == 422 and response.json()["code"] == "unscorable_audio"


def test_scorer_errors_become_a_generic_500_without_the_message(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.DEBUG)
    scorer = FakeScorer(raises=RuntimeError("SECRETMARK-from-exception"))
    with _client(scorer) as client:
        response = _post(client, audio_bytes(2.0))
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "SECRETMARK" not in response.text
    assert "SECRETMARK" not in caplog.text
    assert "RuntimeError" in caplog.text  # the class name is allowed


def test_a_busy_service_answers_503_and_recovers():
    gate = threading.Event()
    scorer = FakeScorer(gate=gate)
    results: list[int] = []
    with _client(scorer, runtime={"queue_timeout_seconds": 0.2}) as client:

        def slow() -> None:
            results.append(_post(client, audio_bytes(2.0)).status_code)

        worker = threading.Thread(target=slow)
        worker.start()
        deadline = time.monotonic() + 3.0
        while scorer.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        busy = _post(client, audio_bytes(2.0))
        gate.set()
        worker.join(timeout=5.0)
        after = _post(client, audio_bytes(2.0))
    assert busy.status_code == 503 and busy.json()["code"] == "server_busy"
    assert results == [200] and after.status_code == 200


def test_unlisted_host_header_is_refused():
    with _client(FakeScorer()) as client:
        response = client.get("/health", headers={"Host": "evil.example"})
    assert response.status_code == 400


def test_no_cors_headers_are_sent():
    with _client(FakeScorer()) as client:
        response = client.options(
            "/predict",
            headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
        )
    assert "access-control-allow-origin" not in response.headers


def test_failed_warmup_keeps_the_service_not_ready():
    scorer = FakeScorer(raises=RuntimeError("boom"))
    settings = make_settings(runtime={"warmup": {
        "enabled": True, "seed": 1, "seconds": [1.0], "resample_from_hz": 16000}})
    with TestClient(create_app(settings, scorer)) as client:
        assert client.get("/ready").status_code == 503


def test_successful_warmup_marks_ready():
    settings = make_settings(runtime={"warmup": {
        "enabled": True, "seed": 1, "seconds": [1.0, 2.0], "resample_from_hz": 16000}})
    scorer = FakeScorer()
    with TestClient(create_app(settings, scorer)) as client:
        assert client.get("/ready").status_code == 200
    assert scorer.calls == 2


def test_validation_errors_do_not_echo_input():
    with _client(FakeScorer()) as client:
        response = client.get("/health", params={"x": "SECRETMARK"})
        bad = client.post("/predict", content=b"SECRETMARK", headers={"content-type": "text/plain"})
    assert response.status_code == 200
    assert "SECRETMARK" not in bad.text


def test_upload_content_and_filename_never_reach_the_logs(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    marker_name = "SECRETMARK-speaker-name.wav"
    with _client(FakeScorer()) as client:
        _post(client, audio_bytes(2.0), marker_name)
        _post(client, b"SECRETMARK" * 100, marker_name)
    assert "SECRETMARK" not in caplog.text
    assert "speaker-name" not in caplog.text


class _RecordingSpool(tempfile.SpooledTemporaryFile):
    instances: list[_RecordingSpool] = []

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        type(self).instances.append(self)


def test_every_upload_spool_is_closed_on_success_and_failure(monkeypatch: pytest.MonkeyPatch):
    _RecordingSpool.instances = []
    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", _RecordingSpool)
    with _client(FakeScorer()) as client:
        assert _post(client, audio_bytes(2.0)).status_code == 200
        assert _post(client, b"garbage").status_code == 415
        assert _post(client, audio_bytes(0.5)).status_code == 422
        # Over Starlette's 1 MiB spool limit, so these pass through a temporary file.
        assert _post(client, audio_bytes(30.0, subtype="FLOAT")).status_code == 200
        assert _post(client, audio_bytes(40.0)).status_code == 422
    with _client(FakeScorer(raises=RuntimeError("boom"))) as client:
        assert _post(client, audio_bytes(30.0, subtype="FLOAT")).status_code == 500
    assert _RecordingSpool.instances, "the multipart parser did not use the patched spool"
    assert sum(spool._rolled for spool in _RecordingSpool.instances) == 3
    assert all(spool.closed for spool in _RecordingSpool.instances)


@pytest.mark.parametrize("charset", ["undefined", "punycode"])
def test_an_unusable_multipart_charset_is_a_typed_400(charset: str):
    body = (
        b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n" + audio_bytes(2.0) + b"\r\n--b--\r\n"
    )
    content_type = f"multipart/form-data; boundary=b; charset={charset}"
    with _client(FakeScorer()) as client:
        response = client.post("/predict", content=body, headers={"content-type": content_type})
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_request"


def test_responses_are_valid_json_without_nan():
    with _client(FakeScorer()) as client:
        text = _post(client, audio_bytes(2.0)).text
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite constant {c}"))


# --- /model publishes the deployed bundle's Mel settings (#137) -------------


def test_model_info_publishes_the_bundles_mel_settings_under_schema_v2():
    # So a client (the UI) can draw what the model saw instead of guessing. A field
    # added under extra="forbid" is a contract change, hence the version bump.
    with _client(FakeScorer()) as client:
        info = client.get("/model").json()

    assert info["schema_version"] == "model-info-v2"
    assert info["mel"] == FAKE_MEL
    assert set(info["mel"]) == {
        "sample_rate_hz",
        "n_fft",
        "hop_length",
        "n_mels",
        "fmin",
        "fmax",
        "window_seconds",
    }


def test_model_info_carries_no_mel_for_a_family_without_one():
    # null, not an absent key: "this family has no Mel front end" is not "an old server".
    with _client(FakeScorer(describe_mel=False)) as client:
        payload = client.get("/model").json()

    assert payload["mel"] is None
    assert "mel" in payload


def test_model_info_never_publishes_normalization_statistics_or_paths():
    # The mel block is an allowlist: nothing model-internal and nothing from disk.
    with _client(FakeScorer()) as client:
        payload = client.get("/model").json()

    assert not {"mean", "std", "checkpoint", "state_dict", "path"} & set(payload["mel"])
    for forbidden in ("state_dict", ".pt", "artifacts/", "/private/"):
        assert forbidden not in client.get("/model").text


def test_the_published_settings_cannot_ask_a_client_for_an_impossible_window():
    # sample_rate_hz * window_seconds is what a client allocates to pad one window, so
    # two individually legal-looking values must not multiply into 10**13 samples.
    from voice_detector.serving.service import ModelDescriptionError, ScoringService

    hostile = {**FAKE_MEL, "sample_rate_hz": 10_000_000, "window_seconds": 1e6}
    with pytest.raises(ModelDescriptionError):
        ScoringService(FakeScorer(mel=hostile), make_settings())


def test_the_deployed_bundles_own_settings_are_still_accepted():
    # The bounds above must not exclude what is actually deployed: configs/cnn_study.yaml.
    from voice_detector.serving.schema import MelInfo

    deployed = MelInfo(
        sample_rate_hz=16000,
        n_fft=400,
        hop_length=160,
        n_mels=64,
        fmin=20.0,
        fmax=8000.0,
        window_seconds=4.0,
    )
    assert (deployed.n_fft, deployed.fmax) == (400, 8000.0)


def test_a_bundle_whose_description_is_not_a_mapping_of_settings_is_refused():
    # Its own exception type, so an operator is sent to the description, not the hashes.
    from voice_detector.serving.service import ModelDescriptionError, ScoringService

    for mel in ("nonsense", [FAKE_MEL], 7, {1: 2}, {}):
        with pytest.raises(ModelDescriptionError):
            ScoringService(FakeScorer(mel=mel), make_settings())


def test_an_unverified_bundle_is_not_reported_as_a_description_problem():
    # The hash guard predates #137 and keeps its own behaviour: it is the bundle that is
    # wrong, not what the bundle says about itself.
    from voice_detector.serving.service import ModelDescriptionError, ScoringService

    scorer = FakeScorer()
    scorer.bundle_hash = None

    with pytest.raises(ValueError) as refusal:
        ScoringService(scorer, make_settings())
    assert not isinstance(refusal.value, ModelDescriptionError)
    assert "hash-verified" in str(refusal.value)


def test_a_bundle_with_impossible_mel_settings_cannot_build_a_service():
    # Fails when the service is built, not per request: /model and /ready must never
    # answer 500 because of what a bundle published about itself.
    from voice_detector.serving.service import ScoringService

    broken = (
        {**FAKE_MEL, "fmax": 10.0},  # below fmin
        {**FAKE_MEL, "fmax": 9000.0},  # above Nyquist at 16 kHz
        {**FAKE_MEL, "n_mels": 0},
        {**FAKE_MEL, "window_seconds": float("nan")},
        {**FAKE_MEL, "sample_rate_hz": 10**400},  # dividing this would overflow
        {**FAKE_MEL, "fmin": None},
        {**FAKE_MEL, "window_seconds": 1e6},  # a window no client could allocate
        {**FAKE_MEL, "window_seconds": 60.1},  # just over the cap
        {**FAKE_MEL, "n_fft": 100_000},  # wider than one 4 s window at 16 kHz
        {**FAKE_MEL, "hop_length": 100_000},
        {**FAKE_MEL, "n_fft": True},  # a bool is not a transform size
        {**FAKE_MEL, "n_mels": False},
    )
    from voice_detector.serving.service import ModelDescriptionError

    for mel in broken:
        with pytest.raises(ModelDescriptionError):
            ScoringService(FakeScorer(mel=mel), make_settings())


def test_a_mel_at_exactly_nyquist_is_accepted():
    # The deployed bundle is 8000 Hz at 16 kHz; the bound is inclusive.
    from voice_detector.serving.service import ScoringService

    service = ScoringService(FakeScorer(mel={**FAKE_MEL, "fmax": 8000.0}), make_settings())
    assert service.model_info().mel is not None


def test_ready_does_not_depend_on_the_whole_model_payload():
    # /ready is a readiness probe: a problem in the heavier payload must not turn it
    # into a 500, and its body is unchanged.
    with _client(FakeScorer()) as client:
        app = client.app

        def _broken() -> None:
            raise RuntimeError("model_info must not be called by /ready")

        app.state.service.model_info = _broken
        ready = client.get("/ready")

    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "model_id": "cnn_fake",
        "model_version": "cnn:fake",
        "preprocessing_version": "mel-v1",
    }
