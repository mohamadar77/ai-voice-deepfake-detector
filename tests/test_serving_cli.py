"""The serving entry point: what it hands to uvicorn (issue #89).

No model is loaded: ``build_scorer`` is replaced with the fake scorer and
``uvicorn.run`` with a recorder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
import uvicorn
import yaml
from serving_fakes import _BASE_SETTINGS, FAKE_MEL, FakeScorer

from voice_detector.serving import cli

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def _restore_logging():
    names = ("voice_detector.serving", "uvicorn", "uvicorn.error", "python_multipart")
    saved = {
        name: (
            logging.getLogger(name).handlers[:],
            logging.getLogger(name).level,
            logging.getLogger(name).propagate,
        )
        for name in names
    }
    yield
    for name, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(name)
        logger.handlers, logger.level, logger.propagate = handlers, level, propagate


@pytest.mark.usefixtures("_restore_logging")
def test_serve_disables_websockets_and_access_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    serving_yaml = tmp_path / "serving.yaml"
    serving_yaml.write_text(yaml.safe_dump(_BASE_SETTINGS), encoding="utf-8")
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr(cli, "build_scorer", lambda settings, root: FakeScorer())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))

    status = cli.run_serve(
        config_path=REPO / "configs" / "default.yaml", serving_config_path=serving_yaml
    )

    assert status == 0
    (kwargs,) = calls
    # uvicorn's WebSocket handler logs the client address, path and query.
    assert kwargs["ws"] == "none"
    assert kwargs["access_log"] is False
    assert kwargs["log_config"] is None
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["limit_concurrency"] == _BASE_SETTINGS["server"]["limit_concurrency"]
    # #143: the protocol that closes connections which never finish their headers.
    from voice_detector.serving.http_deadline import HeaderDeadlineProtocol

    assert kwargs["http"] is HeaderDeadlineProtocol
    assert kwargs["timeout_keep_alive"] == _BASE_SETTINGS["server"]["timeout_keep_alive_seconds"]


@pytest.mark.usefixtures("_restore_logging")
def test_serve_check_loads_the_header_deadline_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # --check stops before uvicorn starts; it must still prove the protocol loads.
    import sys

    serving_yaml = tmp_path / "serving.yaml"
    serving_yaml.write_text(yaml.safe_dump(_BASE_SETTINGS), encoding="utf-8")
    monkeypatch.setattr(cli, "build_scorer", lambda settings, root: FakeScorer())
    monkeypatch.delitem(sys.modules, "voice_detector.serving.http_deadline", raising=False)

    status = cli.run_serve(
        config_path=REPO / "configs" / "default.yaml",
        serving_config_path=serving_yaml,
        check=True,
    )

    assert status == 0
    assert "voice_detector.serving.http_deadline" in sys.modules


# --- the audio-path guards (#137) ------------------------------------------


def _stereo_config(tmp_path: Path) -> Path:
    source = (REPO / "configs" / "default.yaml").read_text(encoding="utf-8")
    path = tmp_path / "stereo.yaml"
    path.write_text(source.replace("mono: true", "mono: false"), encoding="utf-8")
    return path


@pytest.mark.usefixtures("_restore_logging")
def test_serve_refuses_a_config_that_asks_for_anything_but_mono_before_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # R1: refused with a clear error, before any bundle is loaded or audio is read --
    # and as this service's own JSON refusal, never as a traceback.
    serving_yaml = tmp_path / "serving.yaml"
    serving_yaml.write_text(yaml.safe_dump(_BASE_SETTINGS), encoding="utf-8")

    def _never(settings: Any, root: Any) -> Any:
        raise AssertionError("the bundle must not be loaded after a refused config")

    monkeypatch.setattr(cli, "build_scorer", _never)

    status = cli.run_serve(
        config_path=_stereo_config(tmp_path),
        serving_config_path=serving_yaml,
        check=True,
    )

    assert status == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    assert payload["reason"] == "config_invalid"
    assert "audio.mono" in payload["detail"]


@pytest.mark.usefixtures("_restore_logging")
def test_serve_refuses_a_bundle_whose_published_mel_settings_do_not_validate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # The bundle loaded and its hash and threshold matched; what it publishes about its
    # Mel front end cannot describe a spectrogram. Refuse at startup under its own
    # reason, so no constructed service can answer 500 on /model or /ready.
    serving_yaml = tmp_path / "serving.yaml"
    serving_yaml.write_text(yaml.safe_dump(_BASE_SETTINGS), encoding="utf-8")
    broken = FakeScorer(mel={**FAKE_MEL, "fmax": 20.0})  # fmax below fmin
    monkeypatch.setattr(cli, "build_scorer", lambda settings, root: broken)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: pytest.fail("must not serve"))

    status = cli.run_serve(
        config_path=REPO / "configs" / "default.yaml", serving_config_path=serving_yaml
    )

    assert status == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["reason"] == "model_description_invalid"
