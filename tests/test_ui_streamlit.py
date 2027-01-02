"""The Streamlit page itself, run with Streamlit's AppTest (issue #89).

The page talks to the real serving app with a fake scorer through the FastAPI
``TestClient``, so no server, model or dataset is needed. The main checks: once a clip
has been taken for scoring, Streamlit's upload store and widget state hold no copy of
it, and the page that shows the result is ready for the next clip.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

pytest.importorskip("streamlit")

from serving_fakes import audio_bytes  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from voice_detector.ui import CLIP_PAGE_KEY, ClipOutcome, ClipPage, api_client  # noqa: E402


def _page(mode):
    """The AppTest script: the real page against the in-process API.

    ``mode`` picks an API failure, or something the user does while the clip is being
    scored. AppTest runs one page at a time, so what Streamlit does to the scoring run
    when the user interacts (store the file, ask the run to stop) is done from here.
    """

    import httpx
    import streamlit as st
    from fastapi.testclient import TestClient
    from serving_fakes import FakeScorer, make_settings
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    from streamlit.runtime.uploaded_file_manager import UploadedFileRec

    from voice_detector import ui
    from voice_detector.serving.app import create_app

    ctx = get_script_run_ctx()

    class Client(TestClient):
        def get(self, url, **kwargs):
            scored = st.session_state[ui.CLIP_PAGE_KEY].generation
            if url == "/ready" and mode == "ready_down" and scored:
                raise httpx.ReadTimeout("timed out")
            if url == "/model" and mode == "model_down":
                raise httpx.ReadTimeout("timed out")
            return super().get(url, **kwargs)

        def post(self, url, **kwargs):
            run = get_script_run_ctx()
            st.session_state["probe_stored_while_scoring"] = len(
                run.uploaded_file_mgr.file_storage.get(run.session_id, {})
            )
            page = st.session_state[ui.CLIP_PAGE_KEY]
            st.session_state["probe_other_runs_wait"] = page.scoring.locked()
            st.session_state["probe_posts"] = st.session_state.get("probe_posts", 0) + 1
            if mode == "api_down":
                raise httpx.ConnectError("refused")
            if mode in ("clip_dropped_while_scoring", "unexpected_error"):
                late = UploadedFileRec("late", "late.wav", "audio/wav", b"RIFF" * 100)
                run.uploaded_file_mgr.add_file(run.session_id, late)
            if mode == "unexpected_error":
                st.session_state["probe_manager"] = (run.uploaded_file_mgr, run.session_id)
                raise ValueError("unexpected")
            response = super().post(url, **kwargs)
            if mode == "stopped_while_scoring":
                run.script_requests.request_stop()
            return response

    def factory(url):
        if mode == "fails":
            scorer = FakeScorer(raises=RuntimeError("boom"))
        elif mode == "no_mel":
            scorer = FakeScorer(describe_mel=False)  # a family with no Mel front end
        else:
            scorer = FakeScorer()
        return Client(create_app(make_settings(), scorer, warmup=False))

    ui.render("http://testserver", client_factory=factory)

    page = st.session_state[ui.CLIP_PAGE_KEY]
    if mode == "second_click" and page.generation:
        # The callback of a second click: the first one already took the clip.
        ui.score_upload(page, factory, "http://testserver")

    stored = ctx.uploaded_file_mgr.file_storage.get(ctx.session_id, {})
    st.session_state["probe_stored_files"] = len(stored)
    st.session_state["probe_widget_keys"] = sorted(
        key for key in st.session_state if str(key).startswith("clip_upload_")
    )


def _upload(at: AppTest, name: str = "clip.wav", seconds: float = 2.0) -> None:
    at.file_uploader[0].set_value((name, audio_bytes(seconds), "audio/wav"))
    at.run()
    assert not at.exception
    assert at.session_state["probe_stored_files"] == 1  # uploaded, not yet scored
    assert [button.label for button in at.button] == ["Score clip"]


def _score(at: AppTest) -> None:
    at.button[0].click()
    at.run()
    assert not at.exception


def _score_once(mode: str) -> AppTest:
    at = AppTest.from_function(_page, args=(mode,), default_timeout=120)
    at.run()
    assert not at.exception
    _upload(at)
    _score(at)
    return at


def _texts(elements: Any) -> str:
    return "\n".join(str(element.value) for element in elements)


@pytest.mark.parametrize(
    "mode", ["scored", "fails", "api_down", "model_down", "clip_dropped_while_scoring"]
)
def test_the_page_keeps_no_copy_of_a_clip_once_it_is_being_scored(mode: str):
    at = _score_once(mode)
    assert at.session_state["probe_stored_while_scoring"] == 0
    assert at.session_state["probe_stored_files"] == 0
    assert at.session_state["probe_widget_keys"] == ["clip_upload_1"]
    assert at.file_uploader[0].value is None
    assert at.session_state[CLIP_PAGE_KEY].generation == 1


@pytest.mark.parametrize("mode", ["scored", "fails"])
def test_the_page_showing_a_result_accepts_the_next_clip(mode: str):
    at = _score_once(mode)
    # The uploader on screen is already the new one, and nothing is left to score.
    assert at.file_uploader[0].key == "clip_upload_1"
    assert not at.button
    assert "Clip: clip.wav" in _texts(at.text)

    _upload(at, "next.wav", seconds=3.0)
    assert not at.metric and not at.error  # the old result is not shown beside a new clip
    _score(at)
    assert at.file_uploader[0].key == "clip_upload_2"
    assert "Clip: next.wav" in _texts(at.text)
    assert bool(at.metric) == (mode == "scored")
    assert at.session_state["probe_stored_files"] == 0


# A second click (or a dropped file) while a clip is scored makes Streamlit stop that
# page run and start another one at the same time. The next three tests cover the parts.


def test_a_page_run_stopped_while_scoring_keeps_the_result_for_the_next_run():
    at = _score_once("stopped_while_scoring")
    assert not at.metric  # the stopped run drew nothing
    at.run()
    assert not at.exception
    assert at.metric[0].value == "Flagged: spoof-like score"


def test_the_callback_holds_the_lock_only_while_scoring():
    at = _score_once("scored")
    assert at.session_state["probe_other_runs_wait"] is True
    assert not at.session_state[CLIP_PAGE_KEY].scoring.locked()


def test_a_page_run_started_while_scoring_waits_and_shows_the_result():
    page = ClipPage(generation=1)
    at = AppTest.from_function(_page, args=("scored",), default_timeout=120)
    at.session_state[CLIP_PAGE_KEY] = page

    def finish_scoring() -> None:
        page.outcome = ClipOutcome("clip.wav", error="the outcome of the other run")
        page.scoring.release()

    page.scoring.acquire()
    timer = threading.Timer(1.0, finish_scoring)
    page.scoring.release()
    at.run()  # the cold imports happen here, not while the timer runs
    page.scoring.acquire()
    timer.start()
    at.run()
    timer.join()
    assert not at.exception
    assert "the outcome of the other run" in _texts(at.error)


@pytest.mark.parametrize("mode", ["scored", "fails"])
def test_a_later_page_run_still_shows_the_outcome(mode: str):
    # A second click already on its way starts another run after the outcome was drawn.
    at = _score_once(mode)
    at.run()
    assert not at.exception
    assert "Clip: clip.wav" in _texts(at.text)
    assert bool(at.metric) == (mode == "scored")
    assert bool(at.error) == (mode == "fails")


def test_a_second_click_does_not_score_again():
    at = _score_once("second_click")
    assert at.session_state["probe_posts"] == 1
    assert at.session_state[CLIP_PAGE_KEY].generation == 1
    assert at.metric  # the first click's result is still there


def test_the_outcome_is_shown_when_the_api_stops_answering_after_scoring():
    at = _score_once("ready_down")
    assert "Cannot reach the scoring API" in _texts(at.error)
    assert "Clip: clip.wav" in _texts(at.text)
    assert at.metric


def test_an_unexpected_error_while_scoring_leaves_no_copy_of_the_clips():
    at = AppTest.from_function(_page, args=("unexpected_error",), default_timeout=120)
    at.run()
    _upload(at)
    at.button[0].click()
    at.run()
    assert at.exception
    manager, session_id = at.session_state["probe_manager"]
    assert not manager.file_storage.get(session_id)
    assert not at.session_state[CLIP_PAGE_KEY].scoring.locked()


def test_the_api_client_ignores_proxy_settings(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    with api_client("http://127.0.0.1:8000") as client:
        assert not client.trust_env


def test_an_outcome_left_by_an_interrupted_page_is_not_shown_with_a_new_clip():
    at = AppTest.from_function(_page, args=("scored",), default_timeout=120)
    at.run()
    at.session_state[CLIP_PAGE_KEY].outcome = ClipOutcome("old.wav", error="old")
    _upload(at)
    assert not at.error
    # Nor later, if the new clip is taken off the page without being scored.
    assert at.session_state[CLIP_PAGE_KEY].outcome is None


def test_a_scored_clip_shows_the_decision_and_the_notice():
    at = _score_once("scored")
    assert at.metric[0].value == "Flagged: spoof-like score"
    assert "NOTICE" in _texts(at.caption)
    assert "Upload it again" in _texts(at.caption)


@pytest.mark.parametrize(
    ("mode", "message"),
    [("fails", "Scoring failed."), ("api_down", "the scoring API did not answer")],
)
def test_an_api_error_is_shown_with_the_upload_again_hint(mode: str, message: str):
    at = _score_once(mode)
    assert message in _texts(at.error)
    assert "Upload it again" in _texts(at.caption)


def test_a_model_endpoint_failure_after_scoring_is_shown_not_raised():
    at = _score_once("model_down")
    assert at.metric  # the score is still shown
    assert "limitations could not be loaded" in _texts(at.info)


def test_a_clip_is_scored_and_said_to_have_no_picture_when_the_model_publishes_no_mel():
    # #137: the page never falls back to MelSpec's defaults; it says so and keeps the score.
    at = _score_once("no_mel")
    assert at.metric[0].value == "Flagged: spoof-like score"
    # The exact sentence depends on whether this machine can import the drawing library,
    # so pin the page to the helper that decides it rather than to one environment.
    from voice_detector.ui import no_spectrogram_message

    assert no_spectrogram_message() in _texts(at.info)
    assert "No spectrogram:" in _texts(at.info)
    # It is the settings that are missing, not a picture that failed to draw.
    assert "could not be drawn" not in _texts(at.info)
