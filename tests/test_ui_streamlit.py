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

from voice_detector.ui import CLIP_PAGE_KEY, ClipOutcome, ClipPage  # noqa: E402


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
            if mode == "api_down":
                raise httpx.ConnectError("refused")
            if mode == "clip_dropped_while_scoring":
                late = UploadedFileRec("late", "late.wav", "audio/wav", b"RIFF" * 100)
                run.uploaded_file_mgr.add_file(run.session_id, late)
            response = super().post(url, **kwargs)
            if mode == "stopped_while_scoring":
                run.script_requests.request_stop()
            return response

    def factory(url):
        scorer = FakeScorer(raises=RuntimeError("boom")) if mode == "fails" else FakeScorer()
        return Client(create_app(make_settings(), scorer, warmup=False))

    ui.render("http://testserver", client_factory=factory)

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
    assert at.session_state[CLIP_PAGE_KEY] == ClipPage(generation=1)  # outcome dropped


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
    assert at.session_state[CLIP_PAGE_KEY] == ClipPage(generation=1)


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
    timer.start()
    at.run()
    timer.join()
    assert not at.exception
    assert "the outcome of the other run" in _texts(at.error)
    assert page.outcome is None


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
