"""Streamlit upload UI that calls the FastAPI scorer over HTTP.

The UI never loads a model: it uploads the clip to the API's ``/predict`` and
renders the typed response. The HTTP logic lives in small functions that take
any httpx-style client (a real ``httpx.Client`` at runtime, the FastAPI
``TestClient`` in tests), so it is testable in-process against the ASGI app
without a running server. Streamlit itself is imported lazily inside
:func:`render`, keeping these functions importable in a headless test.

Uploaded audio: scoring runs in the button's callback (:func:`score_upload`), which
first takes the clip out of Streamlit's upload store and widget state. The page that
follows shows a new, empty uploader next to the result. The last clip's name, result
and spectrogram values stay in the browser session until another clip is chosen.

Streamlit 1.65 keeps the session of a closed tab for 120 s
(``server.disconnectedSessionTTL``) and drops it only when it next tidies its stored
sessions, for example when another tab closes. Until then, a clip that was uploaded but
never scored stays in the UI process's memory.
"""

from __future__ import annotations

import io
import math
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from voice_detector.cnn_dataset import MelSpec
    from voice_detector.preprocessing import AudioConfig

DEFAULT_API_URL = os.environ.get("VOICE_DETECTOR_API_URL", "http://127.0.0.1:8000")
_CONTENT_TYPES = {".wav": "audio/wav", ".flac": "audio/flac"}
CLIP_PAGE_KEY = "clip_page"
_INVALID_RESPONSE = "The scoring API returned an invalid response."
# The fields of a score response the page lists under the decision.
_DETAIL_FIELDS = (
    "score",
    "score_direction",
    "threshold",
    "decision_rule",
    "n_windows",
    "duration_seconds",
    "processing_ms",
    "model_id",
    "model_version",
    "preprocessing_version",
    "request_id",
)
_RESPONSE_FIELDS = frozenset({"decision", "notice", "warnings", *_DETAIL_FIELDS})


class HttpClient(Protocol):
    """The subset of the httpx client interface the UI relies on."""

    def get(self, url: str, **kwargs: Any) -> Any: ...
    def post(self, url: str, **kwargs: Any) -> Any: ...


class ApiError(RuntimeError):
    """Raised when the API returns a non-success status for a scoring request."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"API returned {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class Readiness:
    ready: bool
    detail: str
    model_version: str | None = None
    preprocessing_version: str | None = None
    model_id: str | None = None


def content_type_for(filename: str) -> str:
    """Return the audio MIME type for a filename, defaulting to octet-stream."""

    for suffix, mime in _CONTENT_TYPES.items():
        if filename.lower().endswith(suffix):
            return mime
    return "application/octet-stream"


def check_ready(client: HttpClient) -> Readiness:
    """Query ``/ready`` and report whether a scorer bundle is loaded."""

    response = client.get("/ready")
    if response.status_code == 200:
        try:
            body = response.json()
        except ValueError:
            return Readiness(ready=False, detail=_INVALID_RESPONSE)
        if not isinstance(body, dict):
            return Readiness(ready=False, detail=_INVALID_RESPONSE)
        return Readiness(
            ready=True,
            detail="A model bundle is loaded.",
            model_version=body.get("model_version"),
            preprocessing_version=body.get("preprocessing_version"),
            model_id=body.get("model_id"),
        )
    detail = _detail(response, default="service not ready")
    return Readiness(ready=False, detail=detail)


def score_clip(client: HttpClient, filename: str, data: bytes) -> dict[str, Any]:
    """POST one clip to ``/predict`` and return the parsed response.

    Raises :class:`ApiError` with the status and server detail on any
    non-200 response, so the caller can show a clear message.
    """

    response = client.post(
        "/predict",
        files={"file": (filename, data, content_type_for(filename))},
    )
    if response.status_code != 200:
        raise ApiError(response.status_code, _detail(response, default="request failed"))
    try:
        payload = response.json()
    except ValueError:
        raise ApiError(response.status_code, _INVALID_RESPONSE) from None
    if not isinstance(payload, dict) or not payload.keys() >= _RESPONSE_FIELDS:
        raise ApiError(response.status_code, _INVALID_RESPONSE)
    return payload


def fetch_model_info(client: HttpClient) -> dict[str, Any] | None:
    """Fetch ``/model`` (limitations, threshold basis, Mel settings); ``None`` if unavailable."""

    response = client.get("/model")
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


_MAX_WINDOW_SECONDS = 60.0  # as serving.schema.MelInfo caps it
_MEL_KEYS = (
    "sample_rate_hz",
    "n_fft",
    "hop_length",
    "n_mels",
    "fmin",
    "fmax",
    "window_seconds",
)


def no_spectrogram_message() -> str:
    """Why this page is drawing no spectrogram.

    Two different failures reach the same blank space, and saying "the settings are
    unavailable" when it is the drawing library that is missing sends a reader to the
    API for a fault that is in this build (#137).
    """

    try:
        import voice_detector.cnn_dataset  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means no picture either way
        return "No spectrogram: this build cannot draw one, so the picture is unavailable."
    # "or unusable": the settings may have arrived and been refused by the bounds above,
    # which is not the same as the API never publishing them.
    return "No spectrogram: the model's display settings are unavailable or unusable."


def mel_from_model_info(info: Mapping[str, Any] | None) -> MelSpec | None:
    """The deployed model's log-Mel settings from a ``/model`` payload, or ``None``.

    ``None`` whenever the API cannot tell us what the model saw: no payload, a family
    with no Mel front end (``mel: null``), an older server without the field, or values
    that cannot describe a spectrogram. The page then draws no picture rather than one
    with :class:`MelSpec`'s defaults, which need not be this bundle's (#137).

    The service validates the same invariants before it serves them
    (``serving.schema.MelInfo``); they are repeated here because this client cannot
    assume the API it is talking to is of its own generation.

    This never raises: a clip that was scored keeps its score even where the settings
    cannot be read or :class:`MelSpec` cannot be imported at all.
    """

    if info is None:
        return None
    mel = info.get("mel")
    if not isinstance(mel, Mapping) or any(key not in mel for key in _MEL_KEYS):
        return None
    # Before float(): ``float(True)`` is 1.0, and a published setting must be the number
    # it looks like. MelInfo refuses a bool with ``strict``; this is that check here.
    if any(isinstance(mel[key], bool) for key in _MEL_KEYS):
        return None
    try:
        values = {key: float(mel[key]) for key in _MEL_KEYS}
    except (TypeError, ValueError, OverflowError):
        # OverflowError too: ``float()`` raises it for an integer too large to convert,
        # and this function must not raise on any payload a server could send.
        return None
    if not all(math.isfinite(value) for value in values.values()):
        return None
    positive = set(_MEL_KEYS) - {"fmin"}  # fmin may be 0 Hz, as MelInfo allows
    if not all(values[key] > 0.0 for key in positive) or values["fmin"] < 0.0:
        return None
    if values["fmin"] >= values["fmax"]:
        return None
    if values["fmax"] > values["sample_rate_hz"] / 2:
        return None
    if values["window_seconds"] > _MAX_WINDOW_SECONDS:
        return None
    # A transform cannot be wider than the window it runs on, and without this the
    # padding below would allocate sample_rate_hz * window_seconds samples for a
    # spectrogram of nothing: a hostile pair of legal-looking values turning into a
    # MemoryError instead of an empty picture. MelInfo refuses the same pair.
    window_samples = values["sample_rate_hz"] * values["window_seconds"]
    if values["n_fft"] > window_samples or values["hop_length"] > window_samples:
        return None
    # Whole numbers only, read from the converted values: re-reading the payload here
    # could raise, and this function promises never to.
    whole = ("sample_rate_hz", "n_fft", "hop_length", "n_mels")
    if any(values[key] != int(values[key]) for key in whole):
        return None

    try:
        # MelSpec lives beside torchaudio; where that cannot be imported the page can
        # draw no spectrogram anyway, so "no settings" is the honest answer.
        from voice_detector.cnn_dataset import MelSpec as _MelSpec

        return _MelSpec(
            sample_rate_hz=int(values["sample_rate_hz"]),
            n_fft=int(values["n_fft"]),
            hop_length=int(values["hop_length"]),
            n_mels=int(values["n_mels"]),
            fmin=values["fmin"],
            fmax=values["fmax"],
            window_seconds=values["window_seconds"],
        )
    except Exception:  # noqa: BLE001 - the score stands even if the picture cannot
        return None


@dataclass(frozen=True)
class ClipOutcome:
    """What the page shows about one clip: an API result or an error, never the audio."""

    filename: str
    result: dict[str, Any] | None = None
    error: str | None = None
    spectrogram: np.ndarray | None = None
    mel: MelSpec | None = None


@dataclass
class ClipPage:
    """Per-session page state: which uploader is on screen, and the last outcome.

    Any interaction during a page run (a second click, a dropped file) makes Streamlit
    stop that run and start another one at the same time, in a new thread. So the
    callback holds ``scoring`` while it works, and a page run waits for it before it
    draws the uploader or a result. The callback also stores the outcome here rather than in
    ``st.session_state``, where a stopped run can no longer write.
    """

    generation: int = 0
    outcome: ClipOutcome | None = None
    scoring: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    @property
    def uploader_key(self) -> str:
        """Widget key of the uploader on screen; a new key is a new, empty uploader."""

        return f"clip_upload_{self.generation}"


def api_client(api_url: str) -> Any:
    """HTTP client for the scoring API.

    ``trust_env=False``: a proxy set in the environment must never receive the clip.
    """

    import httpx

    return httpx.Client(base_url=api_url, timeout=30.0, trust_env=False)


def score_outcome(
    client_factory: Callable[[str], Any], api_url: str, filename: str, data: bytes
) -> ClipOutcome:
    """Score one clip and prepare what the page shows; API failures become an error.

    Two calls per clip: ``/model`` for the settings the picture is drawn with, then
    ``/predict``. The page also reads ``/model`` once per run for the limitations, so a
    scored clip costs one extra request against the local API; the alternative, passing
    settings from the page run into this callback, would draw a clip with the settings of
    whichever bundle was deployed when the button was drawn.
    """

    import httpx

    mel: MelSpec | None = None
    try:
        with client_factory(api_url) as client:
            # On the client that is already open, so the picture's settings and the score
            # come from the same round of calls, and in its own ``try``: a display setting
            # must never cost a score (#137). Before the score, not after, because a page
            # run that is stopped while scoring must still end with its outcome stored
            # (see :class:`ClipPage`); another request after the score can be interrupted
            # between obtaining the score and keeping it.
            try:
                mel = mel_from_model_info(fetch_model_info(client))
            except Exception:  # noqa: BLE001 - nothing about the picture may cost a score
                mel = None
            result = score_clip(client, filename, data)
    except ApiError as error:
        return ClipOutcome(filename, error=error.detail)
    except httpx.HTTPError:
        return ClipOutcome(
            filename, error="The clip was not scored: the scoring API did not answer."
        )
    spectrogram = None
    if mel is not None:
        try:
            spectrogram = display_spectrogram(data, mel)
        except Exception:  # noqa: BLE001 - the score stands even if the picture fails
            spectrogram = None
    return ClipOutcome(filename, result=result, spectrogram=spectrogram, mel=mel)


def score_upload(page: ClipPage, client_factory: Callable[[str], Any], api_url: str) -> None:
    """Button callback: take the uploaded clip out of Streamlit, score it, keep the outcome.

    Streamlit 1.65 holds an upload in its upload store and as the widget's cached
    ``UploadedFile`` until the browser session is shut down, which for a closed tab can
    be long after it closed. Both copies go before scoring starts, and the uploader
    moves to a new key. Nothing after ``del`` touches ``st.session_state``, so
    being stopped can neither lose the outcome nor leave the clip half removed.
    """

    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    from streamlit.runtime.uploaded_file_manager import UploadedFile

    ctx = get_script_run_ctx()
    with page.scoring:
        upload = st.session_state.get(page.uploader_key)
        if ctx is None or not isinstance(upload, UploadedFile):
            return  # a second click: the first one already took the clip
        filename, data = upload.name, upload.getvalue()
        del st.session_state[page.uploader_key]
        del upload
        page.generation += 1
        ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)
        try:
            page.outcome = score_outcome(client_factory, api_url, filename, data)
        finally:
            # The old uploader stays on screen while this runs. A clip dropped on it
            # meanwhile belongs to no widget any more; this removes it if its upload has
            # finished. One that finishes later stays until this tab scores again or
            # its session is dropped. Page runs must not clean up: they could delete a
            # clip just dropped on the new uploader.
            ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)


DECISION_TEXT = {
    "flagged_spoof_like": "Flagged: spoof-like score",
    "not_flagged": "Not flagged at this threshold",
}


def decision_text(decision: str) -> str:
    """Neutral display text for a decision; never says authentic or fake."""

    return DECISION_TEXT.get(decision, "Unknown decision")


DEFAULT_SUMMARY_PATH = Path(
    os.environ.get(
        "VOICE_DETECTOR_UI_SUMMARY",
        str(Path(__file__).resolve().parents[2] / "configs" / "deployed_model_summary.yaml"),
    )
)


def load_evaluation_summary(path: Path = DEFAULT_SUMMARY_PATH) -> dict[str, Any]:
    """Load the committed measured-evaluation summary for the deployed model."""

    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != "ui-summary-v1":
        raise ValueError(f"{path} is not a ui-summary-v1 evaluation summary")
    return payload


def headline_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Headline EER rows with interval and class counts."""

    return [
        {
            "Slice": item["label"],
            "EER %": f"{item['value']:.2f}",
            "95% CI": f"[{item['ci'][0]:.2f}, {item['ci'][1]:.2f}]",
            "Human clips": item["bona_fide"],
            "Synthetic clips": item["spoof"],
        }
        for item in summary["headline"]
    ]


def robustness_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per robustness condition: EER, human false-positive and detection rates."""

    block = summary["robustness"]
    return [
        {
            "Condition": condition,
            "EER %": f"{eer:.2f}",
            "Human flagged % (FPR)": f"{fpr:.2f}",
            "Synthetic flagged % (SDR)": f"{sdr:.2f}",
        }
        for condition, eer, fpr, sdr in zip(
            block["conditions"],
            block["eer"],
            block["human_false_positive_rate"],
            block["synthetic_detection_rate"],
            strict=True,
        )
    ]


def display_spectrogram(
    data: bytes,
    mel: MelSpec | None = None,
    audio: AudioConfig | None = None,
) -> np.ndarray:
    """Un-normalized log-Mel of the first window, ``(n_mels, n_frames)``, for display.

    Uses the evaluation decoder and ``segment_to_spectrogram`` so the picture comes
    from the same numerics the scorer uses. The bundle's per-channel standardization
    is skipped on purpose: it is model-specific and would hide the real energy.
    The audio is decoded from memory only; nothing is written to disk.
    """

    from voice_detector.cnn_dataset import MelSpec as _MelSpec
    from voice_detector.cnn_dataset import repeat_pad, segment_to_spectrogram
    from voice_detector.preprocessing import AudioConfig as _AudioConfig
    from voice_detector.preprocessing import load_waveform

    mel = mel or _MelSpec()
    audio = audio or _AudioConfig(sample_rate_hz=mel.sample_rate_hz)
    waveform = load_waveform(io.BytesIO(data), audio)
    segment = repeat_pad(waveform, mel.window_samples).astype(np.float32)
    spectrogram = segment_to_spectrogram(segment, mel.transform(), None, None)
    return spectrogram.squeeze(0).numpy()


def spectrogram_figure(spectrogram: np.ndarray, mel: MelSpec | None = None) -> Any:
    """Matplotlib figure of a log-Mel array; the caller closes it.

    ``mel`` must be the settings the array was computed with, so the axes and the label
    describe the deployed model's window rather than a default one. The fallback is for
    a caller that built the array with :class:`MelSpec`'s own defaults; the page always
    passes the settings it took from ``/model`` (#137).
    """

    from matplotlib.figure import Figure

    from voice_detector.cnn_dataset import MelSpec as _MelSpec

    mel = mel or _MelSpec()
    figure = Figure(figsize=(7, 3), layout="constrained")
    axis = figure.subplots()
    seconds = spectrogram.shape[1] * mel.hop_length / mel.sample_rate_hz
    image = axis.imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        extent=(0.0, seconds, 0.0, mel.n_mels),
    )
    axis.set_xlabel(f"Time (s), first {mel.window_seconds:g} s window")
    axis.set_ylabel("Mel bin")
    axis.set_title("Log-Mel spectrogram (display only, not normalized)")
    figure.colorbar(image, ax=axis, label="log energy")
    return figure


def _detail(response: Any, *, default: str) -> str:
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001 - a non-JSON error body is still informative-less
        return default
    if isinstance(payload, dict) and "detail" in payload:
        return str(payload["detail"])
    return default


def render(  # pragma: no cover - UI glue, exercised through Streamlit's AppTest
    api_url: str = DEFAULT_API_URL,
    *,
    client_factory: Callable[[str], Any] | None = None,
) -> None:
    """Render the Streamlit page. Imports streamlit lazily.

    ``client_factory`` builds the HTTP client for ``api_url`` (:func:`api_client` by
    default); tests pass one that returns the FastAPI ``TestClient``.
    """

    import httpx
    import streamlit as st

    st.set_page_config(page_title="Voice Deepfake Detector", page_icon="🎙️")
    st.title("AI Voice Deepfake Detector")
    st.caption(
        "Upload a short clip (WAV/FLAC, 1–30 s). The score reflects how "
        "spoof-like the audio is at a fixed threshold. It is not a probability, "
        "does not prove a recording is authentic or synthetic, and does not "
        "identify or verify a speaker."
    )

    factory = client_factory or api_client
    page: ClipPage = st.session_state.setdefault(CLIP_PAGE_KEY, ClipPage())
    with page.scoring:
        pass  # another run of this page is still scoring: its outcome is shown here
    with factory(api_url) as client:
        try:
            readiness = check_ready(client)
        except httpx.HTTPError:
            st.error(f"Cannot reach the scoring API at {api_url}.")
            _render_outcome(st, page)
            return

        if readiness.ready:
            st.success(
                f"Model ready — model `{readiness.model_version}`, "
                f"preprocessing `{readiness.preprocessing_version}`."
            )
        else:
            st.warning(f"Scoring API is not ready: {readiness.detail}")

        upload = st.file_uploader("Audio clip", type=["wav", "flac"], key=page.uploader_key)
        if upload is None:
            _render_outcome(st, page)
        else:
            page.outcome = None  # it belongs to an earlier clip
            st.button(
                "Score clip",
                disabled=not readiness.ready,
                on_click=score_upload,
                args=(page, factory, api_url),
            )

        _render_evaluation_summary(st)
        try:
            info = fetch_model_info(client)
        except httpx.HTTPError:
            info = None
        if info is None:
            st.info("The model's limitations could not be loaded from the scoring API.")
        else:
            with st.expander("Limitations of this model"):
                for item in info.get("limitations", []):
                    st.markdown(f"- {item}")


def _render_outcome(st: Any, page: ClipPage) -> None:  # pragma: no cover - UI glue
    """Show the last clip's outcome.

    It is kept, not dropped once drawn: a second click already on its way starts another
    run, which must still show it. A new clip on the uploader clears it.
    """

    outcome = page.outcome
    if outcome is None:
        return
    st.text(f"Clip: {outcome.filename}")
    if outcome.error is not None:
        st.error(outcome.error)
    if outcome.result is not None:
        result = outcome.result
        st.metric("Decision", decision_text(result["decision"]))
        st.caption(result["notice"])
        for warning in result["warnings"]:
            st.warning(warning["message"])
        st.write({name: result[name] for name in _DETAIL_FIELDS})
        if outcome.mel is None:
            st.info(no_spectrogram_message())
        else:
            try:
                if outcome.spectrogram is None:
                    raise ValueError("no spectrogram")
                figure = spectrogram_figure(outcome.spectrogram, outcome.mel)
                st.pyplot(figure)
                figure.clear()
            except Exception:  # noqa: BLE001 - the score stands even if the picture fails
                st.info("The spectrogram could not be drawn for this clip.")
            else:
                # Outside the drawing block: a caption is not a drawing failure, and
                # ``n_windows`` is only guaranteed to be present, not to be a number.
                windows = result["n_windows"]
                if isinstance(windows, int) and windows > 1:
                    st.caption(f"The picture is the first window of {windows} scored.")
    st.caption("The clip has been removed from this page. Upload it again to rescore.")


def _render_evaluation_summary(st: Any) -> None:  # pragma: no cover - UI glue
    """Show the measured evaluation of the deployed model, with its caveats."""

    try:
        summary = load_evaluation_summary()
    except (OSError, ValueError):
        st.info("The measured evaluation summary is not available in this deployment.")
        return
    with st.expander("How well does this model work? (measured, locked evaluation)"):
        st.caption(summary["framing"].strip())
        st.markdown("**Headline (clean audio, 95% speaker-grouped interval)**")
        st.table(headline_rows(summary))
        st.markdown("**Unseen attacks under degraded audio, at the frozen threshold**")
        st.table(robustness_rows(summary))
        st.caption(
            f"Frozen threshold {summary['threshold']}. EER does not depend on the threshold; "
            "the flagged rates do. Source: " + summary["source_doc"]
        )
        for item in summary["limitations"]:
            st.markdown(f"- {item}")


def main() -> None:  # pragma: no cover - entry point
    render()


if __name__ == "__main__":
    main()
