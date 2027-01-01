"""Upload probing and decoding, strictly in memory.

The service receives ``bytes`` and never a path: nothing a client sends is used as
a filename. The container is identified from its first bytes in pure Python before
libsndfile opens anything: only RIFF/RIFX WAVE holding PCM or float samples and FLAC
pass, because libsndfile's MP3 decoder prints upload bytes to stderr while merely
reading a header. Header facts (format, encoding, channels, rate, frame count) are then
checked with ``soundfile.info`` before any sample is decoded, so a small file that
declares a huge signal is rejected before it can expand in memory. Decoding then goes
through the same ``load_waveform`` the evaluation uses.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from typing import Literal

import numpy as np
import soundfile as sf

from voice_detector.preprocessing import AudioConfig, load_waveform
from voice_detector.serving.schema import ErrorCode
from voice_detector.serving.settings import InputSettings

# libsndfile's frame count for a stream that does not declare its length (for example
# FLAC written to a pipe). Such a stream cannot be read by ``load_waveform``.
SF_COUNT_MAX = 2**63 - 1
# Header and decoded lengths may differ by resampler rounding (librosa rounds up).
DECODED_LENGTH_TOLERANCE_SAMPLES = 2

_MAX_RIFF_CHUNKS = 64
_FMT_CHUNK_MAX_BYTES = 40  # the extensible header, the longest form
_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_UNCOMPRESSED_WAVE_FORMATS = frozenset({_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT})
# libsndfile reports the extensible WAV header as its own format; it is still WAV.
_FORMAT_ALIASES = {"WAVEX": "WAV"}
# The encodings that can store NaN or inf, or overflow float32 when the shared decoder
# casts them or averages channels (FLAC holds integer PCM only).
_FLOAT_SUBTYPES = frozenset({"FLOAT", "DOUBLE"})

_UNREADABLE = "The upload could not be read as audio."
_NO_SAMPLES = "The audio contains no samples."


class InputRejected(Exception):
    """A request the service refuses, with a fixed, content-free message."""

    def __init__(self, code: ErrorCode, status: int, message: str) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.message = message


@dataclass(frozen=True)
class AudioProbe:
    format: str
    subtype: str
    channels: int
    sample_rate_hz: int
    frames: int
    duration_seconds: float


def _unreadable() -> InputRejected:
    return InputRejected("undecodable_audio", 400, _UNREADABLE)


def _non_finite() -> InputRejected:
    return InputRejected("unscorable_audio", 422, "The audio contains non-finite samples.")


def _unsupported_format(limits: InputSettings) -> InputRejected:
    return InputRejected(
        "unsupported_format",
        415,
        f"Unsupported audio format. Accepted: {', '.join(limits.accepted_formats)}.",
    )


def _unsupported_encoding(limits: InputSettings) -> InputRejected:
    return InputRejected(
        "unsupported_format",
        415,
        f"Unsupported audio encoding. Accepted: {', '.join(limits.accepted_formats)} "
        f"with {', '.join(limits.accepted_encodings)} samples.",
    )


def _id3v2_end(data: bytes) -> int:
    """Length of a leading ID3v2 tag (some FLAC files carry one), else 0."""

    if len(data) < 10 or data[:3] != b"ID3":
        return 0
    size = 0
    for byte in data[6:10]:  # synchsafe integer: 7 bits per byte
        size = (size << 7) | (byte & 0x7F)
    footer = 10 if data[5] & 0x10 else 0
    return 10 + size + footer


def _wav_format_code(data: bytes, *, big_endian: bool) -> int:
    """The sample format code from a RIFF/RIFX WAVE ``fmt `` chunk.

    For the extensible header the code comes from the first field of its SubFormat
    GUID. A missing, truncated or misplaced ``fmt `` chunk is unreadable (400).
    """

    order = ">" if big_endian else "<"
    offset = 12
    for _ in range(_MAX_RIFF_CHUNKS):
        if offset + 8 > len(data):
            break
        chunk_id = data[offset : offset + 4]
        (size,) = struct.unpack(f"{order}I", data[offset + 4 : offset + 8])
        if chunk_id == b"fmt ":
            body = data[offset + 8 : offset + 8 + min(size, _FMT_CHUNK_MAX_BYTES)]
            if len(body) < 2:
                raise _unreadable()
            (code,) = struct.unpack(f"{order}H", body[:2])
            if code != _WAVE_FORMAT_EXTENSIBLE:
                return int(code)
            if len(body) < 28:
                raise _unreadable()
            (sub_format,) = struct.unpack(f"{order}I", body[24:28])
            return int(sub_format)
        if chunk_id == b"data":
            break  # samples before their format: not a readable WAV
        offset += 8 + size + (size & 1)  # chunks are padded to an even size
    raise _unreadable()


def sniff_container(data: bytes, limits: InputSettings) -> Literal["WAV", "FLAC"]:
    """Identify the container from its first bytes, before libsndfile opens it.

    Raises ``InputRejected``: 422 for an empty upload, 415 for any other container or a
    compressed WAV encoding (MP3, ADPCM, GSM, mu-law, A-law), 400 for a malformed WAV
    header.
    """

    if not data:
        raise InputRejected("empty_audio", 422, _NO_SAMPLES)
    container: Literal["WAV", "FLAC"]
    if data[:4] in (b"RIFF", b"RIFX") and data[8:12] == b"WAVE":
        code = _wav_format_code(data, big_endian=data[:4] == b"RIFX")
        if code not in _UNCOMPRESSED_WAVE_FORMATS:
            raise _unsupported_encoding(limits)
        container = "WAV"
    else:
        start = _id3v2_end(data)
        if start and data[start : start + 4] in (b"RIFF", b"RIFX"):
            # libsndfile would open it but lose samples at the end.
            raise InputRejected(
                "unsupported_format",
                415,
                "A WAV file with an ID3 tag in front is not accepted. "
                "Remove the tag or save the clip as a plain WAV file.",
            )
        if data[start : start + 4] != b"fLaC":
            raise _unsupported_format(limits)
        container = "FLAC"
    if container not in limits.accepted_formats:
        raise _unsupported_format(limits)
    return container


def probe_upload(data: bytes, limits: InputSettings) -> AudioProbe:
    """Validate the container header against the configured limits."""

    container = sniff_container(data, limits)
    try:
        info = sf.info(io.BytesIO(data))
    except Exception as error:  # noqa: BLE001 - any parse failure is an undecodable upload
        raise _unreadable() from error

    if _FORMAT_ALIASES.get(info.format, info.format) != container:
        raise _unreadable()
    if info.subtype not in limits.accepted_encodings:
        raise _unsupported_encoding(limits)
    if info.channels < 1 or info.channels > limits.max_channels:
        raise InputRejected(
            "unsupported_audio_parameters", 422, "Unsupported number of audio channels."
        )
    if not limits.min_source_sample_rate_hz <= info.samplerate <= limits.max_source_sample_rate_hz:
        raise InputRejected(
            "unsupported_audio_parameters", 422, "Unsupported audio sample rate."
        )
    if info.frames >= SF_COUNT_MAX:
        raise InputRejected(
            "unsupported_audio_parameters",
            422,
            "The audio does not declare its length. Save it to a file, not a stream.",
        )
    if info.frames <= 0:
        raise InputRejected("empty_audio", 422, _NO_SAMPLES)

    duration = info.frames / info.samplerate
    if not limits.min_duration_seconds <= duration <= limits.max_duration_seconds:
        raise InputRejected(
            "duration_out_of_range",
            422,
            "Audio duration is outside the accepted range "
            f"[{limits.min_duration_seconds:g}, {limits.max_duration_seconds:g}] seconds.",
        )
    return AudioProbe(
        format=container,
        subtype=str(info.subtype),
        channels=int(info.channels),
        sample_rate_hz=int(info.samplerate),
        frames=int(info.frames),
        duration_seconds=float(duration),
    )


def expected_decoded_length(frames: int, source_rate_hz: int, target_rate_hz: int) -> int:
    """Samples the shared decoder returns for ``frames`` at the target rate (rounded up)."""

    return -(-frames * target_rate_hz // source_rate_hz)


def decode_upload(
    data: bytes, probe: AudioProbe, target_rate_hz: int, limits: InputSettings
) -> np.ndarray:
    """Decode with the shared evaluation decoder and re-check the decoded signal."""

    try:
        waveform = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=target_rate_hz))
    except Exception as error:  # noqa: BLE001 - decoder errors may echo content; never forward
        # The resampler refuses non-finite input, so at any rate but the target one a
        # float clip with NaN or inf would fail here as "unreadable". Re-run the same
        # decoder at the clip's own rate, which skips the resample, so the answer is the
        # one the target rate gives (#146). Valid audio never reaches this branch.
        if probe.subtype in _FLOAT_SUBTYPES and _decodes_to_non_finite(data, probe):
            raise _non_finite() from None
        raise _unreadable() from error

    if waveform.size == 0:
        raise InputRejected("empty_audio", 422, _NO_SAMPLES)
    # The reported duration comes from the header, so the decoded signal must match it
    # up to resampler rounding; anything else is a damaged or misdescribed upload.
    expected = expected_decoded_length(probe.frames, probe.sample_rate_hz, target_rate_hz)
    if abs(waveform.size - expected) > DECODED_LENGTH_TOLERANCE_SAMPLES:
        raise _unreadable()
    if waveform.size > int(limits.max_duration_seconds * target_rate_hz) + target_rate_hz:
        raise InputRejected(
            "duration_out_of_range", 422, "Decoded audio is longer than the accepted range."
        )
    if not np.all(np.isfinite(waveform)):
        raise _non_finite()
    return waveform


def _decodes_to_non_finite(data: bytes, probe: AudioProbe) -> bool:
    """Whether the shared decoder, run without resampling, yields non-finite samples.

    Any failure of this second decode counts as "no", so the upload stays unreadable. So
    does a decoded length that disagrees with the header, which the target-rate path
    reports as unreadable before it looks at the values.
    """

    try:
        native = load_waveform(
            io.BytesIO(data), AudioConfig(sample_rate_hz=probe.sample_rate_hz)
        )
    except Exception:  # noqa: BLE001 - the caller reports the original failure
        return False
    if native.size == 0 or abs(native.size - probe.frames) > DECODED_LENGTH_TOLERANCE_SAMPLES:
        return False
    return not bool(np.all(np.isfinite(native)))
