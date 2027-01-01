"""Upload probing and decoding: header limits are enforced before any decode."""

from __future__ import annotations

import io
import struct
import tracemalloc

import numpy as np
import pytest
import soundfile as sf
from conftest import requires_librosa
from serving_fakes import audio_bytes, make_settings

from voice_detector.preprocessing import AudioConfig, load_waveform
from voice_detector.serving import decode
from voice_detector.serving.decode import InputRejected, decode_upload, probe_upload

LIMITS = make_settings().input


def _reject(data: bytes) -> InputRejected:
    with pytest.raises(InputRejected) as caught:
        probe_upload(data, LIMITS)
    return caught.value


def test_wav_and_flac_are_accepted():
    for fmt, subtype in (("WAV", "PCM_16"), ("FLAC", "PCM_16")):
        probe = probe_upload(audio_bytes(2.0, fmt=fmt, subtype=subtype), LIMITS)
        assert probe.format == fmt
        assert probe.duration_seconds == pytest.approx(2.0)
        assert probe.channels == 1 and probe.sample_rate_hz == 16000


def test_garbage_is_unsupported_and_the_message_is_fixed():
    rejected = _reject(b"SECRETMARK not audio at all")
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)
    assert "SECRETMARK" not in rejected.message


def test_other_containers_are_unsupported():
    rejected = _reject(audio_bytes(2.0, fmt="AIFF", subtype="PCM_16"))
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)


def test_too_many_channels_and_extreme_rates_are_rejected():
    assert _reject(audio_bytes(2.0, channels=3)).code == "unsupported_audio_parameters"
    assert _reject(audio_bytes(2.0, sample_rate=7000)).code == "unsupported_audio_parameters"
    assert _reject(audio_bytes(2.0, sample_rate=100000)).code == "unsupported_audio_parameters"


@pytest.mark.parametrize("seconds", [0.5, 0.999])
def test_below_the_floor_is_rejected(seconds: float):
    assert _reject(audio_bytes(seconds)).code == "duration_out_of_range"


def test_the_floor_and_ceiling_are_inclusive():
    assert probe_upload(audio_bytes(1.0), LIMITS).duration_seconds == pytest.approx(1.0)
    assert probe_upload(audio_bytes(30.0), LIMITS).duration_seconds == pytest.approx(30.0)


def test_over_the_ceiling_is_rejected_from_the_header_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
):
    # 31 s of digital silence compresses to a tiny FLAC; it must be refused from the
    # header, and the decoder must never run.
    silent = np.zeros(31 * 16000, dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, silent, 16000, format="FLAC", subtype="PCM_16")
    data = buffer.getvalue()
    assert len(data) < 50_000

    def boom(*args, **kwargs):
        raise AssertionError("decode ran before the header limits")

    monkeypatch.setattr(decode, "load_waveform", boom)
    assert _reject(data).code == "duration_out_of_range"


def test_zero_frame_audio_is_empty():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(0, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    assert _reject(buffer.getvalue()).code == "empty_audio"


def test_an_empty_upload_is_empty_audio(monkeypatch: pytest.MonkeyPatch):
    _never_opened(monkeypatch)
    rejected = _reject(b"")
    assert (rejected.code, rejected.status) == ("empty_audio", 422)


def test_a_truncated_wav_is_scored_on_what_is_there_and_described_as_such():
    # libsndfile reports the real length of a cut PCM WAV, so the reported duration
    # and the decoded samples describe the same audio.
    data = audio_bytes(4.0)
    cut = data[: len(data) // 2]
    probe = probe_upload(cut, LIMITS)
    waveform = decode_upload(cut, probe, 16000, LIMITS)
    assert probe.duration_seconds == pytest.approx(2.0, abs=0.01)
    assert waveform.size == probe.frames


def test_a_truncated_flac_is_unreadable_not_a_crash():
    data = audio_bytes(4.0, fmt="FLAC", subtype="PCM_16")
    cut = data[: len(data) // 2]
    with pytest.raises(InputRejected) as caught:
        decode_upload(cut, probe_upload(cut, LIMITS), 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("undecodable_audio", 400)


def test_decoded_length_must_match_the_header(monkeypatch: pytest.MonkeyPatch):
    data = audio_bytes(2.0)
    probe = probe_upload(data, LIMITS)
    real = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=16000))

    monkeypatch.setattr(decode, "load_waveform", lambda *a, **k: real[: real.size // 2])
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe, 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("undecodable_audio", 400)

    within = np.concatenate([real, np.zeros(decode.DECODED_LENGTH_TOLERANCE_SAMPLES, np.float32)])
    monkeypatch.setattr(decode, "load_waveform", lambda *a, **k: within)
    assert decode_upload(data, probe, 16000, LIMITS).size == within.size


def test_expected_decoded_length_rounds_up_like_the_resampler():
    assert decode.expected_decoded_length(32000, 16000, 16000) == 32000
    assert decode.expected_decoded_length(88200, 44100, 16000) == 32000
    assert decode.expected_decoded_length(44101, 44100, 16000) == 16001


def test_decode_matches_the_shared_evaluation_decoder_at_16k():
    data = audio_bytes(2.0)
    probe = probe_upload(data, LIMITS)
    got = decode_upload(data, probe, 16000, LIMITS)
    want = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=16000))
    assert got.dtype == np.float32
    assert np.array_equal(got, want)


@requires_librosa
def test_stereo_48k_is_mixed_to_mono_and_resampled_like_evaluation():
    data = audio_bytes(2.0, sample_rate=48000, channels=2)
    probe = probe_upload(data, LIMITS)
    got = decode_upload(data, probe, 16000, LIMITS)
    want = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=16000))
    assert np.array_equal(got, want)
    assert got.ndim == 1 and abs(got.size - 32000) <= 2


def test_non_finite_samples_are_unscorable():
    samples = np.full(32000, 0.1, dtype=np.float32)
    samples[100] = np.nan
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV", subtype="FLOAT")
    data = buffer.getvalue()
    probe = probe_upload(data, LIMITS)
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe, 16000, LIMITS)
    assert caught.value.code == "unscorable_audio"


def _float_wav(samples: np.ndarray, rate: int, subtype: str) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def _non_finite_signal(kind: str, rate: int) -> tuple[np.ndarray, str]:
    frames = 2 * rate
    if kind == "stereo_float_overflow":
        # Finite in the file; the shared decoder's float32 channel mean overflows to inf.
        samples = np.zeros((frames, 2), dtype=np.float64)
        samples[100] = 3e38
        return samples, "FLOAT"
    samples = np.zeros(frames, dtype=np.float64)
    samples[100] = {"float_nan": np.nan, "float_inf": np.inf, "double_huge": 1e300}[kind]
    # A finite 1e300 becomes inf when the shared decoder casts to float32.
    return samples, "DOUBLE" if kind == "double_huge" else "FLOAT"


@requires_librosa
@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 96000])
@pytest.mark.parametrize(
    "kind", ["float_nan", "float_inf", "double_huge", "stereo_float_overflow"]
)
def test_non_finite_samples_are_unscorable_at_every_accepted_rate(kind: str, rate: int):
    # #146: at rates other than 16 kHz the resampler raised first, which was reported
    # as "could not be read" (400) instead of the 422 the 16 kHz path gives.
    samples, subtype = _non_finite_signal(kind, rate)
    data = _float_wav(samples, rate, subtype)
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe_upload(data, LIMITS), 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("unscorable_audio", 422)
    assert caught.value.message == "The audio contains non-finite samples."
    assert caught.value.__cause__ is None  # no decoder exception chained on this path


def test_an_integer_pcm_decode_failure_stays_unreadable_without_a_second_decode(
    monkeypatch: pytest.MonkeyPatch,
):
    data = audio_bytes(2.0, sample_rate=44100)
    probe = probe_upload(data, LIMITS)
    calls: list[int] = []

    def failing(source, config):
        calls.append(config.sample_rate_hz)
        raise ValueError("decoder detail")

    monkeypatch.setattr(decode, "load_waveform", failing)
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe, 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("undecodable_audio", 400)
    assert calls == [16000]


def test_a_float_decode_failure_with_finite_samples_stays_unreadable(
    monkeypatch: pytest.MonkeyPatch,
):
    data = _float_wav(np.full(88200, 0.1), 44100, "FLOAT")
    probe = probe_upload(data, LIMITS)
    real = load_waveform

    def fail_when_resampling(source, config):
        if config.sample_rate_hz == 16000:
            raise ValueError("decoder detail")
        return real(source, config)

    monkeypatch.setattr(decode, "load_waveform", fail_when_resampling)
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe, 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("undecodable_audio", 400)


def test_a_non_finite_float_clip_whose_length_disagrees_with_its_header_stays_unreadable(
    monkeypatch: pytest.MonkeyPatch,
):
    # The target-rate path checks the decoded length before the values, so the
    # native-rate check must not answer 422 where that path would answer 400.
    data = _float_wav(np.full(88200, 0.1), 44100, "FLOAT")
    probe = probe_upload(data, LIMITS)

    def fake_decode(source, config):
        if config.sample_rate_hz == 16000:
            raise ValueError("decoder detail")
        return np.full(probe.frames // 2, np.nan, dtype=np.float32)

    monkeypatch.setattr(decode, "load_waveform", fake_decode)
    with pytest.raises(InputRejected) as caught:
        decode_upload(data, probe, 16000, LIMITS)
    assert (caught.value.code, caught.value.status) == ("undecodable_audio", 400)


@requires_librosa
def test_a_finite_float_clip_at_44k_decodes_exactly_like_evaluation():
    data = audio_bytes(2.0, sample_rate=44100, subtype="FLOAT")
    got = decode_upload(data, probe_upload(data, LIMITS), 16000, LIMITS)
    want = load_waveform(io.BytesIO(data), AudioConfig(sample_rate_hz=16000))
    assert np.array_equal(got, want)


# --- container sniffing and encodings (issue #89) ---------------------------------

ALL_ENCODINGS = make_settings().input.accepted_encodings


def _fmt_body(tag: int, *, channels: int = 1, rate: int = 16000, bits: int = 16) -> bytes:
    block = channels * bits // 8
    return struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)


def _extensible_body(sub_format: int) -> bytes:
    guid_tail = bytes.fromhex("000010008000 00aa00389b71".replace(" ", ""))
    return (
        _fmt_body(_EXTENSIBLE)
        + struct.pack("<HHI", 22, 16, 0x4)
        + struct.pack("<I", sub_format)
        + guid_tail
    )


_EXTENSIBLE = 0xFFFE


def _riff(*chunks: tuple[bytes, bytes], magic: bytes = b"RIFF") -> bytes:
    body = b"".join(
        name + struct.pack("<I", len(payload)) + payload + (b"\x00" if len(payload) % 2 else b"")
        for name, payload in chunks
    )
    return magic + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def _id3(size: int = 20) -> bytes:
    synchsafe = bytes((size >> shift) & 0x7F for shift in (21, 14, 7, 0))
    return b"ID3\x04\x00\x00" + synchsafe + b"\x00" * size


def _never_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("libsndfile opened bytes the sniffer should have refused")

    monkeypatch.setattr(decode.sf, "info", boom)


@pytest.mark.parametrize(
    "data",
    [
        b"RIF",
        b"\xff\xfb\x90\x64" + b"\x00" * 400,  # raw MP3 frame header
        _id3() + b"\xff\xfb\x90\x64" + b"\x00" * 400,  # MP3 with an ID3 tag
        b"OggS" + b"\x00" * 400,
        b"FORM\x00\x00\x01\x00AIFF" + b"\x00" * 400,
        b"RF64\xff\xff\xff\xffWAVE" + b"\x00" * 400,
        b"RIFF\x00\x01\x00\x00AVI " + b"\x00" * 400,
        _id3() + b"OggS" + b"\x00" * 100,
    ],
    ids=["3-bytes", "mp3", "id3-mp3", "ogg", "aiff", "rf64", "avi", "id3-ogg"],
)
def test_other_containers_are_refused_before_libsndfile_opens_them(
    monkeypatch: pytest.MonkeyPatch, data: bytes
):
    _never_opened(monkeypatch)
    rejected = _reject(data)
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)
    assert rejected.message == "Unsupported audio format. Accepted: WAV, FLAC."


@pytest.mark.parametrize(
    "fmt_body",
    [
        _fmt_body(0x0055),  # MPEG layer III
        _fmt_body(0x0011),  # IMA ADPCM
        _fmt_body(0x0002),  # MS ADPCM
        _fmt_body(0x0031),  # GSM 6.10
        _fmt_body(0x0006),  # A-law
        _fmt_body(0x0007),  # mu-law
        _extensible_body(0x0055),
    ],
    ids=["mp3", "ima-adpcm", "ms-adpcm", "gsm", "alaw", "ulaw", "extensible-mp3"],
)
def test_compressed_wav_encodings_are_refused_before_libsndfile_opens_them(
    monkeypatch: pytest.MonkeyPatch, fmt_body: bytes
):
    _never_opened(monkeypatch)
    rejected = _reject(_riff((b"fmt ", fmt_body), (b"data", b"\x00" * 4000)))
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)
    assert rejected.message == (
        "Unsupported audio encoding. Accepted: WAV, FLAC with "
        "PCM_S8, PCM_U8, PCM_16, PCM_24, PCM_32, FLOAT, DOUBLE samples."
    )


@pytest.mark.parametrize("subtype", ["ULAW", "ALAW", "IMA_ADPCM", "MS_ADPCM", "GSM610"])
def test_compressed_wavs_written_by_libsndfile_are_refused(subtype: str):
    rejected = _reject(audio_bytes(2.0, subtype=subtype))
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)


@pytest.mark.parametrize(
    ("fmt", "subtype"),
    [
        ("WAV", "PCM_U8"),
        ("WAV", "PCM_16"),
        ("WAV", "PCM_24"),
        ("WAV", "PCM_32"),
        ("WAV", "FLOAT"),
        ("WAV", "DOUBLE"),
        ("FLAC", "PCM_S8"),
        ("FLAC", "PCM_16"),
        ("FLAC", "PCM_24"),
    ],
)
def test_every_uncompressed_encoding_is_accepted(fmt: str, subtype: str):
    data = audio_bytes(2.0, fmt=fmt, subtype=subtype)
    probe = probe_upload(data, LIMITS)
    assert (probe.format, probe.subtype) == (fmt, subtype)
    assert decode_upload(data, probe, 16000, LIMITS).size == 32000


def test_the_encoding_allowlist_is_also_checked_after_libsndfile():
    limits = make_settings(input={"accepted_encodings": ["PCM_16"]}).input
    with pytest.raises(InputRejected) as caught:
        probe_upload(audio_bytes(2.0, subtype="FLOAT"), limits)
    assert (caught.value.code, caught.value.status) == ("unsupported_format", 415)
    assert caught.value.message.endswith("with PCM_16 samples.")  # built from the config


def _same_audio(data: bytes) -> np.ndarray:
    probe = probe_upload(data, LIMITS)
    return decode_upload(data, probe, 16000, LIMITS)


def test_extensible_header_wav_is_wav():
    # ffmpeg writes this header for 24-bit or >2-channel or high-rate audio.
    plain = audio_bytes(2.0, subtype="PCM_24")
    extensible = audio_bytes(2.0, fmt="WAVEX", subtype="PCM_24")
    assert probe_upload(extensible, LIMITS).format == "WAV"
    assert np.array_equal(_same_audio(extensible), _same_audio(plain))


def test_big_endian_rifx_wav_is_accepted():
    plain = audio_bytes(2.0)
    rifx = audio_bytes(2.0, endian="BIG")
    assert rifx[:4] == b"RIFX"
    assert np.array_equal(_same_audio(rifx), _same_audio(plain))


def test_flac_with_a_leading_id3_tag_is_accepted():
    plain = audio_bytes(2.0, fmt="FLAC", subtype="PCM_16")
    assert np.array_equal(_same_audio(_id3() + plain), _same_audio(plain))


@pytest.mark.parametrize("endian", ["FILE", "BIG"])
def test_a_wav_with_a_leading_id3_tag_is_refused_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, endian: str
):
    _never_opened(monkeypatch)
    rejected = _reject(_id3() + audio_bytes(2.0, endian=endian))
    assert (rejected.code, rejected.status) == ("unsupported_format", 415)
    assert "ID3 tag" in rejected.message and "plain WAV" in rejected.message


def test_walking_the_chunks_does_not_copy_the_upload():
    data = _riff((b"JUNK", b"\x00" * 8_000_000), (b"fmt ", _fmt_body(1)))
    tracemalloc.start()
    try:
        assert decode.sniff_container(data, LIMITS) == "WAV"
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000


def test_chunks_before_fmt_and_odd_padding_are_walked():
    plain = audio_bytes(2.0)
    assert plain[12:16] == b"fmt "
    junk = b"JUNK" + struct.pack("<I", 3) + b"abc\x00"  # odd size, padded
    data = b"RIFF" + struct.pack("<I", len(plain) - 8 + len(junk)) + b"WAVE" + junk + plain[12:]
    assert np.array_equal(_same_audio(data), _same_audio(plain))


@pytest.mark.parametrize(
    "data",
    [
        _riff((b"data", b"\x00" * 400), (b"fmt ", _fmt_body(1))),  # samples before format
        b"RIFF\x10\x00\x00\x00WAVEfmt",  # truncated chunk header
        _riff((b"fmt ", b"\x01")),  # fmt too short for a format code
        _riff((b"fmt ", _fmt_body(_EXTENSIBLE)), (b"data", b"\x00" * 40)),  # no SubFormat
        _riff(*[(b"JUNK", b"")] * 70),  # no fmt within the chunk cap
    ],
    ids=["data-first", "truncated", "short-fmt", "short-extensible", "too-many-chunks"],
)
def test_malformed_wav_headers_are_unreadable(monkeypatch: pytest.MonkeyPatch, data: bytes):
    _never_opened(monkeypatch)
    rejected = _reject(data)
    assert (rejected.code, rejected.status) == ("undecodable_audio", 400)


def test_flac_that_does_not_declare_its_length_is_refused_with_a_reason():
    data = bytearray(audio_bytes(2.0, fmt="FLAC", subtype="PCM_16"))
    assert data[:4] == b"fLaC"
    # STREAMINFO total_samples: low nibble of byte 21 and bytes 22-25 (36 bits).
    data[21] &= 0xF0
    data[22:26] = b"\x00\x00\x00\x00"
    rejected = _reject(bytes(data))
    assert (rejected.code, rejected.status) == ("unsupported_audio_parameters", 422)
    assert "does not declare its length" in rejected.message


def test_a_container_the_config_does_not_accept_is_refused():
    limits = make_settings(input={"accepted_formats": ["FLAC"]}).input
    with pytest.raises(InputRejected) as caught:
        probe_upload(audio_bytes(2.0), limits)
    assert (caught.value.code, caught.value.status) == ("unsupported_format", 415)
