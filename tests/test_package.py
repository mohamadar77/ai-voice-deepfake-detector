from voice_detector import __version__
from voice_detector.cli import build_parser
from voice_detector.manifest import validate_manifest


def test_package_imports() -> None:
    assert __version__ == "0.1.0"


def test_smoke_command_parses() -> None:
    args = build_parser().parse_args(["smoke", "--config", "configs/default.yaml"])
    assert args.command == "smoke"


def test_manifest_contract_accepts_a_valid_clip() -> None:
    validate_manifest(
        [
            {
                "clip_id": "LA_T_0001",
                "label": "bonafide",
                "official_split": "development",
                "development_role": "select",
                "duration_seconds": 2.5,
                "sample_rate_hz": 16000,
                "channels": 1,
                "checksum_sha256": "a" * 64,
                "provenance": "ASVspoof 2019 LA protocol; local fixture",
            }
        ]
    )


def test_manifest_contract_rejects_duplicate_clip() -> None:
    row = {
        "clip_id": "duplicate",
        "label": "spoof",
        "official_split": "train",
        "duration_seconds": 1.0,
        "sample_rate_hz": 16000,
        "channels": 1,
        "checksum_sha256": "b" * 64,
        "provenance": "fixture",
    }

    try:
        validate_manifest([row, row])
    except ValueError as error:
        assert "Duplicate clip_id" in str(error)
    else:
        raise AssertionError("duplicate clip IDs must be rejected")


def _stub_imports(monkeypatch, fail: dict[str, BaseException] | None = None) -> list[str]:
    """Stub package imports and versions so smoke runs without torch or streamlit."""

    import importlib
    import importlib.metadata

    fail = fail or {}
    imported: list[str] = []

    def fake_import(name: str):
        imported.append(name)
        if name in fail:
            raise fail[name]
        return object()

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(importlib.metadata, "version", lambda distribution: "9.9")
    return imported


def test_smoke_imports_and_lists_every_required_package(monkeypatch, capsys) -> None:
    import json

    from voice_detector.cli import _REQUIRED_IMPORTS, main

    imported = _stub_imports(monkeypatch)
    assert main(["smoke", "--config", "configs/default.yaml"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert sorted(payload["dependencies"]) == sorted(_REQUIRED_IMPORTS)
    assert len(payload["dependencies"]) == 9
    assert sorted(imported) == sorted(_REQUIRED_IMPORTS.values())  # #152: it really imports


def test_smoke_refuses_when_a_required_package_cannot_be_imported(monkeypatch, capsys) -> None:
    import json

    from voice_detector.cli import main

    _stub_imports(monkeypatch, {"streamlit": ImportError("secret detail")})
    assert main(["smoke", "--config", "configs/default.yaml"]) == 1
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload == {
        "status": "refused",
        "reason": "required_import_failed",
        "package": "streamlit",
        "error_type": "ImportError",
    }
    assert "secret detail" not in out


def test_smoke_refuses_when_a_native_library_fails_to_load(monkeypatch, capsys) -> None:
    import json

    from voice_detector.cli import main

    _stub_imports(monkeypatch, {"torch": OSError("dlopen failed")})
    assert main(["smoke", "--config", "configs/default.yaml"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert (payload["package"], payload["error_type"]) == ("torch", "OSError")


def test_run_record_dependency_versions_read_metadata_without_importing(monkeypatch) -> None:
    import importlib
    import importlib.metadata

    from voice_detector.cli import _dependency_versions

    def no_import(name: str):
        raise AssertionError(f"provenance must not import {name}")

    def version(distribution: str) -> str:
        if distribution == "torchaudio":
            raise importlib.metadata.PackageNotFoundError(distribution)
        return "1.0"

    monkeypatch.setattr(importlib, "import_module", no_import)
    monkeypatch.setattr(importlib.metadata, "version", version)
    assert _dependency_versions() == {
        "numpy": "1.0",
        "scikit-learn": "1.0",
        "librosa": "1.0",
        "soundfile": "1.0",
        "torch": "1.0",
        "torchaudio": "not installed",
    }


# --- the shared audio settings, refused as data, not as a traceback (#137) ---


def _stereo_config(tmp_path) -> str:
    from pathlib import Path

    source = (Path("configs/default.yaml")).read_text(encoding="utf-8")
    path = tmp_path / "stereo.yaml"
    path.write_text(source.replace("mono: true", "mono: false"), encoding="utf-8")
    return str(path)


def test_a_command_refuses_a_config_that_asks_for_anything_but_mono(tmp_path, capsys) -> None:
    import json

    from voice_detector.cli import main

    assert main(["smoke", "--config", _stereo_config(tmp_path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    assert payload["reason"] == "config_invalid"
    assert "audio.mono" in payload["detail"]


def test_the_refusal_is_not_relabelled_by_a_command_that_catches_value_errors(
    tmp_path, capsys
) -> None:
    # eval-score wraps its own work in ``except ValueError``; PreprocessingConfigError
    # subclasses ValueError, so the reason would be lost if that handler ever saw it.
    # It must not: load_config refuses before the command's own try is entered.
    import json

    from voice_detector.cli import main

    status = main(
        [
            "eval-score",
            "--manifest-dir",
            str(tmp_path / "manifest"),
            "--config",
            _stereo_config(tmp_path),
            "--freeze-record",
            str(tmp_path / "record.json"),
        ]
    )

    assert status == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "config_invalid"
