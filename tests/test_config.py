from pathlib import Path

import pytest

from voice_detector.config import expand_environment_values, load_config


def test_default_config_uses_repository_local_paths() -> None:
    root = Path(__file__).parents[1]
    config = load_config(root / "configs/default.yaml", project_root=root)

    assert config.name == "ai-voice-deepfake-detector"
    assert config.paths.data_root == root / "data"
    assert config.paths.artifacts_root == root / "artifacts"
    assert config.raw["evaluation"]["preserve_official_splits"] is True
    assert config.raw["evaluation"]["evaluation_locked"] is True


def test_environment_overrides_storage_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_root = tmp_path / "external-data"
    artifact_root = tmp_path / "external-artifacts"
    monkeypatch.setenv("VOICE_DETECTOR_DATA_DIR", str(data_root))
    monkeypatch.setenv("VOICE_DETECTOR_ARTIFACTS_DIR", str(artifact_root))

    root = Path(__file__).parents[1]
    config = load_config(root / "configs/default.yaml", project_root=root)

    assert config.paths.data_root == data_root
    assert config.paths.artifacts_root == artifact_root


def test_an_empty_variable_takes_the_default_like_the_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_DETECTOR_DATA_DIR", "")
    monkeypatch.delenv("VOICE_DETECTOR_ARTIFACTS_DIR", raising=False)

    root = Path(__file__).parents[1]
    config = load_config(root / "configs/default.yaml", project_root=root)

    assert config.paths.data_root == root / "data"
    assert config.paths.artifacts_root == root / "artifacts"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "fallback"),  # unset: default
        ("", "fallback"),  # empty: default, as ${VAR:-default} in a shell
        ("set", "set"),
    ],
)
def test_default_form_follows_shell_semantics(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: str
) -> None:
    if value is None:
        monkeypatch.delenv("VOICE_DETECTOR_TEST_VAR", raising=False)
    else:
        monkeypatch.setenv("VOICE_DETECTOR_TEST_VAR", value)

    assert expand_environment_values("${VOICE_DETECTOR_TEST_VAR:-fallback}") == expected


def test_plain_form_requires_the_variable_but_allows_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_DETECTOR_TEST_VAR", "")
    assert expand_environment_values(["${VOICE_DETECTOR_TEST_VAR}"]) == [""]

    monkeypatch.delenv("VOICE_DETECTOR_TEST_VAR")
    with pytest.raises(ValueError, match="required but not set"):
        expand_environment_values({"key": "${VOICE_DETECTOR_TEST_VAR}"})
