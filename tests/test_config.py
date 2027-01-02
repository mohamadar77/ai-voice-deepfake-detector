from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from voice_detector.config import expand_environment_values, load_config
from voice_detector.preprocessing import PreprocessingConfigError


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


# --- the shared audio settings, checked for every path (#137) ---------------


def _configs_with_an_audio_section() -> list[Path]:
    """Every committed config that declares ``audio``, found rather than listed, so a
    config added later is covered without editing this test. Reads YAML only: no
    network, no dataset, no checkpoint."""

    root = Path(__file__).parents[1]
    found = []
    for path in sorted((root / "configs").glob("**/*.yaml")):
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:  # a fixture that is deliberately not valid YAML
            continue
        if isinstance(loaded, Mapping) and "audio" in loaded:
            found.append(path)
    return found


def test_the_search_for_committed_audio_sections_finds_something() -> None:
    # Guards the guard: a glob that matched nothing would make the test below vacuous.
    names = {path.name for path in _configs_with_an_audio_section()}
    assert "default.yaml" in names


@pytest.mark.parametrize(
    "path", _configs_with_an_audio_section(), ids=lambda path: str(path.name)
)
def test_every_committed_config_with_an_audio_section_still_loads(path: Path) -> None:
    # The pinned Phase 2 copy included: the guard must not refuse what is committed.
    root = Path(__file__).parents[1]
    assert load_config(path, project_root=root).raw["audio"]["mono"] is True


def test_load_config_refuses_a_config_that_asks_for_anything_but_mono(tmp_path: Path) -> None:
    # The only loader every path shares: CNN training, serving and the scripts never
    # call PreprocessingConfig.from_mapping, so the refusal has to happen here.
    root = Path(__file__).parents[1]
    source = (root / "configs/default.yaml").read_text(encoding="utf-8")
    config = tmp_path / "stereo.yaml"
    config.write_text(source.replace("mono: true", "mono: false"), encoding="utf-8")

    with pytest.raises(PreprocessingConfigError, match="audio.mono"):
        load_config(config, project_root=root)
