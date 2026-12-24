"""Static checks on the container files: no Docker, network or dataset needed.

They guard the data and privacy rules (nothing restricted in the image, bundle read-only,
localhost-only ports) so a later edit cannot quietly weaken them.
"""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


SERVING_ENTRY = ["python", "-m", "voice_detector.serving"]
LOCAL_STREAMLIT_CONFIG = REPO / "src" / "voice_detector" / ".streamlit" / "config.toml"


def _compose() -> dict:
    return yaml.safe_load((REPO / "compose.yaml").read_text(encoding="utf-8"))


def _dockerignore() -> set[str]:
    return {
        line.strip()
        for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def _max_upload_bytes() -> int:
    serving = yaml.safe_load((REPO / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    return int(serving["input"]["max_upload_bytes"])


def test_dockerignore_excludes_restricted_material() -> None:
    entries = _dockerignore()
    for required in (
        "data", "artifacts", "reports", ".env", ".git", "demo_clips",
        "*.flac", "*.wav", "*.mp3", "*.m4a", "*.ogg", "*.opus", "*.pt",
    ):
        assert required in entries, required


def test_every_dockerignore_file_pattern_also_matches_below_the_top() -> None:
    # Docker matches "*.wav" only at the top of the build context; "**/*.wav" matches
    # a stray recording under src/ or configs/ too.
    entries = _dockerignore()
    for entry in entries:
        if entry.startswith("*."):
            assert f"**/{entry}" in entries, entry
    for name in (".env", "demo_clips"):
        assert f"**/{name}" in entries, name


def test_the_container_runs_the_module_pure_serving_entry() -> None:
    # `voice-detector serve` imports voice_detector.cli, which imports training and
    # evaluation modules; the serving module entry imports none of them.
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    (cmd,) = re.findall(r"^CMD (.+)$", text, flags=re.MULTILINE)
    assert yaml.safe_load(cmd) == SERVING_ENTRY
    assert _compose()["services"]["api"]["command"] == SERVING_ENTRY
    smoke = (REPO / "scripts" / "docker_smoke.sh").read_text(encoding="utf-8")
    assert "voice-detector serve" not in smoke
    assert " ".join(SERVING_ENTRY) + " --check" in smoke


def test_the_ui_upload_limit_matches_the_api_cap_in_the_image_and_locally() -> None:
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    (image_mb,) = re.findall(r"STREAMLIT_SERVER_MAX_UPLOAD_SIZE=(\d+)", text)
    local = tomllib.loads(LOCAL_STREAMLIT_CONFIG.read_text(encoding="utf-8"))
    # Streamlit counts megabytes as MiB.
    assert int(image_mb) * 2**20 == _max_upload_bytes()
    assert local["server"]["maxUploadSize"] * 2**20 == _max_upload_bytes()


def test_the_local_streamlit_config_binds_to_localhost_only() -> None:
    local = tomllib.loads(LOCAL_STREAMLIT_CONFIG.read_text(encoding="utf-8"))
    assert local["server"]["address"] == "127.0.0.1"
    assert local["browser"]["gatherUsageStats"] is False
    # The image does not copy it: inside the container the address stays 0.0.0.0
    # behind localhost-only port mappings (test_compose_hardening).
    copies = [
        shlex.split(line)[1:-1]
        for line in (REPO / "Dockerfile").read_text(encoding="utf-8").splitlines()
        if line.startswith("COPY ")
    ]
    assert not any(".streamlit" in source for sources in copies for source in sources)


def test_dockerfile_copies_only_code_and_configs_and_runs_unprivileged() -> None:
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    copies = [line for line in text.splitlines() if line.startswith("COPY ")]
    for line in copies:
        for forbidden in ("data", "artifacts", "reports", ".env"):
            assert forbidden not in line.split(), line
    assert "uv sync --frozen --no-dev" in text
    assert "USER 10001" in text
    assert "HEALTHCHECK" in text and "/ready" in text


def test_compose_hardening() -> None:
    compose = _compose()
    services = compose["services"]
    assert set(services) == {"api", "ui"}
    for service in services.values():
        assert service["read_only"] is True
        assert service["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in service["security_opt"]
        assert any(str(entry).startswith("/tmp") for entry in service["tmpfs"])
        for port in service["ports"]:
            assert str(port).startswith("127.0.0.1:"), port


def test_compose_mounts_only_the_bundle_read_only() -> None:
    api = _compose()["services"]["api"]
    assert len(api["volumes"]) == 1
    volume = api["volumes"][0]
    assert volume["read_only"] is True
    assert volume["target"] == "/models/cnn_augmented_seed1"
    assert "volumes" not in _compose()["services"]["ui"]


def test_bundle_mount_matches_the_serving_candidate() -> None:
    serving = yaml.safe_load((REPO / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    target = _compose()["services"]["api"]["volumes"][0]["target"]
    assert target == f"/models/{serving['model']['candidate_id']}"
