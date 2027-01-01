"""Serving must not import training, evaluation or metrics code, even transitively."""

from __future__ import annotations

import subprocess
import sys

import pytest

FORBIDDEN = (
    "voice_detector.cnn_train",
    "voice_detector.metrics",
    "voice_detector.reservation",
    "voice_detector.evaluation",
    "voice_detector.eval_scoring",
    "voice_detector.eval_report",
    "voice_detector.eval_preflight",
    "voice_detector.prediction_store",
    "voice_detector.baseline",
    "voice_detector.pretuning",
    "sklearn",
)


def _leaked(import_line: str) -> list[str]:
    code = (
        f"{import_line}\n"
        "import sys\n"
        f"print(','.join(m for m in {FORBIDDEN!r} if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    return [name for name in result.stdout.strip().split(",") if name]


def test_the_serving_app_imports_no_training_or_evaluation_code():
    assert _leaked("import voice_detector.serving.app") == []


def test_the_serving_cli_module_imports_no_training_or_evaluation_code():
    assert _leaked("import voice_detector.serving.cli") == []


def test_the_container_entry_imports_no_training_or_evaluation_code():
    # The Dockerfile and compose run `python -m voice_detector.serving`.
    assert _leaked("import voice_detector.serving.__main__") == []


def test_the_package_cli_module_imports_no_training_or_evaluation_code():
    # `voice-detector serve` enters through voice_detector.cli (#147).
    assert _leaked("import voice_detector.cli") == []


def test_the_package_cli_serve_command_imports_no_training_or_evaluation_code():
    # Drive the real `serve` dispatch up to the hand-over, with the runner stubbed so
    # no bundle or settings file is needed (#147).
    dispatch = (
        "import voice_detector.serving.cli as serving_cli\n"
        "serving_cli.run_serve = lambda **kwargs: 0\n"
        "import voice_detector.cli as cli\n"
        "assert cli.main(['serve', '--check']) == 0"
    )
    assert _leaked(dispatch) == []


def test_the_shared_cnn_scorer_imports_no_training_or_evaluation_code():
    pytest.importorskip("torch")
    assert _leaked("import voice_detector.cnn_scoring") == []
