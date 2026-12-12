"""End-to-end subprocess integration tests invoking main.py --request."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_requests"

with open(SAMPLE_DIR / "expected_outcomes.json", "r", encoding="utf-8") as _f:
    _EXPECTED_OUTCOMES = json.load(_f)

_SAMPLE_FILES = sorted(SAMPLE_DIR.glob("s*.json"))
_INVALID_FILES = sorted(SAMPLE_DIR.glob("invalid_*.json"))


@pytest.mark.parametrize("sample_path", _SAMPLE_FILES, ids=lambda p: p.name)
def test_subprocess_main_request_all_scenarios(sample_path: Path) -> None:
    """Invoke main.py --request via sys.executable for every valid, denied, and failed scenario."""
    with open(sample_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    exp = _EXPECTED_OUTCOMES[payload["request_id"]]

    proc = subprocess.run(
        [sys.executable, "main.py", "--request", str(sample_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"SMART CAMPUS AI - FINAL RESPONSE ({payload['request_id']})" in proc.stdout
    assert f"Final Status:     {exp['expected_status'].upper()}" in proc.stdout
    assert f"Modules Executed: {', '.join(exp['expected_modules_executed'])}" in proc.stdout


@pytest.mark.parametrize("invalid_path", _INVALID_FILES, ids=lambda p: p.name)
def test_subprocess_main_request_all_invalid_samples(invalid_path: Path) -> None:
    """Invoke main.py --request via sys.executable for every invalid sample payload."""
    with open(invalid_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    proc = subprocess.run(
        [sys.executable, "main.py", "--request", str(invalid_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"SMART CAMPUS AI - FINAL RESPONSE ({payload['request_id']})" in proc.stdout
    assert "Final Status:     INVALID" in proc.stdout
    assert "Modules Executed: Preprocessing, Response" in proc.stdout
