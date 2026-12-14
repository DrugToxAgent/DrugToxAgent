"""Smoke tests for web/dev.py command parser."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from web import dev

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEV_SCRIPT = PROJECT_ROOT / "web" / "dev.py"


def test_dev_script_exists():
    assert DEV_SCRIPT.is_file()


def test_dev_help():
    """python web/dev.py --help should list commands."""
    result = subprocess.run(
        [sys.executable, str(DEV_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "dev" in result.stdout
    assert "backend" in result.stdout
    assert "frontend" in result.stdout
    assert "bake" in result.stdout
    assert "build" in result.stdout
    assert "serve" in result.stdout


def test_npm_command_resolves_windows_command_wrapper(monkeypatch):
    npm_cmd = r"C:\Program Files\nodejs\npm.CMD"
    monkeypatch.setattr(
        dev.shutil,
        "which",
        lambda name: npm_cmd if name == "npm.cmd" else None,
    )

    assert dev._npm_command("run", "dev") == [npm_cmd, "run", "dev"]
