import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = "8667245c122324fda44af1d4966a770b9da7d947"
LP_SHA256 = "F22B67623DB176C8B168796EA5F4FD4DF81884694397148AF7B6E9DCB0680A64"
NBO_SHA256 = "488B469502B6D8E7674ADA0998DDAAE1E6F977F4F651CF3F6CC6DF0F4D31DEF0"


def _wsl_path(path: Path) -> str:
    """Translate a Windows path for the WSL bash launcher when on win32."""
    if sys.platform != "win32":
        return str(path)
    resolved = str(path.resolve())
    return f"/mnt/{resolved[0].lower()}{resolved[2:].replace(chr(92), '/')}"


def test_worker_shell_scripts_have_valid_bash_syntax():
    scripts = [
        ROOT / "scripts" / "setup_simg_worker.sh",
        ROOT / "scripts" / "start_simg_worker.sh",
    ]
    for script in scripts:
        result = subprocess.run(["bash", "-n", _wsl_path(script)], capture_output=True, text=True)
        diagnostic = (result.stdout + result.stderr).replace("\x00", "")
        if result.returncode and "E_ACCESSDENIED" in diagnostic:
            pytest.skip("WSL service is inaccessible in this Windows session")
        assert result.returncode == 0, result.stderr


def test_setup_script_pins_source_and_checkpoint_provenance():
    setup = (ROOT / "scripts" / "setup_simg_worker.sh").read_text(encoding="utf-8")

    assert UPSTREAM_COMMIT in setup
    assert LP_SHA256 in setup
    assert NBO_SHA256 in setup
    assert "gomesgroup/simg" in setup
    assert "RUN_SIMG_REAL=1" in setup
    assert 'CHECKPOINT_DIR="${SIMG_CHECKPOINT_DIR:-${RUNTIME_DIR}/checkpoints}"' in setup
    assert 'CHECKPOINT_DIR="${SOURCE_DIR}/simg/checkpoints"' not in setup
    assert "PYTHONDONTWRITEBYTECODE=1" in setup


def test_windows_wrappers_target_ubuntu_and_local_health_endpoint():
    setup = (ROOT / "scripts" / "setup_simg_wsl.ps1").read_text(encoding="utf-8")
    start = (ROOT / "scripts" / "start_simg_worker.ps1").read_text(encoding="utf-8")
    check = (ROOT / "scripts" / "check_simg_worker.ps1").read_text(encoding="utf-8")
    smoke = (ROOT / "scripts" / "smoke_simg_worker.ps1").read_text(encoding="utf-8")
    install_task = (ROOT / "scripts" / "install_simg_worker_task.ps1").read_text(encoding="utf-8")

    assert 'Distro = "Ubuntu"' in setup
    assert 'Distro = "Ubuntu"' in start
    assert "127.0.0.1:8765" in check
    assert "WindowStyle Hidden" in start
    assert "fostamatinib" in smoke.lower()
    assert "CC(=O)[O-].[Na+]" in smoke
    assert "Register-ScheduledTask" in install_task
