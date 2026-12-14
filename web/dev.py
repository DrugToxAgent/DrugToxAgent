"""DrugToxAgent web platform launcher.

Usage:
    python web/dev.py dev
    python web/dev.py backend
    python web/dev.py frontend
    python web/dev.py bake --drug fostamatinib
    python web/dev.py build
    python web/dev.py serve
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "web" / "frontend"
BACKEND_APP = "web.backend.app:app"
BACKEND_PORT = "8000"


def _uvicorn_command(*extra: str) -> list[str]:
    return [sys.executable, "-m", "uvicorn", BACKEND_APP, *extra]


def _npm_command(*extra: str) -> list[str]:
    executable = shutil.which("npm.cmd") or shutil.which("npm")
    if executable is None:
        raise FileNotFoundError("npm executable was not found on PATH")
    return [executable, *extra]


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def cmd_backend() -> int:
    """Run the FastAPI backend with reload enabled."""
    return subprocess.call(
        _uvicorn_command("--reload", "--port", BACKEND_PORT),
        cwd=str(ROOT),
    )


def cmd_frontend() -> int:
    """Run the frontend dev server when Plan 2 has created it."""
    if not FRONTEND_DIR.is_dir():
        print("[frontend] web/frontend/ not found. Plan 2 creates it.")
        return 1
    return subprocess.call(_npm_command("run", "dev"), cwd=str(FRONTEND_DIR))


def cmd_dev() -> int:
    """Run backend and frontend in parallel during local development."""
    print("[dev] Starting backend on :8000")
    backend = subprocess.Popen(
        _uvicorn_command("--reload", "--port", BACKEND_PORT),
        cwd=str(ROOT),
    )

    frontend: subprocess.Popen[bytes] | None = None
    if FRONTEND_DIR.is_dir():
        print("[dev] Starting frontend on :5173")
        frontend = subprocess.Popen(_npm_command("run", "dev"), cwd=str(FRONTEND_DIR))
    else:
        print("[dev] web/frontend/ not found. Running backend only.")

    try:
        while backend.poll() is None and (frontend is None or frontend.poll() is None):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[dev] Shutting down...")
    finally:
        _terminate(backend)
        if frontend is not None:
            _terminate(frontend)

    return 0


def cmd_bake(drug: str | None, drugs: str | None, endpoints: str, force: bool) -> int:
    """Run the bake CLI through the project Python executable."""
    command = [sys.executable, "scripts/bake_cases.py"]
    if drug:
        command.extend(["--drug", drug])
    if drugs:
        command.extend(["--drugs", drugs])
    if endpoints:
        command.extend(["--endpoints", endpoints])
    if force:
        command.append("--force")
    return subprocess.call(command, cwd=str(ROOT))


def cmd_build() -> int:
    """Build the frontend when Plan 2 has created it."""
    if not FRONTEND_DIR.is_dir():
        print("[build] web/frontend/ not found. Plan 2 creates it.")
        return 1
    return subprocess.call(_npm_command("run", "build"), cwd=str(FRONTEND_DIR))


def cmd_serve() -> int:
    """Build the frontend, then serve the backend without reload."""
    build_rc = cmd_build()
    if build_rc != 0:
        return build_rc
    return subprocess.call(
        _uvicorn_command("--host", "0.0.0.0", "--port", BACKEND_PORT),
        cwd=str(ROOT),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="web.dev",
        description="DrugToxAgent web platform launcher",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("dev", help="run backend and frontend in parallel")
    subcommands.add_parser("backend", help="run FastAPI backend only")
    subcommands.add_parser("frontend", help="run frontend dev server only")

    bake = subcommands.add_parser("bake", help="bake case JSON via real analysis")
    bake_input = bake.add_mutually_exclusive_group(required=True)
    bake_input.add_argument("--drug", help="single drug name or SMILES")
    bake_input.add_argument("--drugs", help="comma-separated drug names or SMILES strings")
    bake.add_argument("--endpoints", default="DILI,hERG,Ames")
    bake.add_argument("--force", action="store_true", help="overwrite existing case JSON")

    subcommands.add_parser("build", help="build frontend assets")
    subcommands.add_parser("serve", help="build frontend and serve backend")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "dev":
        return cmd_dev()
    if args.command == "backend":
        return cmd_backend()
    if args.command == "frontend":
        return cmd_frontend()
    if args.command == "bake":
        return cmd_bake(args.drug, args.drugs, args.endpoints, args.force)
    if args.command == "build":
        return cmd_build()
    if args.command == "serve":
        return cmd_serve()

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
