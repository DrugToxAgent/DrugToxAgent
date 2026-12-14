"""Path and runtime configuration for the web backend."""
from __future__ import annotations

from pathlib import Path

# Project root (web/backend/ -> web/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = PROJECT_ROOT / "data" / "cases"
BLACKBOARD_DIR = PROJECT_ROOT / "data" / "blackboard"
STATIC_DIST = PROJECT_ROOT / "web" / "static" / "dist"

# Dev CORS origin (Vite dev server)
DEV_CORS_ORIGIN = "http://localhost:5173"

# Default FastAPI port
BACKEND_PORT = 8000
