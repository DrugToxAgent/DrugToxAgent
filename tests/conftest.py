"""
Shared pytest fixtures for DrugToxAgent tests.
"""
import pathlib
import os
import sys

import pytest

os.environ.setdefault("NCBI_EMAIL", "drugtoxagent-tests@example.org")

# Ensure project root is on sys.path for all tests.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _reset_blackboard():
    """Clear the blackboard before each test to avoid state leakage."""
    try:
        from utils.blackboard import _STORE
        _STORE.clear()
    except Exception:
        pass
