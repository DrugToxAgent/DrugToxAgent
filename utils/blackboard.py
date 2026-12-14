from __future__ import annotations
"""
File-backed blackboard for persistent agent communication and provenance tracking.

Each agent publishes structured results to disk; downstream services can query
recorded outputs or export a run snapshot. Every write is timestamped and
attributed for full auditability.

Boundary
--------
This module is for STRUCTURED DATA PERSISTENCE (JSON to disk).
For human-readable terminal logging and runtime execution records, use logger.py.

Thread safety
-------------
publish() may be called concurrently from parallel LangGraph agents
(e.g. Structure and Literature agents run simultaneously).
All write and read functions are guarded by threading.Lock.
"""

import json
import os
import threading
from datetime import datetime, timezone

# ── Topic constants ──────────────────────────────────────
# Always use these instead of raw strings to avoid silent mismatches.
TOPIC_STRUCTURE = "structure"
TOPIC_TOXICITY = "toxicity"
TOPIC_LITERATURE = "literature"
TOPIC_CONSENSUS = "consensus"
TOPIC_BIOISOSTERE = "bioisostere"
TOPIC_RESCUE = "rescue"
TOPIC_DEBATES = "debates"

TOPIC_ALL = (
    TOPIC_STRUCTURE,
    TOPIC_TOXICITY,
    TOPIC_LITERATURE,
    TOPIC_CONSENSUS,
    TOPIC_BIOISOSTERE,
    TOPIC_RESCUE,
    TOPIC_DEBATES,
)

_FILE_PATHS = {
    TOPIC_STRUCTURE: "data/blackboard/structure.json",
    TOPIC_TOXICITY: "data/blackboard/toxicity.json",
    TOPIC_LITERATURE: "data/blackboard/literature.json",
    TOPIC_CONSENSUS: "data/blackboard/consensus.json",
    TOPIC_BIOISOSTERE: "data/blackboard/bioisostere.json",
    TOPIC_RESCUE: "data/blackboard/rescue.json",
    TOPIC_DEBATES: "data/blackboard/debates.json",
}

json_dict = _FILE_PATHS

_lock = threading.Lock()


def _ensure_file(filepath: str) -> None:
    """Create directories and empty JSON file if they don't exist."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if not os.path.exists(filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({}, f)


def _read_json(filepath: str) -> dict:
    """Read a blackboard JSON file safely across UTF-8 and legacy locale files."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(filepath, "r", encoding="gb18030", errors="replace") as f:
            return json.load(f)


def publish(run_id: str, topic: str, payload: dict, agent: str):
    """
    Writes a payload to the blackboard under the given topic,
    tagged with the publishing agent's name and run ID.

    Must be thread-safe (concurrent calls from parallel agents).
    Use topic constants (TOPIC_*) instead of raw strings.
    """
    with _lock:
        timestamp = datetime.now(timezone.utc).isoformat()

        filepath = json_dict[topic]
        _ensure_file(filepath)

        data = _read_json(filepath)
        data.update({
            run_id: {
                "agent": agent,
                "data": payload,
                "timestamp": timestamp,
            }
        })
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        return


def query(topic: str, run_id: str | None = None) -> list[dict]:
    """
    Retrieves all entries published under a given topic,
    optionally filtered by run_id, ordered by publication time.
    """
    with _lock:
        filepath = json_dict[topic]
        _ensure_file(filepath)

        data = _read_json(filepath)
        output = []

        if run_id:
            output.append(data.get(run_id, {}).get("data"))
        else:
            for key in sorted(data.keys()):
                output.append(data.get(key, {}).get("data"))
        return output


def snapshot(run_id: str) -> dict:
    """
    Exports a complete snapshot of all blackboard topics for a given run,
    used for case study archival and reproducibility.
    """
    output = {}
    with _lock:
        for topic in TOPIC_ALL:
            filepath = json_dict[topic]
            _ensure_file(filepath)
            data = _read_json(filepath)
            output.update(data.get(run_id, {}).get("data", {}))

    return output
