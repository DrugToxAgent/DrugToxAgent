#!/usr/bin/env python
"""Scheme 3 (方案三): Offline Frozen-Panel Replay & Ablation Pipeline for DrugToxAgent.

Eliminates external toxicity-API HTTP-429 dropouts and tool-coverage drift across
ablation arms by:
  1. ``harvest``: Pooling valid ``"live"`` predictions for the 4 toxicity tools
     (ADMETlab 3.0, DeepToxLab, ProTox-3.0, toxCSM) from existing server/local
     ``report.json`` runs (read-only), re-standardizing via
     ``format_prediction_results(..., target_only=True)``, and computing RDKit
     descriptors + SMARTS toxicophore alerts once per molecule.
  2. ``run``: Replaying ``consensus`` (w/o Consensus), ``literature`` (w/o Literature),
     and ``full`` (Full DrugToxAgent with upgraded Literature + Consensus) on the
     identical frozen 4-tool panel, with disk-cached literature I/O, global RPM
     rate-limiting, resumable checkpoints, and ``1104/collect_results.py``-compatible
     ``report.json`` / ``task.json`` / ``meta.json`` outputs.
  3. ``evaluate``: Computing per-repeat and ``mean±std`` metrics (Accuracy,
     Specificity, Sensitivity, Precision, AUCROC, AUPR, F1, BalanceACC, Time(min))
     matching ``1104/stats_common.py`` plus debate & fusion diagnostic rates.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import socket
import statistics
import sys
import threading
import time
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.ablation import tool_only_assessment_node  # noqa: E402
from agents.consensus_agent import consensus_agent_node  # noqa: E402
from agents.literature_agent import literature_agent_node  # noqa: E402
from agents.structure_agent import light_structure_agent_node  # noqa: E402
from main import format_report, load_config  # noqa: E402
from utils.chemistry_utils import canonicalize_smiles  # noqa: E402
from tools.toxicity_tools import format_prediction_results  # noqa: E402
from utils.tool_cache import read_tool_cache, write_tool_cache  # noqa: E402

logger = logging.getLogger("scheme3_frozen_ablation")

BENCHMARK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Carcinogenicity", "Carcinogenicity.csv", "carcinogenicity"),
    ("Cardiotoxicity", "Cardiotoxicity.csv", "hERG"),
    ("Hepatotoxicity", "Hepatotoxicity.csv", "DILI"),
    ("Mutagenicity", "Mutagenicity.csv", "Ames"),
    ("Respiratory", "Respiratory.csv", "respiratory_toxicity"),
)
DATASET_TO_ENDPOINT: dict[str, str] = {ds: ep for ds, _fn, ep in BENCHMARK_SPECS}
DATASET_TO_FILENAME: dict[str, str] = {ds: fn for ds, fn, _ep in BENCHMARK_SPECS}
PREDICTOR_TOOLS: tuple[str, ...] = (
    "ADMETlab 3.0",
    "DeepToxLab",
    "ProTox-3.0",
    "toxCSM",
)

LABEL_COLUMN = "Toxicity Value"
CORE_METRICS = [
    "Accuracy",
    "Specificity",
    "Sensitivity",
    "Precision",
    "AUCROC",
    "AUPR",
    "F1",
    "BalanceACC",
]
METRICS = [*CORE_METRICS, "Time(min)"]
ENDPOINT_SYNONYMS = {
    "dili": {"dili", "hepatotoxicity"},
    "hepatotoxicity": {"hepatotoxicity", "dili"},
    "ames": {"ames", "ames_mutagenicity"},
    "herg": {"herg", "herg_i", "herg_ii", "herg_iii"},
    "respiratory_toxicity": {"respiratory_toxicity", "respiratory_disease"},
}


# ═══════════════════════════════════════════════════════════════════════
# Rate limiting wrapper for LLMClient
# ═══════════════════════════════════════════════════════════════════════

class _GlobalRPMLimiter:
    """Thread-safe minimum-interval limiter across concurrent workers."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                wait_s = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                wait_s = 0.0
                self._next_allowed = now + self.min_interval
        if wait_s > 0:
            time.sleep(wait_s)


_INSTALLED_RPM_LIMITER: _GlobalRPMLimiter | None = None
_ORIGINAL_CHAT_COMPLETION = None


def install_global_rpm_limiter(rpm: float) -> None:
    """Wrap ``LLMClient._chat_completion`` with a global RPM throttle."""
    global _INSTALLED_RPM_LIMITER, _ORIGINAL_CHAT_COMPLETION
    if not rpm or rpm <= 0:
        return
    import models.llm_client as llm_mod

    _INSTALLED_RPM_LIMITER = _GlobalRPMLimiter(rpm)
    if _ORIGINAL_CHAT_COMPLETION is None:
        _ORIGINAL_CHAT_COMPLETION = llm_mod.LLMClient._chat_completion

        def _throttled_chat_completion(self, messages, temperature, max_tokens, json_mode):
            if _INSTALLED_RPM_LIMITER is not None:
                _INSTALLED_RPM_LIMITER.acquire()
            return _ORIGINAL_CHAT_COMPLETION(self, messages, temperature, max_tokens, json_mode)

        llm_mod.LLMClient._chat_completion = _throttled_chat_completion


# ═══════════════════════════════════════════════════════════════════════
# CSV & JSON utilities
# ═══════════════════════════════════════════════════════════════════════

def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def _variants(endpoint: str) -> set[str]:
    base = _norm(endpoint)
    return {base} | ENDPOINT_SYNONYMS.get(base, set())


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return None if math.isnan(val) else val


def _label_column(fieldnames: Iterable[str]) -> str:
    names = list(fieldnames)
    if LABEL_COLUMN in names:
        return LABEL_COLUMN
    for name in names:
        if "label" in name.lower() or "toxicity" in name.lower() or "value" in name.lower():
            return name
    return names[-1] if names else ""


def _smiles_column(fieldnames: Iterable[str]) -> str:
    for name in fieldnames:
        if "smiles" in str(name).lower():
            return str(name)
    return ""


def _name_column(fieldnames: Iterable[str]) -> str:
    for name in fieldnames:
        low = str(name).strip().lower()
        if low in {"name", "drug", "drug_name", "compound"}:
            return str(name)
    return ""


def _canon_key(smiles: str) -> str:
    raw = (smiles or "").strip()
    if not raw:
        return ""
    try:
        canon = canonicalize_smiles(raw)
        return canon or raw
    except Exception:
        return raw


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def _ensure_splits_for_dataset(
    dataset: str,
    splits_dir: Path | None,
    benchmarks_dir: Path,
    out_splits_dir: Path,
    rows_per_shard: int = 72,
    seed: int = 20261031,
) -> list[tuple[int, Path]]:
    """Discover existing ``<Dataset>_s<k>.csv`` shards or create deterministic stratified shards."""
    if splits_dir and splits_dir.exists():
        pattern = re.compile(rf"^{re.escape(dataset)}_s(\d+)\.csv$", re.IGNORECASE)
        matched: list[tuple[int, Path]] = []
        for item in splits_dir.iterdir():
            if item.is_file():
                m = pattern.match(item.name)
                if m:
                    matched.append((int(m.group(1)), item))
        if matched:
            matched.sort(key=lambda x: x[0])
            return matched

    bench_csv = benchmarks_dir / DATASET_TO_FILENAME[dataset]
    if not bench_csv.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {bench_csv}")

    fieldnames, rows = _read_csv_rows(bench_csv)
    n_shards = max(1, math.ceil(len(rows) / max(1, rows_per_shard)))
    label_col = _label_column(fieldnames)

    rng = random.Random(f"{seed}:{dataset}")
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[str(row.get(label_col, "")).strip()].append(row)
    shards: list[list[dict[str, str]]] = [[] for _ in range(n_shards)]
    cursor = 0
    for lbl in sorted(by_label):
        bucket = list(by_label[lbl])
        rng.shuffle(bucket)
        for row in bucket:
            shards[cursor % n_shards].append(row)
            cursor += 1

    out_splits_dir.mkdir(parents=True, exist_ok=True)
    created: list[tuple[int, Path]] = []
    for idx, shard_rows in enumerate(shards, start=1):
        shard_path = out_splits_dir / f"{dataset}_s{idx}.csv"
        with shard_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(shard_rows)
        created.append((idx, shard_path))
    return created


# ═══════════════════════════════════════════════════════════════════════
# Subcommand 1: HARVEST frozen 4-tool panel + RDKit structure features
# ═══════════════════════════════════════════════════════════════════════

def _harvest_predictions_from_report_item(
    report: dict[str, Any],
    live_pool: dict[str, dict[str, dict[str, dict[str, Any]]]],
    known_names: dict[str, str],
) -> None:
    """Extract live per-tool endpoint predictions from one saved molecule report."""
    if not isinstance(report, dict):
        return
    raw_smiles = str(report.get("smiles") or "").strip()
    if not raw_smiles:
        return
    ckey = _canon_key(raw_smiles)
    if not ckey:
        return

    dname = str(report.get("drug_name") or "").strip()
    if dname and ckey not in known_names:
        known_names[ckey] = dname

    tox = report.get("toxicity")
    if not isinstance(tox, dict):
        return

    mol_tools = live_pool.setdefault(ckey, {})
    for ep_key, entry in tox.items():
        if not isinstance(entry, dict) or entry.get("compatibility_alias_for"):
            continue
        for pred in entry.get("predictions") or []:
            if not isinstance(pred, dict):
                continue
            tool = str(pred.get("tool") or "").strip()
            if tool not in PREDICTOR_TOOLS:
                continue
            details = pred.get("details") if isinstance(pred.get("details"), dict) else {}
            status = str(details.get("tool_status") or pred.get("status") or "").strip().lower()
            if status != "live":
                continue
            canonical_ep = str(pred.get("endpoint") or ep_key).strip()
            if not canonical_ep:
                continue
            raw_ep = str(details.get("raw_endpoint") or canonical_ep).strip()
            value = details.get("value")
            if value is None and isinstance(pred.get("score"), (int, float)):
                value = pred.get("score")
            unit = details.get("unit") or "probability"
            label = details.get("label") or pred.get("risk")
            payload: dict[str, Any] = {
                "label": label,
                "value": value,
                "unit": unit,
                "raw_endpoint": raw_ep,
            }
            if pred.get("confidence") is not None:
                payload["confidence"] = pred.get("confidence")
            if details.get("raw_prediction") is not None:
                payload["raw_prediction"] = details.get("raw_prediction")
            if details.get("raw_interpretation") is not None:
                payload["interpretation"] = details.get("raw_interpretation")
            if details.get("note") is not None:
                payload["note"] = details.get("note")
            if details.get("composite_raw_endpoints") is not None:
                payload["composite_raw_endpoints"] = details.get("composite_raw_endpoints")
            if details.get("alias_reduction") is not None:
                payload["alias_reduction"] = details.get("alias_reduction")
            if details.get("applicability_domain_status") is not None:
                payload["applicability_domain_status"] = details.get("applicability_domain_status")
            if details.get("applicability_domain_evidence") is not None:
                payload["applicability_domain_evidence"] = details.get("applicability_domain_evidence")

            tool_map = mol_tools.setdefault(tool, {})
            existing = tool_map.get(canonical_ep)
            if existing is None or (
                isinstance(pred.get("score"), (int, float))
                and float(pred.get("score")) > float(existing.get("_harvest_score", -1.0))
            ):
                payload["_harvest_score"] = (
                    float(pred.get("score")) if isinstance(pred.get("score"), (int, float)) else 0.0
                )
                tool_map[canonical_ep] = payload


def _scan_source_runs(
    source_paths: list[Path],
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], dict[str, str], int]:
    """Read-only scan of existing ``report.json`` files (directories or single JSON files)."""
    live_pool: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    known_names: dict[str, str] = {}
    files_scanned = 0

    report_files: list[Path] = []
    for src in source_paths:
        if not src.exists():
            logger.warning("Source path does not exist, skipping: %s", src)
            continue
        if src.is_file() and src.suffix.lower() == ".json":
            report_files.append(src)
        elif src.is_dir():
            report_files.extend(sorted(src.rglob("report.json")))

    for rfile in report_files:
        data = _load_json(rfile)
        if isinstance(data, list):
            files_scanned += 1
            for item in data:
                _harvest_predictions_from_report_item(item, live_pool, known_names)
        elif isinstance(data, dict):
            files_scanned += 1
            _harvest_predictions_from_report_item(data, live_pool, known_names)

    return live_pool, known_names, files_scanned


def _build_raw_tool_results_for_molecule(
    smiles: str,
    mol_tools: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    raw_results: list[dict[str, Any]] = []
    for tool_name in PREDICTOR_TOOLS:
        ep_preds = mol_tools.get(tool_name)
        if ep_preds:
            raw_results.append(
                {
                    "tool": tool_name,
                    "input_smiles": smiles,
                    "canonical_smiles": smiles,
                    "status": "live",
                    "endpoint_predictions": deepcopy(ep_preds),
                    "warnings": [],
                }
            )
        else:
            raw_results.append(
                {
                    "tool": tool_name,
                    "input_smiles": smiles,
                    "canonical_smiles": smiles,
                    "status": "unavailable",
                    "endpoint_predictions": {},
                    "warnings": [f"{tool_name} not present in frozen historical pool"],
                }
            )
    return raw_results


def cmd_harvest(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks_dir = Path(args.benchmarks_dir).resolve()
    splits_dir = Path(args.splits_dir).resolve() if args.splits_dir else None
    source_paths = [Path(p).resolve() for p in (args.source_runs or [])]

    print(f"[harvest] Scanning {len(source_paths)} source path(s) read-only...", file=sys.stderr)
    live_pool, known_names, files_scanned = _scan_source_runs(source_paths)
    print(
        f"[harvest] Scanned {files_scanned} report JSON file(s); "
        f"harvested live predictions for {len(live_pool)} unique molecules.",
        file=sys.stderr,
    )

    selected_datasets = set(args.datasets or [ds for ds, _, _ in BENCHMARK_SPECS])
    generated_splits_dir = out_dir / "splits"
    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_runs": [str(p) for p in source_paths],
        "report_files_scanned": files_scanned,
        "unique_molecules_in_pool": len(live_pool),
        "datasets": {},
    }

    structure_cache: dict[str, dict[str, Any]] = {}

    for dataset, _fname, endpoint in BENCHMARK_SPECS:
        if dataset not in selected_datasets:
            continue
        shards = _ensure_splits_for_dataset(
            dataset=dataset,
            splits_dir=splits_dir,
            benchmarks_dir=benchmarks_dir,
            out_splits_dir=generated_splits_dir,
            rows_per_shard=args.rows_per_shard,
        )
        if args.max_shards and args.max_shards > 0:
            shards = shards[: args.max_shards]

        ds_total = 0
        ds_scored = 0
        tool_hit_counts = {t: 0 for t in PREDICTOR_TOOLS}
        ds_out = out_dir / dataset
        ds_out.mkdir(parents=True, exist_ok=True)

        for shard_id, shard_csv in shards:
            fieldnames, rows = _read_csv_rows(shard_csv)
            if args.max_rows_per_shard and args.max_rows_per_shard > 0:
                rows = rows[: args.max_rows_per_shard]
            smiles_col = _smiles_column(fieldnames)
            label_col = _label_column(fieldnames)
            name_col = _name_column(fieldnames)

            frozen_rows: list[dict[str, Any]] = []
            for row_idx, row in enumerate(rows):
                raw_smi = (row.get(smiles_col) or "").strip() if smiles_col else ""
                canon_smi = _canon_key(raw_smi)
                truth = (row.get(label_col) or "").strip() if label_col else ""
                csv_name = (row.get(name_col) or "").strip() if name_col else ""
                drug_name = csv_name or known_names.get(canon_smi, "")

                mol_tools = live_pool.get(canon_smi, {})
                if args.fill_missing_live and canon_smi and len(mol_tools) < len(PREDICTOR_TOOLS):
                    from agents.toxicity_agent import _run_toxicity_tools_parallel

                    live_res = _run_toxicity_tools_parallel(
                        smiles=canon_smi,
                        drug_name=drug_name,
                        requested_endpoints=[endpoint],
                        run_id=f"harvest_{dataset}_s{shard_id}_{row_idx}",
                        config={},
                        structure_only_mode=True,
                        target_only=True,
                    )
                    mol_tools = dict(mol_tools)
                    for item in live_res:
                        tname = str(item.get("tool") or "")
                        if tname in PREDICTOR_TOOLS and item.get("status") == "live":
                            ep_map = item.get("endpoint_predictions") or {}
                            if ep_map:
                                mol_tools.setdefault(tname, {}).update(deepcopy(ep_map))

                raw_tool_results = _build_raw_tool_results_for_molecule(canon_smi, mol_tools)
                formatted = format_prediction_results(
                    raw_tool_results,
                    requested_endpoints=[endpoint],
                    target_only=True,
                    binary_threshold=args.threshold,
                )

                if canon_smi not in structure_cache:
                    sf_out = light_structure_agent_node({"smiles": canon_smi})
                    structure_cache[canon_smi] = sf_out.get("structure_features") or {
                        "descriptors": {},
                        "toxicophores": [],
                        "conformers": [],
                        "docking_scores": [],
                    }
                structure_features = structure_cache[canon_smi]

                tpreds = formatted.get("target_predictions") or []
                has_score = bool(tpreds and isinstance(tpreds[0].get("score"), (int, float)))
                ds_total += 1
                if has_score:
                    ds_scored += 1
                votes = (tpreds[0].get("tool_votes") or {}) if tpreds else {}
                for tname in PREDICTOR_TOOLS:
                    if tname in votes:
                        tool_hit_counts[tname] += 1

                frozen_rows.append(
                    {
                        "row_index": row_idx,
                        "raw_smiles": raw_smi,
                        "smiles": canon_smi,
                        "drug_name": drug_name,
                        "label": int(truth) if truth in {"0", "1"} else None,
                        "endpoint": endpoint,
                        "structure_features": structure_features,
                        "toxicity_predictions": formatted.get("toxicity_predictions", []),
                        "aggregated_predictions": formatted.get("aggregated_predictions", {}),
                        "toxicity_summary": formatted.get("toxicity_summary", {}),
                        "target_predictions": tpreds,
                    }
                )

            shard_payload = {
                "dataset": dataset,
                "shard": shard_id,
                "endpoint": endpoint,
                "csv": str(shard_csv),
                "rows": len(frozen_rows),
                "threshold": args.threshold,
                "records": frozen_rows,
            }
            _atomic_write_json(ds_out / f"s{shard_id}.json", shard_payload)

        manifest["datasets"][dataset] = {
            "endpoint": endpoint,
            "shards": len(shards),
            "rows": ds_total,
            "scored_rows": ds_scored,
            "panel_coverage": round(ds_scored / ds_total, 6) if ds_total else 0.0,
            "per_tool_voting_rows": tool_hit_counts,
        }
        print(
            f"[harvest] {dataset:<16} shards={len(shards):>3} rows={ds_total:>5} "
            f"scored={ds_scored:>5} ({(100.0 * ds_scored / max(1, ds_total)):.2f}%) "
            f"votes={tool_hit_counts}",
            file=sys.stderr,
        )

    _atomic_write_json(out_dir / "harvest_manifest.json", manifest)
    print(f"[harvest] Manifest written to {out_dir / 'harvest_manifest.json'}", file=sys.stderr)
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Subcommand 2: RUN frozen-panel replay across arms & repeats
# ═══════════════════════════════════════════════════════════════════════

def _run_one_frozen_record(
    rec: dict[str, Any],
    *,
    arm: str,
    dataset: str,
    shard: int,
    repeat: int,
    model_tag: str,
    config: dict[str, Any],
    tool_cache_dir: str | None,
    cache_lit_per_repeat: bool,
) -> dict[str, Any]:
    """Execute one molecule on the frozen 4-tool + structure panel for ``arm``."""
    endpoint = str(rec.get("endpoint") or DATASET_TO_ENDPOINT.get(dataset, ""))
    smiles = str(rec.get("smiles") or "")
    drug_name = str(rec.get("drug_name") or "")
    run_id = f"s3_{arm}_{dataset}_s{shard}_r{repeat}_{rec.get('row_index', 0)}"

    state: dict[str, Any] = {
        "run_id": run_id,
        "smiles": smiles,
        "drug_name": drug_name,
        "target_endpoints": [endpoint],
        "target_only": True,
        "rag_enabled": arm == "full",
        "consensus_enabled": arm != "consensus",
        "config": config,
        "structure_features": deepcopy(rec.get("structure_features") or {}),
        "toxicity_predictions": deepcopy(rec.get("toxicity_predictions") or []),
        "aggregated_predictions": deepcopy(rec.get("aggregated_predictions") or {}),
        "toxicity_summary": deepcopy(rec.get("toxicity_summary") or {}),
        "target_predictions": deepcopy(rec.get("target_predictions") or []),
        "literature_evidence": [],
        "literature_quantitative_evidence": [],
    }

    if arm == "consensus":
        # --no-consensus: direct tools-only assessment, zero LLM calls
        cons_update = tool_only_assessment_node(state)
        state.update(cons_update)
    elif arm == "literature":
        # --no-literature: no literature retrieval/vote; upgraded Consensus active
        cons_update = consensus_agent_node(state)
        state.update(cons_update)
    elif arm == "full":
        lit_update: dict[str, Any] | None = None
        lit_cache_key = [model_tag, endpoint.lower(), f"r{repeat}", smiles]
        if cache_lit_per_repeat and tool_cache_dir and smiles:
            cached_lit = read_tool_cache("s3_lit_extract", lit_cache_key, cache_dir=tool_cache_dir)
            if isinstance(cached_lit, dict) and "literature_evidence" in cached_lit:
                lit_update = deepcopy(cached_lit)
        if lit_update is None:
            lit_update = literature_agent_node(state) or {}
            if cache_lit_per_repeat and tool_cache_dir and smiles:
                write_tool_cache(
                    "s3_lit_extract",
                    lit_cache_key,
                    {
                        "literature_evidence": lit_update.get("literature_evidence", []),
                        "literature_quantitative_evidence": lit_update.get(
                            "literature_quantitative_evidence", []
                        ),
                    },
                    cache_dir=tool_cache_dir,
                )
        state.update(lit_update)
        cons_update = consensus_agent_node(state)
        state.update(cons_update)
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    report = format_report(state)
    report["input_type"] = "smiles"

    arb = state.get("arbitration_result") or {}
    conflicts = arb.get("conflicts") if isinstance(arb, dict) else []
    tpred = (state.get("target_predictions") or [{}])[0]
    report["consensus_diagnostics"] = {
        "arm": arm,
        "conflict_detected": bool(state.get("conflict_detected", False)),
        "inter_tool_conflict": any(
            isinstance(c, dict) and bool(c.get("inter_tool_conflict"))
            for c in (conflicts or [])
        ),
        "overall_assessment": arb.get("overall_assessment") if isinstance(arb, dict) else None,
        "selected_by": tpred.get("selected_by"),
        "fusion_strategy": tpred.get("fusion_strategy"),
        "basis": tpred.get("basis"),
        "quant_lit_records": len(state.get("literature_quantitative_evidence") or []),
    }
    return report


def _execute_shard_task(
    *,
    frozen_shard_path: Path,
    runs_dir: Path,
    arm: str,
    repeat: int,
    model_tag: str,
    config: dict[str, Any],
    tool_cache_dir: str | None,
    cache_lit_per_repeat: bool,
    row_workers: int,
    resume: bool,
) -> dict[str, Any]:
    shard_data = _load_json(frozen_shard_path)
    if not isinstance(shard_data, dict):
        raise RuntimeError(f"Invalid frozen shard JSON: {frozen_shard_path}")

    dataset = str(shard_data["dataset"])
    shard = int(shard_data["shard"])
    endpoint = str(shard_data["endpoint"])
    records = list(shard_data.get("records") or [])
    csv_path = str(shard_data.get("csv") or "")
    n_rows = len(records)

    work_dir = runs_dir / arm / dataset / f"s{shard}_r{repeat}"
    report_path = work_dir / "report.json"
    task_path = work_dir / "task.json"
    meta_path = work_dir / "meta.json"

    if resume and report_path.exists() and meta_path.exists():
        existing_meta = _load_json(meta_path) or {}
        existing_rep = _load_json(report_path)
        if existing_meta.get("returncode") == 0 and isinstance(existing_rep, list) and len(existing_rep) == n_rows:
            return {"status": "skipped_resume", "arm": arm, "dataset": dataset, "shard": shard, "repeat": repeat}

    work_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    task_payload = {
        "dataset": dataset,
        "model": model_tag,
        "ablation": arm,
        "shard": shard,
        "repeat": repeat,
        "csv": csv_path,
        "endpoints": endpoint,
        "mode": "target_only",
        "rows": n_rows,
        "host": host,
        "pipeline": "scheme3_frozen_panel",
    }
    _atomic_write_json(task_path, task_payload)

    start_epoch = int(time.time())
    t0 = time.monotonic()
    ordered_reports: list[dict[str, Any] | None] = [None] * n_rows
    rc = 0

    eff_workers = 1 if arm == "consensus" else max(1, int(row_workers))
    if eff_workers == 1:
        for idx, rec in enumerate(records):
            try:
                ordered_reports[idx] = _run_one_frozen_record(
                    rec,
                    arm=arm,
                    dataset=dataset,
                    shard=shard,
                    repeat=repeat,
                    model_tag=model_tag,
                    config=config,
                    tool_cache_dir=tool_cache_dir,
                    cache_lit_per_repeat=cache_lit_per_repeat,
                )
            except Exception as exc:
                logger.error("Row failed (%s %s s%d r%d row %d): %s", arm, dataset, shard, repeat, idx, exc)
                ordered_reports[idx] = {"smiles": rec.get("smiles"), "drug_name": rec.get("drug_name"), "error": str(exc)}
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            fut_map = {
                pool.submit(
                    _run_one_frozen_record,
                    rec,
                    arm=arm,
                    dataset=dataset,
                    shard=shard,
                    repeat=repeat,
                    model_tag=model_tag,
                    config=config,
                    tool_cache_dir=tool_cache_dir,
                    cache_lit_per_repeat=cache_lit_per_repeat,
                ): (idx, rec)
                for idx, rec in enumerate(records)
            }
            for fut in as_completed(fut_map):
                idx, rec = fut_map[fut]
                try:
                    ordered_reports[idx] = fut.result()
                except Exception as exc:
                    logger.error("Row failed (%s %s s%d r%d row %d): %s", arm, dataset, shard, repeat, idx, exc)
                    ordered_reports[idx] = {"smiles": rec.get("smiles"), "drug_name": rec.get("drug_name"), "error": str(exc)}

    final_reports = [r if isinstance(r, dict) else {"error": "missing_row_output"} for r in ordered_reports]
    end_epoch = max(start_epoch, int(time.time()))
    elapsed_s = max(0, int(round(time.monotonic() - t0)))

    _atomic_write_json(report_path, final_reports)
    meta_payload = {
        "dataset": dataset,
        "ablation": arm,
        "shard": shard,
        "repeat": repeat,
        "rows": n_rows,
        "returncode": rc,
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "seconds": elapsed_s,
        "host": host,
    }
    _atomic_write_json(meta_path, meta_payload)
    return {
        "status": "ok",
        "arm": arm,
        "dataset": dataset,
        "shard": shard,
        "repeat": repeat,
        "rows": n_rows,
        "seconds": elapsed_s,
    }


def cmd_run(args: argparse.Namespace) -> int:
    frozen_dir = Path(args.frozen_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)

    prev_cache_env = os.environ.get("DRUGTOX_TOOL_CACHE_DIR")
    tool_cache_dir: str | None = None
    if args.tool_cache_dir:
        cache_path = Path(args.tool_cache_dir).resolve()
        cache_path.mkdir(parents=True, exist_ok=True)
        tool_cache_dir = str(cache_path)
        os.environ["DRUGTOX_TOOL_CACHE_DIR"] = tool_cache_dir

    try:
        return _cmd_run_inner(args, frozen_dir, runs_dir, tool_cache_dir)
    finally:
        if args.tool_cache_dir:
            if prev_cache_env is None:
                os.environ.pop("DRUGTOX_TOOL_CACHE_DIR", None)
            else:
                os.environ["DRUGTOX_TOOL_CACHE_DIR"] = prev_cache_env


def _cmd_run_inner(
    args: argparse.Namespace,
    frozen_dir: Path,
    runs_dir: Path,
    tool_cache_dir: str | None,
) -> int:

    if args.rpm_limit and args.rpm_limit > 0:
        install_global_rpm_limiter(args.rpm_limit)

    cfg = load_config(Path(args.config) if args.config else None)
    cfg.setdefault("toxicity", {})["target_only"] = True
    cfg["toxicity"]["binary_threshold"] = args.threshold

    # Build task list either from --plan-tsv/--task-id (SLURM array) or CLI filters
    tasks: list[tuple[str, Path, int]] = []
    if args.plan_tsv:
        plan_lines = [
            ln.strip()
            for ln in Path(args.plan_tsv).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if args.task_id is not None:
            idx = int(args.task_id) - 1
            if idx < 0 or idx >= len(plan_lines):
                raise SystemExit(f"--task-id {args.task_id} out of range 1..{len(plan_lines)}")
            plan_lines = [plan_lines[idx]]
        for ln in plan_lines:
            parts = ln.split("\t")
            dataset, shard_str, rep_str = parts[0], parts[1], parts[2]
            arm = parts[6] if len(parts) >= 7 else args.arms[0]
            shard_file = frozen_dir / dataset / f"s{int(shard_str)}.json"
            tasks.append((arm, shard_file, int(rep_str)))
    else:
        selected_datasets = set(args.datasets or [ds for ds, _, _ in BENCHMARK_SPECS])
        shard_filter = set(args.shards) if args.shards else None
        for arm in args.arms:
            for dataset, _, _ in BENCHMARK_SPECS:
                if dataset not in selected_datasets:
                    continue
                ds_dir = frozen_dir / dataset
                if not ds_dir.exists():
                    continue
                shard_files = sorted(
                    ds_dir.glob("s*.json"),
                    key=lambda p: int(re.sub(r"\D+", "", p.stem) or "0"),
                )
                for sfile in shard_files:
                    sid = int(re.sub(r"\D+", "", sfile.stem) or "0")
                    if shard_filter and sid not in shard_filter:
                        continue
                    for rep in args.repeats:
                        tasks.append((arm, sfile, int(rep)))

    if not tasks:
        raise SystemExit(f"No frozen shard tasks found under {frozen_dir}")

    print(
        f"[run] Executing {len(tasks)} shard-repeat task(s) | model={args.model} "
        f"| workers={args.workers} | rpm_limit={args.rpm_limit}",
        file=sys.stderr,
    )

    done_count = 0
    for arm, sfile, rep in tasks:
        res = _execute_shard_task(
            frozen_shard_path=sfile,
            runs_dir=runs_dir,
            arm=arm,
            repeat=rep,
            model_tag=args.model,
            config=cfg,
            tool_cache_dir=tool_cache_dir,
            cache_lit_per_repeat=not args.no_lit_extract_cache,
            row_workers=args.workers,
            resume=args.resume,
        )
        done_count += 1
        print(
            f"[run {done_count}/{len(tasks)}] {res['arm']:<10} {res['dataset']:<16} "
            f"s{res['shard']}_r{res['repeat']} -> {res['status']} "
            f"({res.get('seconds', 0)}s)",
            file=sys.stderr,
        )
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Subcommand 3: EVALUATE (100% 1104/stats_common.py compatible + diagnostics)
# ═══════════════════════════════════════════════════════════════════════

def score_for(report: dict[str, Any], endpoint: str) -> tuple[float | None, str]:
    """Exact priority chain matching ``1104/stats_common.py``."""
    if not isinstance(report, dict):
        return None, "invalid_report"
    if report.get("error"):
        return None, "row_error"

    targets = report.get("target_predictions")
    if isinstance(targets, list):
        for item in targets:
            if isinstance(item, dict):
                score = _number(item.get("score"))
                if score is not None:
                    return score, "target_predictions"

    wanted = _variants(endpoint)
    toxicity = report.get("toxicity")
    if isinstance(toxicity, dict):
        for key, entry in toxicity.items():
            if not (isinstance(entry, dict) and _norm(key) in wanted):
                continue
            tool_count = entry.get("tool_count")
            has_vote = not (
                isinstance(tool_count, (int, float))
                and not isinstance(tool_count, bool)
                and tool_count < 1
            )
            if has_vote:
                for key_name in ("endpoint_score", "mean_score"):
                    score = _number(entry.get(key_name))
                    if score is not None:
                        return score, f"toxicity.{key_name}"

    summary = report.get("toxicity_summary")
    endpoints = summary.get("endpoints") if isinstance(summary, dict) else None
    if isinstance(endpoints, dict):
        for key, entry in endpoints.items():
            if isinstance(entry, dict) and _norm(key) in wanted:
                score = _number(entry.get("endpoint_score"))
                if score is not None:
                    return score, "toxicity_summary.endpoint_score"
    return None, "no_score"


def auc_roc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    values = sorted(pos + neg)
    ranks: dict[float, float] = {}
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and values[end + 1] == values[index]:
            end += 1
        ranks[values[index]] = (index + 1 + end + 1) / 2.0
        index = end + 1
    rank_sum = sum(ranks[value] for value in pos)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def aupr(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    ranked = sorted(
        [(score, 1) for score in pos] + [(score, 0) for score in neg],
        key=lambda item: item[0],
        reverse=True,
    )
    total_pos = len(pos)
    tp = fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    index = 0
    while index < len(ranked):
        score = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == score:
            if ranked[index][1] == 1:
                tp += 1
            else:
                fp += 1
            index += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
    return average_precision


def compute_metrics(pairs: list[tuple[int, int, float]]) -> dict[str, Any]:
    tp = sum(1 for truth, pred, _ in pairs if pred == 1 and truth == 1)
    fp = sum(1 for truth, pred, _ in pairs if pred == 1 and truth == 0)
    tn = sum(1 for truth, pred, _ in pairs if pred == 0 and truth == 0)
    fn = sum(1 for truth, pred, _ in pairs if pred == 0 and truth == 1)
    n = tp + fp + tn + fn

    accuracy = (tp + tn) / n if n else None
    sensitivity = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    precision = tp / (tp + fp) if (tp + fp) else None
    if precision is None or sensitivity is None:
        f1 = None
    elif precision + sensitivity == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * sensitivity / (precision + sensitivity)
    balanced = (
        (sensitivity + specificity) / 2
        if sensitivity is not None and specificity is not None
        else None
    )

    positives = [prob for truth, _, prob in pairs if truth == 1]
    negatives = [prob for truth, _, prob in pairs if truth == 0]
    return {
        "N": n,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": accuracy,
        "Specificity": specificity,
        "Sensitivity": sensitivity,
        "Precision": precision,
        "AUCROC": auc_roc(positives, negatives),
        "AUPR": aupr(positives, negatives),
        "F1": f1,
        "BalanceACC": balanced,
    }


def _mean_std(values: Iterable[float | None]) -> tuple[float | None, float | None]:
    usable = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not usable:
        return None, None
    mean = statistics.fmean(usable)
    std = statistics.stdev(usable) if len(usable) > 1 else 0.0
    return mean, std


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def _format_pm(mean: float | None, std: float | None, digits: int = 3) -> str:
    if mean is None:
        return "nan"
    return f"{mean:.{digits}f}±{(std or 0.0):.{digits}f}"


def _load_labels_for_task(
    task: dict[str, Any],
    frozen_dir: Path | None,
    root_dir: Path,
) -> list[str]:
    csv_raw = str(task.get("csv") or "").strip()
    if csv_raw:
        cand = Path(csv_raw)
        if not cand.is_absolute():
            cand = root_dir / cand
        if cand.exists():
            fieldnames, rows = _read_csv_rows(cand)
            lcol = _label_column(fieldnames)
            return [str(r.get(lcol, "")).strip() for r in rows] if lcol else []

    if frozen_dir is not None:
        dataset = str(task.get("dataset") or "")
        shard = int(task.get("shard") or 0)
        fshard = frozen_dir / dataset / f"s{shard}.json"
        fdata = _load_json(fshard)
        if isinstance(fdata, dict):
            return [
                str(r.get("label")) if r.get("label") in {0, 1, "0", "1"} else ""
                for r in (fdata.get("records") or [])
            ]
    return []


def cmd_evaluate(args: argparse.Namespace) -> int:
    runs_dirs = [Path(p).resolve() for p in args.runs_dir]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir = Path(args.frozen_dir).resolve() if args.frozen_dir else None
    root_dir = Path(args.root).resolve()

    task_dirs = sorted({p.parent for rdir in runs_dirs for p in rdir.rglob("task.json")})
    if not task_dirs:
        raise SystemExit(f"No task.json found under {[str(p) for p in runs_dirs]}")

    pairs_by_run: dict[tuple[str, str, str, str, int], list[tuple[int, int, float]]] = defaultdict(list)
    rows_by_run: dict[tuple[str, str, str, str, int], int] = defaultdict(int)
    spans_by_run: dict[tuple[str, str, str, str, int], list[tuple[int, int]]] = defaultdict(list)
    diag_by_run: dict[tuple[str, str, str, str, int], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )

    for tdir in task_dirs:
        task = _load_json(tdir / "task.json") or {}
        meta = _load_json(tdir / "meta.json") or {}
        reports = _load_json(tdir / "report.json")

        model = str(task.get("model") or "default")
        ablation = str(task.get("ablation") or "full")
        dataset = str(task.get("dataset") or "unknown")
        mode = str(task.get("mode") or "target_only")
        repeat = int(task.get("repeat") or 1)
        endpoint = str(task.get("endpoints") or DATASET_TO_ENDPOINT.get(dataset, ""))

        if args.dataset and dataset != args.dataset:
            continue
        if args.model and model != args.model:
            continue
        if args.ablation and ablation != args.ablation:
            continue

        key = (model, ablation, dataset, mode, repeat)
        s_ep, e_ep = meta.get("start_epoch"), meta.get("end_epoch")
        if isinstance(s_ep, int) and isinstance(e_ep, int):
            spans_by_run[key].append((s_ep, e_ep))

        labels = _load_labels_for_task(task, frozen_dir, root_dir)
        rows_by_run[key] += len(labels)
        if not isinstance(reports, list) or meta.get("returncode") not in (0, None):
            continue

        for idx in range(min(len(labels), len(reports))):
            truth_raw = labels[idx]
            if truth_raw not in {"0", "1"}:
                continue
            rep = reports[idx] if isinstance(reports[idx], dict) else {}
            score, _src = score_for(rep, endpoint)
            if score is not None:
                pairs_by_run[key].append((int(truth_raw), 1 if score >= args.threshold else 0, score))

            diag = rep.get("consensus_diagnostics") or {}
            dcounts = diag_by_run[key]
            dcounts["total"] += 1
            if diag.get("conflict_detected") or rep.get("arbitration"):
                dcounts["conflict"] += 1
            if diag.get("inter_tool_conflict"):
                dcounts["inter_tool_conflict"] += 1
            if diag.get("overall_assessment") == "debate_resolved":
                dcounts["debate_resolved"] += 1
            if diag.get("selected_by") == "judge":
                dcounts["judge_selected"] += 1
            if diag.get("basis") == "fused_tools_plus_literature":
                dcounts["lit_vote"] += 1

    per_run: list[dict[str, Any]] = []
    for key in sorted(pairs_by_run):
        model, ablation, dataset, mode, repeat = key
        m = compute_metrics(pairs_by_run[key])
        total_rows = rows_by_run.get(key, 0)
        windows = spans_by_run.get(key, [])
        minutes = ((max(e for _, e in windows) - min(s for s, _ in windows)) / 60.0) if windows else 0.0
        dcounts = diag_by_run[key]
        denom = max(1, dcounts.get("total", 0))
        per_run.append(
            {
                "model": model,
                "ablation": ablation,
                "dataset": dataset,
                "mode": mode,
                "repeat": repeat,
                "rows": total_rows,
                "coverage": m["N"] / total_rows if total_rows else None,
                **{k: m[k] for k in CORE_METRICS},
                "Time(min)": minutes,
                "ConflictRate": dcounts.get("conflict", 0) / denom,
                "InterToolConflictRate": dcounts.get("inter_tool_conflict", 0) / denom,
                "DebateResolvedRate": dcounts.get("debate_resolved", 0) / denom,
                "JudgeSelectedRate": dcounts.get("judge_selected", 0) / denom,
                "LitVoteRate": dcounts.get("lit_vote", 0) / denom,
            }
        )

    run_fields = [
        "model",
        "ablation",
        "dataset",
        "mode",
        "repeat",
        "rows",
        "coverage",
        *METRICS,
        "ConflictRate",
        "InterToolConflictRate",
        "DebateResolvedRate",
        "JudgeSelectedRate",
        "LitVoteRate",
    ]
    with (out_dir / "per_run.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields, lineterminator="\n")
        writer.writeheader()
        for rec in per_run:
            writer.writerow(
                {
                    k: (_fmt(rec.get(k)) if isinstance(rec.get(k), float) else rec.get(k))
                    for k in run_fields
                }
            )

    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in per_run:
        grouped[(rec["model"], rec["ablation"], rec["dataset"], rec["mode"])].append(rec)

    summary_rows: list[dict[str, Any]] = []
    diag_Fields = [
        "ConflictRate",
        "InterToolConflictRate",
        "DebateResolvedRate",
        "JudgeSelectedRate",
        "LitVoteRate",
    ]
    summary_json: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": args.threshold,
        "metrics": {},
    }

    for (model, ablation, dataset, mode), recs in sorted(grouped.items()):
        row: dict[str, Any] = {
            "model": model,
            "ablation": ablation,
            "dataset": dataset,
            "mode": mode,
            "Runs": len(recs),
        }
        detail: dict[str, Any] = {"runs": len(recs)}
        for metric in [*METRICS, *diag_Fields]:
            mean, std = _mean_std(r.get(metric) for r in recs)
            row[metric] = _format_pm(mean, std)
            detail[metric] = {"mean": mean, "std": std}
        summary_rows.append(row)
        summary_json["metrics"].setdefault(dataset, {}).setdefault(ablation, {})[model] = detail

    summary_fields = ["model", "ablation", "dataset", "mode", "Runs", *METRICS, *diag_Fields]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    _atomic_write_json(out_dir / "summary.json", summary_json)

    print("=" * 124)
    print(
        f"{'model':<8}{'ablation':<12}{'dataset':<16}{'Runs':>4}  "
        f"{'AUCROC':>14}  {'AUPR':>14}  {'F1':>14}  {'BalanceACC':>14}  {'ConflictRate':>14}  {'LitVoteRate':>14}"
    )
    print("-" * 124)
    for row in summary_rows:
        print(
            f"{row['model']:<8}{row['ablation']:<12}{row['dataset']:<16}{row['Runs']:>4}  "
            f"{row['AUCROC']:>14}  {row['AUPR']:>14}  {row['F1']:>14}  {row['BalanceACC']:>14}  "
            f"{row['ConflictRate']:>14}  {row['LitVoteRate']:>14}"
        )
    print("=" * 124)
    print(f"[evaluate] Written: {out_dir / 'per_run.csv'}, {out_dir / 'summary.csv'}, {out_dir / 'summary.json'}")
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Subcommand 4: MAKE-PLAN (generate SLURM array TSV plan for Scheme 3)
# ═══════════════════════════════════════════════════════════════════════

def cmd_make_plan(args: argparse.Namespace) -> int:
    frozen_dir = Path(args.frozen_dir).resolve()
    out_tsv = Path(args.out_tsv).resolve()
    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    selected_datasets = set(args.datasets or [ds for ds, _, _ in BENCHMARK_SPECS])
    lines: list[str] = []
    for arm in args.arms:
        for rep in args.repeats:
            for dataset, _, endpoint in BENCHMARK_SPECS:
                if dataset not in selected_datasets:
                    continue
                ds_dir = frozen_dir / dataset
                if not ds_dir.exists():
                    continue
                shard_files = sorted(
                    ds_dir.glob("s*.json"),
                    key=lambda p: int(re.sub(r"\D+", "", p.stem) or "0"),
                )
                for sfile in shard_files:
                    sid = int(re.sub(r"\D+", "", sfile.stem) or "0")
                    shard_meta = _load_json(sfile) or {}
                    csv_ref = shard_meta.get("csv") or f"splits/{dataset}_s{sid}.csv"
                    lines.append(f"{dataset}\t{sid}\t{rep}\t{csv_ref}\t{endpoint}\t1\t{arm}")

    out_tsv.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"[make-plan] Wrote {len(lines)} tasks to {out_tsv}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # harvest
    p_harv = sub.add_parser("harvest", help="Harvest clean frozen 4-tool + RDKit panels from historical runs")
    p_harv.add_argument("--source-runs", action="append", default=[], help="Repeatable directory or report.json path")
    p_harv.add_argument("--splits-dir", default="", help="Optional existing splits dir (e.g. 1104/splits)")
    p_harv.add_argument("--benchmarks-dir", default=str(PROJECT_ROOT / "data" / "benchmarks"))
    p_harv.add_argument("--out-dir", required=True, help="Output directory for frozen_panels")
    p_harv.add_argument("--datasets", nargs="*", default=None)
    p_harv.add_argument("--rows-per-shard", type=int, default=72)
    p_harv.add_argument("--max-shards", type=int, default=0)
    p_harv.add_argument("--max-rows-per-shard", type=int, default=0)
    p_harv.add_argument("--threshold", type=float, default=0.5)
    p_harv.add_argument("--fill-missing-live", action="store_true", help="Query live toxicity APIs for unharvested molecules")

    # make-plan
    p_plan = sub.add_parser("make-plan", help="Generate SLURM array plan TSV for frozen panels")
    p_plan.add_argument("--frozen-dir", required=True)
    p_plan.add_argument("--out-tsv", required=True)
    p_plan.add_argument("--arms", nargs="+", default=["consensus", "literature", "full"])
    p_plan.add_argument("--repeats", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p_plan.add_argument("--datasets", nargs="*", default=None)

    # run
    p_run = sub.add_parser("run", help="Replay ablation arms on frozen panels with rate-limit control")
    p_run.add_argument("--frozen-dir", required=True)
    p_run.add_argument("--runs-dir", required=True)
    p_run.add_argument("--tool-cache-dir", default="", help="Shared disk cache dir for PubMed/EuropePMC/PubChem/ChEMBL")
    p_run.add_argument("--arms", nargs="+", default=["consensus", "literature", "full"], choices=["consensus", "literature", "full"])
    p_run.add_argument("--repeats", nargs="+", type=int, default=[1])
    p_run.add_argument("--datasets", nargs="*", default=None)
    p_run.add_argument("--shards", nargs="*", type=int, default=None)
    p_run.add_argument("--plan-tsv", default="", help="Optional plan TSV for SLURM array execution")
    p_run.add_argument("--task-id", type=int, default=None, help="1-based row index in --plan-tsv")
    p_run.add_argument("--model", default="zhipu")
    p_run.add_argument("--config", default="")
    p_run.add_argument("--threshold", type=float, default=0.5)
    p_run.add_argument("--workers", type=int, default=2, help="Per-shard molecule concurrency")
    p_run.add_argument("--rpm-limit", type=float, default=45.0, help="Per-process LLM RPM throttle (0 to disable)")
    p_run.add_argument("--no-lit-extract-cache", action="store_true")
    p_run.add_argument("--resume", action="store_true", default=True)
    p_run.add_argument("--no-resume", dest="resume", action="store_false")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Compute mean±std metrics + Consensus diagnostics")
    p_eval.add_argument("--runs-dir", action="append", required=True)
    p_eval.add_argument("--out-dir", required=True)
    p_eval.add_argument("--frozen-dir", default="")
    p_eval.add_argument("--root", default=str(PROJECT_ROOT))
    p_eval.add_argument("--threshold", type=float, default=0.5)
    p_eval.add_argument("--dataset", default=None)
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--ablation", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "harvest":
        return cmd_harvest(args)
    if args.command == "make-plan":
        return cmd_make_plan(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
