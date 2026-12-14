"""
State definition for the DrugToxAgent LangGraph workflow.

Defines the state schema with:
  - typed sub-structures for IDE support and self-documentation
  - LangGraph reducers (``_merge_dicts`` / ``_add_lists`` / ``_dedup_list_by_key``) for accumulator fields
  - per-agent execution tracking for observability

Naming convention
-----------------
Types use PascalCase, fields use snake_case.
Types suffixed with "Record" are single-entry dicts (TypedDict).
Types suffixed with "Result" are dicts holding multiple sub-fields.
"""

from __future__ import annotations

import hashlib
import json
from typing import TypedDict, Annotated, Any, Literal, TypeVar, Callable, Mapping
try:
    from typing import NotRequired
except ImportError:
    from typing_extensions import NotRequired

# ═════════════════════════════════════════════════════════════════════════════
# Sub-types – each maps to a single logical entity
# ═════════════════════════════════════════════════════════════════════════════

# ── Execution metadata ─────────────────────────────────────────────────────

AgentExecStatus = Literal[
    "pending", "running", "completed", "failed", "skipped"
]

AgentName = Literal[
    "structure",
    "toxicity",
    "literature",
    "consensus",
    "rescue",
]


class AgentStatusRecord(TypedDict):
    """Execution status for a single agent node."""
    status: AgentExecStatus
    started_at: NotRequired[str]                # ISO-8601
    completed_at: NotRequired[str]              # ISO-8601
    retry_count: NotRequired[int]
    error: NotRequired[str]


class ErrorRecord(TypedDict):
    """Structured error entry recorded during workflow execution.

    Replaces the ambiguous dual-track (``error`` + ``errors``) pattern
    with a single accumulative channel.  Each entry records:
    - ``node``           — agent node where the error originated
    - ``message``        — human-readable description
    - ``exception_type`` — Python exception class name (for filtering)
    - ``is_fatal``       — ``True`` if the workflow should abort
    - ``timestamp``      — ISO-8601

    The ``Annotated[list, _add_lists]`` reducer in the parent state
    ensures that concurrent writes from parallel nodes are merged
    correctly (avoids ``INVALID_CONCURRENT_GRAPH_UPDATE``).
    """
    node: str
    message: str
    timestamp: str                  # ISO-8601
    exception_type: NotRequired[str]
    is_fatal: NotRequired[bool]
    rescue_iteration: NotRequired[int]


# ── Structure Agent ────────────────────────────────────────────────────────

class ToxicophoreMatch(TypedDict):
    """A single SMARTS-based structural alert match."""
    smarts: str
    name: str
    toxicity_type: str
    severity: Literal["high", "moderate", "low", "none"]
    atom_indices: NotRequired[list[int]]


class ConformerRecord(TypedDict):
    """A 3D conformer and its computed properties."""
    conformer_id: int
    energy: float                               # kcal/mol
    rmsd_to_first: NotRequired[float]           # RMSD to lowest-energy conformer (Å)
    features: NotRequired[dict[str, float]]


class DockingScoreRecord(TypedDict):
    """Molecular docking result against a target.

    Note: ``score`` values are in the native unit indicated by ``score_unit``
    and are NOT normalized.  Cross-target comparison requires unit conversion
    by the consumer.
    """
    target: str
    score: float
    pdb_id: NotRequired[str]
    score_unit: NotRequired[Literal["kcal/mol", "kJ/mol", "pKd", "pIC50", "score"]]
    binding_pose: NotRequired[str]              # Serialized pose (SDF / PDB block)


SimgStatus = Literal["ready", "error", "timeout", "unsupported", "unavailable"]


class SimgFigure(TypedDict):
    """Auditable PNG rendered by the isolated worker's reference plotter."""
    figure_id: Literal["interaction_matrix", "atomic_charge_graph", "element_simg_graph"]
    title: str
    mime_type: Literal["image/png"]
    data_base64: str
    byte_length: int
    sha256: str
    width: int
    height: int
    plotter: str


class SimgAnalysis(TypedDict, total=False):
    """JSON-only SIMG* evidence returned by the isolated WSL worker."""
    contract_version: str
    status: SimgStatus
    input_smiles: str
    canonical_smiles: str | None
    atoms: list[dict[str, Any]]
    connectivity: list[dict[str, Any]]
    figures: list[SimgFigure]
    runtime: dict[str, Any]
    provenance: dict[str, Any]
    warnings: list[str]
    errors: list[dict[str, Any]]
    timing: dict[str, float]


class StructureFeatures(TypedDict, total=False):
    """Molecular structure features extracted by the Structure Agent."""
    descriptors: dict[str, float]             # RDKit descriptors (MW, LogP, …)
    toxicophores: list[ToxicophoreMatch]       # SMARTS structural alerts
    conformers: list[ConformerRecord]          # 3D conformer ensemble
    docking_scores: list[DockingScoreRecord]   # Docking results
    simg_analysis: SimgAnalysis                # Non-scoring stereoelectronic evidence


# ── Toxicity Agent ─────────────────────────────────────────────────────────

class ToxicityPrediction(TypedDict):
    """Single endpoint prediction from one tool.

    Note:
        ``score`` is normalised to [0.0, 1.0] at ingestion so that
        predictions across tools (probability, p-value, IC50, …)
        share a common scale.  Raw values are preserved in ``details``.
    """
    endpoint: str                              # e.g. "DILI", "hERG", "Ames"
    tool: str                                  # e.g. "ADMETlab", "ProTox-3.0"
    risk: Literal["high", "moderate", "low", "inconclusive"]
    score: float                               # Normalised 0.0 – 1.0
    score_direction: NotRequired[Literal["higher_is_toxic", "lower_is_toxic"]]
    details: NotRequired[dict[str, Any]]


class AggregatedEndpointResult(TypedDict):
    """Multi-tool aggregation for a single toxicity endpoint.

    Computed by the Toxicity Agent after collecting all tool predictions;
    ``predictions`` preserves every raw prediction for auditability.
    """
    mean_score: float | None
    predictions: list[ToxicityPrediction]
    std_score: NotRequired[float]
    min_score: NotRequired[float]
    max_score: NotRequired[float]
    tool_count: NotRequired[int]
    agreement: NotRequired[Literal["high", "moderate", "low", "conflict"]]


# ── Literature Agent ───────────────────────────────────────────────────────

class LiteratureEvidence(TypedDict):
    """A single evidence record from literature or database mining."""
    source: str                                # "PubMed", "DrugBank", "PubChem", …
    title: str
    authors: NotRequired[list[str]]
    journal: NotRequired[str]
    year: NotRequired[int]
    pmid: NotRequired[str]
    doi: NotRequired[str]
    url: NotRequired[str]
    abstract: NotRequired[str]
    relevance_score: NotRequired[float]
    key_findings: NotRequired[list[str]]
    evidence_source: NotRequired[Literal["abstract", "full_text", "database", "llm_excerpt"]]
    evidence_section: NotRequired[str]
    extraction_status: NotRequired[Literal["extracted", "no_extractable_evidence"]]
    toxicity_mentions: NotRequired[dict[str, dict[str, Any]]]
    study_type: NotRequired[Literal["in_vitro", "in_vivo", "clinical", "review", "case_report", "unknown"]]
    evidence_level: NotRequired[Literal["high", "moderate", "low", "unavailable"]]


# ── Consensus Agent ────────────────────────────────────────────────────────

class ConflictRecord(TypedDict):
    """A detected conflict between evidence sources for one endpoint."""
    endpoint: str
    sources: list[AgentName]                   # Which agents disagreed
    summary: str
    resolution: NotRequired[str]
    resolved_by: NotRequired[str]              # Arbitrating LLM / method


class ArbitrationResult(TypedDict):
    """Output of the Swarm Consensus Agent arbitration phase."""
    endpoint_assessments: dict[str, dict[str, Any]]
    overall_assessment: str
    conflicts: list[ConflictRecord]
    evidence_summary: str


class FinalToxicityAssessment(TypedDict):
    """Final assessment produced after consensus."""
    verdict: Literal["toxic", "non-toxic", "inconclusive", "requires_modification", "equivocal"]
    clinical_verdict: NotRequired[Literal["toxic", "non-toxic", "inconclusive", "requires_modification", "equivocal"]]
    ecotox_verdict: NotRequired[Literal["high_risk", "moderate_risk", "low_risk", "not_assessed"]]
    ecotox_concern: NotRequired[bool]
    summary: str
    recommendation: NotRequired[str]
    highlighted_endpoints: NotRequired[list[str]]
    overall_risk_index: NotRequired[float]
    confidence: NotRequired[float]
    observed_toxicity_score: NotRequired[float]
    overall_probability: NotRequired[float]
    observed_toxicity_reduction: NotRequired[float]
    risk_evidence_status: NotRequired[Literal["available", "unavailable"]]
    reevaluation_candidate_smiles: NotRequired[str]
    overridden_by: NotRequired[str]


# ── Historical optimization replay contracts ───────────────────────────────

class BioisostereSuggestion(TypedDict):
    """A single bioisosteric replacement suggestion."""
    original_smiles: str
    replacement_smiles: str
    modification_site: NotRequired[str]
    rescue_iteration: NotRequired[int]                  # 1-based rescue round index
    operation: NotRequired[str]
    context_radius: NotRequired[int]
    database_path: NotRequired[str]
    protected_atoms: NotRequired[list[int]]
    estimated_toxicity_reduction: NotRequired[float]   # paired/model evidence only; never a generator prior
    toxicity_evidence: NotRequired[dict[str, Any]]
    generation_prior: NotRequired[dict[str, Any]]
    efficacy_preservation_score: NotRequired[float]    # deprecated; valid only with activity_evidence
    efficacy_evidence_type: NotRequired[Literal["activity_evidence", "structural_proxy", "unavailable"]]
    efficacy_evidence: NotRequired[dict[str, Any]]
    activity_evidence: NotRequired[dict[str, Any]]
    structural_retention_proxy: NotRequired[float]
    synthetic_accessibility: NotRequired[float]        # 1.0 (easy) – 10.0 (difficult)
    source: NotRequired[str]                           # e.g. "CReM", "KnownBioisostereLibrary", "BRICS"
    provenance: NotRequired[dict[str, Any]]
    external_scores: NotRequired[dict[str, Any]]
    rank_components: NotRequired[dict[str, Any]]
    final_rank_score: NotRequired[float]
    hard_filter_passed: NotRequired[bool]
    hard_filter_failures: NotRequired[list[str]]
    hard_filter_status: NotRequired[str]
    source_confidence: NotRequired[float]
    generation_metadata: NotRequired[dict[str, Any]]


class RescueSourceStatus(TypedDict):
    """Historical availability record retained for replay compatibility."""
    source: str
    status: Literal["disabled", "configured", "ok", "unavailable", "temporarily_unavailable"]
    message: NotRequired[str]
    detail: NotRequired[dict[str, Any]]


class RescueRoundEvaluation(TypedDict):
    """Historical re-evaluation record retained for replay compatibility."""
    rescue_iteration: int
    verdict: Literal["toxic", "non-toxic", "inconclusive", "requires_modification"]
    replacement_smiles: NotRequired[str]
    observed_toxicity_score: NotRequired[float]
    observed_toxicity_reduction: NotRequired[float]
    estimated_toxicity_reduction: NotRequired[float]
    efficacy_preservation_score: NotRequired[float]
    efficacy_evidence_type: NotRequired[Literal["activity_evidence", "structural_proxy", "unavailable"]]
    beam_size: NotRequired[int]
    evaluated_count: NotRequired[int]
    evaluation_status: NotRequired[Literal["re_evaluated", "unavailable"]]


# ── ADMETopt detox optimization contracts ────────────────────────────────────

SourceMode = Literal["manual_import", "experimental_http"]
SubjectRole = Literal["baseline", "candidate"]


class OptimizationCandidate(TypedDict):
    optimization_run_id: str
    candidate_id: str
    source_mode: SourceMode
    source_artifact_id: str
    admetopt_job_id: str | None
    admetopt_result_index: int
    parent_smiles: str
    parent_canonical_smiles: str
    candidate_smiles: str
    canonical_smiles: str
    replaceable_scaffold: str
    protected_substructures: list[str]
    protected_scaffold_source: str
    scaffold_retention: float | None
    parent_similarity: float | None
    qed: float | None
    sa_score: float | None
    admetopt_metadata: dict[str, Any]
    provenance: dict[str, Any]
    eligibility_status: str
    eligibility_failures: list[str]
    solubility: NotRequired[dict[str, Any]]


class SourcePredictionComponent(TypedDict):
    source_id: str
    canonical_endpoint: str
    component_id: str
    composite_raw_endpoints: Any
    alias_reduction: str | None
    status: str
    applicability_domain_status: str
    applicability_domain_evidence: Any
    raw_class_label: str | int | bool | None
    class_confidence: float | None
    raw_score_semantics: str
    raw_interpretation: Any
    reported_toxic_probability: float | None
    raw_value: Any
    raw_unit: str | None
    raw_payload_ref: str
    normalized_risk: float | None
    risk_transform_id: str
    exclusion_reason: str | None


class SourceContract(TypedDict):
    source_id: str
    provider_model_version: str
    adapter_contract_version: str
    route: str
    response_schema_hash: str
    raw_payload_ref: str


class StructureToxicityPredictionResult(TypedDict):
    optimization_run_id: str
    subject_id: str
    candidate_id: str | None
    evaluation_contract_hash: str
    evaluation_run_id: str
    subject_role: SubjectRole
    status: str
    requested_endpoints: list[str]
    predictions: list[SourcePredictionComponent]
    source_status: dict[str, dict[str, Any]]
    source_contracts: dict[str, SourceContract]
    out_of_domain_endpoints: list[str]
    errors: list[dict[str, Any]]


class PairedCandidateComparison(TypedDict):
    optimization_run_id: str
    candidate_id: str
    baseline_id: str
    evaluation_contract_hash: str
    status: str
    endpoint_comparisons: dict[str, dict[str, Any]]
    mandatory_coverage: float
    source_coverage: dict[str, Any]
    aggregate_disagreement: float
    comparison_failures: list[str]


class CandidateRankingResult(TypedDict):
    optimization_run_id: str
    candidate_id: str
    evaluation_contract_hash: str
    constraint_status: str
    constraint_violations: list[str]
    efficacy_evidence_type: str
    raw_objectives: dict[str, float | None]
    robust_objectives: dict[str, float | None]
    objective_uncertainty: dict[str, float | None]
    endpoint_evidence: dict[str, dict[str, Any]]
    desirabilities: dict[str, float]
    pareto_front: int | None
    weighted_geometric_utility: float | None
    crowding_distance: float | None
    final_rank: int | None
    portfolio_position: int | None
    portfolio_score: float | None
    decision_status: str
    solubility: NotRequired[dict[str, Any] | None]
    pareto_objective_names: NotRequired[list[str]]
    utility_objective_names: NotRequired[list[str]]
    utility_weights: NotRequired[dict[str, float]]
    log_utility_contributions: NotRequired[dict[str, float | None]]
    chemistry_audit: NotRequired[dict[str, float | None]]


def _stable_json_dumps(payload: Any) -> str:
    """Serialize nested data deterministically for run/policy hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_sha256(payload: Any) -> str:
    """Return a stable SHA-256 hash for strings, bytes, or JSON-like objects."""
    if isinstance(payload, bytes):
        data = payload
    elif isinstance(payload, str):
        data = payload.encode("utf-8")
    else:
        data = _stable_json_dumps(payload).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def build_candidate_id(
    parent_canonical_smiles: str,
    candidate_canonical_smiles: str,
) -> str:
    """Key a molecular parent-candidate pair independent of ADMETopt job identity."""
    return stable_sha256(
        f"{parent_canonical_smiles}\0{candidate_canonical_smiles}"
    )


def build_baseline_id(
    parent_canonical_smiles: str,
    evaluation_contract_hash: str,
) -> str:
    """Key the structure-only parent baseline for one evaluation contract."""
    return stable_sha256(
        f"{parent_canonical_smiles}\0{evaluation_contract_hash}"
    )


def build_optimization_run_id(
    source_mode: SourceMode,
    source_artifact_id: str,
    normalized_request: Mapping[str, Any] | dict[str, Any],
) -> str:
    """Key one ADMETopt source artifact or HTTP job plus normalized request."""
    return stable_sha256(
        {
            "source_mode": source_mode,
            "source_artifact_id": source_artifact_id,
            "normalized_request": dict(normalized_request),
        }
    )


def build_evaluation_run_id(
    optimization_run_id: str,
    subject_id: str,
    evaluation_contract_hash: str,
    subject_role: SubjectRole,
) -> str:
    """Key one isolated baseline/candidate toxicity evaluation."""
    return stable_sha256(
        {
            "optimization_run_id": optimization_run_id,
            "subject_id": subject_id,
            "evaluation_contract_hash": evaluation_contract_hash,
            "subject_role": subject_role,
        }
    )


def stable_policy_hash(policy_payload: Mapping[str, Any] | dict[str, Any]) -> str:
    """Hash a resolved ranking policy/config payload independent of key order."""
    return stable_sha256(dict(policy_payload))


# ═════════════════════════════════════════════════════════════════════════════
# Main workflow state
# ═════════════════════════════════════════════════════════════════════════════


K = TypeVar("K")
V = TypeVar("V")
T = TypeVar("T")                               # unconstrained — for _add_lists (list concat)
T_item = TypeVar("T_item", bound=Mapping[str, Any])  # dict-like — for _dedup_list_by_key (.get())


class _Clear(str):
    """Singleton sentinel: ``isinstance(update, _Clear)`` replaces dict-marker pattern.

    Using a class singleton instead of a marker-dict eliminates the
    theoretical risk of a legitimate update payload colliding with the
    sentinel. It subclasses ``str`` so LangGraph checkpoint serializers can
    persist pending clear writes during HITL or historical replay resumes.
    """
    _VALUE = "__DRUGTOX_CLEAR__"

    def __new__(cls):
        return str.__new__(cls, cls._VALUE)


CLEAR = _Clear()


def _merge_dicts(
    current: dict[K, V] | None,
    update: dict[K, V] | None,
) -> dict[K, V]:
    """Reducer: shallow-merge two dicts (update overwrites existing keys).

    Semantic contract: this is a *merge* reducer, not a replacement.  Nodes
    that only update specific keys can safely rely on other keys being
    preserved.  Changing this to a replacement semantic would break nodes
    that intentionally omit keys they don't own (including legacy replay updates
    that omit LITERATURE from ``agent_status``).
    """
    merged = dict(current) if current is not None else {}
    if update is not None:
        merged.update(update)
    return merged


def _is_clear_update(update: Any) -> bool:
    """Return whether a reducer update payload is the field-clear sentinel."""
    return isinstance(update, _Clear) or update == _Clear._VALUE


def _merge_clearable_dicts(
    current: dict[K, V] | None,
    update: Any,
) -> dict[K, V]:
    """Reducer: shallow-merge dicts, with explicit support for clearing."""
    if _is_clear_update(update):
        return {}
    return _merge_dicts(current, update)


def _dedup_list_by_key(
    *keys: str,
    fallback_keys: tuple[str, ...] | None = None,
) -> Callable[[list[T_item] | None, list[T_item] | None], list[T_item]]:
    """Return a LangGraph reducer that deduplicates list items by ``keys``.

    If an incoming item matches an existing item on every key, the existing
    item is **replaced** (last-write-wins for that key).  Otherwise the new
    item is appended.

    If any key value is ``None`` (e.g. an optional field like ``pmid`` that
    wasn't provided), the reducer falls back to ``fallback_keys`` (if
    provided).  When ``fallback_keys`` are given and all fallback key values
    are non-``None``, deduplication proceeds on the fallback tuple instead.
    If both primary and fallback keys contain ``None``, the item is
    **always appended** to avoid silent data loss from ``None`` collisions.

    Reference
    ---------
    LangGraph official ``add_logs`` pattern & ``add_messages`` built-in.
    """
    def _resolve_dedup_key(item: T_item) -> tuple | None:
        """Return the first usable dedup key tuple, or None if unusable."""
        primary = tuple(item.get(k) for k in keys)
        if None not in primary:
            return primary
        if fallback_keys:
            fb = tuple(item.get(k) for k in fallback_keys)
            if None not in fb:
                return fb
        return None

    def reducer(current: list[T_item] | None, update: list[T_item] | None) -> list[T_item]:
        if not current:
            current = []
        if not update:
            update = []
        id_to_idx: dict[tuple, int] = {}
        for idx, item in enumerate(current):
            key = _resolve_dedup_key(item)
            if key is not None:
                id_to_idx[key] = idx
        merged = list(current)
        for item in update:
            key = _resolve_dedup_key(item)
            if key is not None and key in id_to_idx:
                merged[id_to_idx[key]] = item
            else:
                merged.append(item)
                if key is not None:
                    id_to_idx[key] = len(merged) - 1
        return merged
    return reducer


def _dedup_list_by_key_with_clear(*keys: str) -> Callable[[list[T_item] | None, Any], list[T_item]]:
    """Return a dedup reducer that also supports an explicit clear sentinel."""
    dedup_reducer = _dedup_list_by_key(*keys)

    def reducer(current: list[T_item] | None, update: Any) -> list[T_item]:
        if _is_clear_update(update):
            return []
        return dedup_reducer(current, update)

    return reducer


def _add_lists(
    current: list[T] | None,
    update: list[T] | None,
) -> list[T]:
    """Reducer: concatenate two lists, handling None from uninitialised NotRequired fields."""
    if current is None:
        current = []
    if update is None:
        update = []
    return current + update


class DrugToxState(TypedDict):
    """
    Comprehensive state for the DrugToxAgent LangGraph workflow.

    The state is built up *progressively* as agents execute:
    fields from later agents are absent in early stages.
    Input fields (``run_id``, ``smiles``, ``drug_name``, ``target_endpoints``)
    are **Required** — set by the entry-point caller before the graph starts.
    All other fields are ``NotRequired``: the graph guarantees their presence
    through node-ordering constraints, but they are absent at initialisation.

    Fields whose values accumulate across nodes (e.g. multiple tools
    contributing predictions) use ``Annotated[T, reducer]`` so
    LangGraph's reducer merges them automatically.
    """

    # ── Input (must be set by the entry-point caller) ──────────────────
    run_id: str
    smiles: str
    drug_name: str
    target_endpoints: list[str]
    # Fast path: predict only ``target_endpoints`` and skip the fixed panel,
    # 3D/docking/SIMG structure optics, HITL review and optimization pipeline.
    target_only: NotRequired[bool]
    # Ablation switches (default True): RAG = external retrieval inside the
    # literature agent; consensus = conflict debate + fusion + assessment.
    rag_enabled: NotRequired[bool]
    consensus_enabled: NotRequired[bool]
    config: NotRequired[dict[str, Any]]
    optimization_context: NotRequired[dict[str, Any]]

    # ── Execution control & observability ──────────────────────────────
    agent_status: Annotated[NotRequired[dict[AgentName, AgentStatusRecord]], _merge_dicts]

    # ── Structure Agent (parallel node) ────────────────────────────────
    structure_features: NotRequired[StructureFeatures | None]

    # ── Toxicity Agent (parallel node) ─────────────────────────────────
    toxicity_predictions: Annotated[
        NotRequired[list[ToxicityPrediction]], _dedup_list_by_key_with_clear("endpoint", "tool")
    ]
    aggregated_predictions: Annotated[
        NotRequired[dict[str, AggregatedEndpointResult]], _merge_clearable_dicts
    ]
    toxicity_summary: NotRequired[dict[str, Any]]
    # Target-only fast path: one compact binary record per requested endpoint.
    target_predictions: NotRequired[list[dict[str, Any]]]
    # Named-parent reference evidence; never included in predictive averages.
    reference_evidence: NotRequired[list[dict[str, Any]]]
    reference_outputs: NotRequired[dict[str, dict[str, Any]]]

    # ── Literature Agent (parallel node) ───────────────────────────────
    literature_evidence: Annotated[
        NotRequired[list[LiteratureEvidence]], _dedup_list_by_key("pmid", fallback_keys=("title", "source"))
    ]
    # Endpoint-tagged quantitative evidence records for the literature
    # virtual-tool vote (LLM extracts; tools/literature_fusion scores).
    literature_quantitative_evidence: NotRequired[list[dict[str, Any]]]

    # ── Consensus Agent (sequential after parallel agents) ─────────────
    conflict_detected: NotRequired[bool]
    arbitration_result: NotRequired[ArbitrationResult]
    final_toxicity_assessment: NotRequired[FinalToxicityAssessment | None]
    # Primary quantitative output: per-endpoint fused scores (tools + literature
    # vote, strategy selected by the judge on conflict endpoints). Empty/absent
    # means tools-only aggregated_predictions are the quantitative layer.
    consensus_adjusted_predictions: NotRequired[dict[str, dict[str, Any]]]

    # ── Historical optimization fields (read-only replay compatibility) ──
    bioisostere_suggestions: Annotated[
        NotRequired[list[BioisostereSuggestion]], _dedup_list_by_key("original_smiles", "replacement_smiles", "rescue_iteration")
    ]
    rescue_source_statuses: Annotated[
        NotRequired[list[RescueSourceStatus]], _dedup_list_by_key("source")
    ]
    rescue_round_evaluations: Annotated[
        NotRequired[list[RescueRoundEvaluation]], _dedup_list_by_key("rescue_iteration")
    ]
    selected_candidate_smiles: NotRequired[str]
    selected_candidate: NotRequired[BioisostereSuggestion]
    selected_candidate_evaluation: NotRequired[RescueRoundEvaluation]
    selection_metadata: NotRequired[dict[str, Any]]

    # ── ADMETopt detox optimization (new Top-K path) ───────────────────
    detox_request: NotRequired[dict[str, Any]]
    admetopt_job: NotRequired[dict[str, Any]]
    optimization_run_id: NotRequired[str]
    evaluation_contract_hash: NotRequired[str]
    evaluation_contract_snapshot: NotRequired[dict[str, Any]]
    baseline_evaluation_status: NotRequired[str]
    policy_hash: NotRequired[str]
    config_hash: NotRequired[str]
    resolved_target_endpoints: NotRequired[list[str]]
    resolved_mandatory_endpoints: NotRequired[list[str]]
    ranking_group_weights_override: NotRequired[dict[str, float]]
    ranking_target_selection_audit: NotRequired[dict[str, Any]]
    optimization_candidates: Annotated[
        NotRequired[list[OptimizationCandidate]],
        _dedup_list_by_key("optimization_run_id", "candidate_id"),
    ]
    candidate_evaluation_cohort: NotRequired[list[OptimizationCandidate]]
    structure_toxicity_results: Annotated[
        NotRequired[list[StructureToxicityPredictionResult]],
        _dedup_list_by_key("evaluation_run_id"),
    ]
    paired_candidate_comparisons: Annotated[
        NotRequired[list[PairedCandidateComparison]],
        _dedup_list_by_key("optimization_run_id", "candidate_id", "evaluation_contract_hash"),
    ]
    candidate_ranking_results: Annotated[
        NotRequired[list[CandidateRankingResult]],
        _dedup_list_by_key("optimization_run_id", "candidate_id", "evaluation_contract_hash"),
    ]
    detox_ranking_diagnostics: NotRequired[dict[str, Any]]
    detox_ranking_audit: NotRequired[dict[str, Any]]
    solubility_audit: NotRequired[dict[str, Any]]

    # ── Audit (accumulated throughout) ─────────────────────────────────
    errors: Annotated[NotRequired[list[ErrorRecord]], _add_lists]
    warnings: Annotated[NotRequired[list[str]], _add_lists]
