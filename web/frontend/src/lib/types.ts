export type Verdict = "toxic" | "non-toxic" | "inconclusive" | "requires_modification" | "equivocal";

export type RiskLevel = "high" | "moderate" | "low" | "inconclusive";

export type SolubilityIntentDecision = "enabled" | "disabled" | "unclear" | "manual";

export interface SolubilityIntentAudit {
  prompt_id: string;
  prompt?: Record<string, unknown>;
  model: string;
  raw_response: unknown;
  structured_response: Record<string, unknown> | null;
  manual_fallback: boolean;
  fallback_reason: string | null;
  attempts?: SolubilityIntentAudit[];
  manual_decision?: "enabled" | "disabled";
}

export interface SolubilityIntentResponse {
  decision: SolubilityIntentDecision;
  audit: SolubilityIntentAudit;
}

export interface AnalyzeResponse {
  run_id: string;
  status_url: string;
  stream_url: string;
}

export interface CaseMeta {
  case_id: string;
  drug_name: string;
  smiles: string;
  target_endpoints: string[];
  verdict: Verdict;
  top_score: number;
  computed_at: string;
  run_id: string;
  phase: "replay" | "live";
}

export interface ToxicophoreMatch {
  smarts: string;
  name: string;
  toxicity_type: string;
  severity: "high" | "moderate" | "low" | "none";
  atom_indices?: number[];
}

export interface ToxicityPrediction {
  endpoint: string;
  tool: string;
  risk: RiskLevel;
  score: number;
  score_direction?: string;
  confidence?: number;
  details?: Record<string, unknown>;
}

export interface ToxicityReferenceEvidence {
  endpoint?: string;
  raw_endpoint?: string;
  canonical_endpoint?: string;
  tool?: string;
  status?: string;
  source?: string;
  label?: string;
  title?: string;
  value?: unknown;
  unit?: string;
  confidence?: number | string;
  note?: string;
  summary?: string;
  url?: string;
  pmid?: string;
  PMID?: string;
  doi?: string;
  DOI?: string;
  [key: string]: unknown;
}

export interface ToxicityAggregationComponent {
  endpoint?: string;
  tool?: string;
  source?: string;
  score?: number;
  probability?: number;
  weight?: number;
  label?: string;
  status?: string;
  source_status?: string;
  raw_route?: string;
  [key: string]: unknown;
}

export interface AggregatedToxicityPrediction {
  endpoint?: string;
  canonical_endpoint?: string;
  display_name?: string;
  label?: string;
  category?: string;
  endpoint_class?: "primary" | "secondary_human" | "ecotox" | "unknown" | string;
  endpoint_weight?: number;
  mean_score?: number;
  probability?: number;
  risk_level?: RiskLevel | string;
  confidence?: string;
  confidence_label?: string;
  confidence_score?: number;
  tool_count?: number;
  source_status?: string;
  raw_route?: string;
  components?: ToxicityAggregationComponent[];
  predictions?: ToxicityPrediction[];
  tool_specific_predictions?: ToxicityPrediction[];
  reference_evidence?: ToxicityReferenceEvidence[];
  warnings?: string[];
  errors?: string[];
  [key: string]: unknown;
}

export interface LiteratureEvidence {
  source: string;
  title: string;
  pmid?: string;
  PMID?: string;
  doi?: string;
  DOI?: string;
  year?: number;
  summary?: string;
  abstract?: string;
  stance?: string;
  direction?: string;
  key_findings?: string[];
  evidence_level?: "high" | "moderate" | "low" | "unavailable";
}

export interface BioisostereSuggestion {
  original_smiles: string;
  replacement_smiles: string;
  replacement_name?: string;
  note?: string | null;
  modification_site?: string | null;
  estimated_toxicity_reduction?: number;
  toxicity_reduction?: number;
  predicted_toxicity_reduction?: number;
  efficacy_preservation_score?: number;
  efficacy_score?: number;
  preservation_score?: number;
  tanimoto_similarity?: number;
  synthetic_accessibility?: number;
  source?: string;
  rescue_iteration?: number;
  validation?: {
    new_toxicophores?: number;
    mw?: number;
    logp?: number;
    lipinski_violations?: number;
    [key: string]: unknown;
  };
}

export interface ArbitrationResult {
  endpoint_assessments?: Record<string, Record<string, unknown>>;
  conflicts?: Array<{
    endpoint: string;
    sources: string[];
    summary: string;
    resolution?: string;
    resolved_by?: string;
  }>;
  overall_assessment?: string;
  evidence_summary?: string;
}

export interface FinalToxicityAssessment {
  verdict: Verdict;
  clinical_verdict?: Verdict;
  ecotox_verdict?: "high_risk" | "moderate_risk" | "low_risk" | "not_assessed";
  ecotox_concern?: boolean;
  summary: string;
  recommendation?: string;
  overall_risk_index?: number;
  confidence?: number;
  /** @deprecated use overall_risk_index */
  observed_toxicity_score?: number;
  /** @deprecated use overall_risk_index */
  overall_probability?: number;
  risk_score?: number;
}

export interface DrugToxState {
  run_id: string;
  smiles: string;
  drug_name: string;
  target_endpoints: string[];
  config?: Record<string, unknown>;
  agent_status?: Record<
    string,
    {
      status?: string;
      started_at?: string | null;
      completed_at?: string | null;
      retry_count?: number;
    }
  >;
  structure_features?: {
    descriptors?: Record<string, number>;
    toxicophores?: ToxicophoreMatch[];
    conformers?: unknown[];
    docking_scores?: Array<Record<string, unknown>>;
    simg_analysis?: SimgAnalysis;
  };
  toxicity_predictions?: ToxicityPrediction[];
  aggregated_predictions?: Record<string, AggregatedToxicityPrediction>;
  // Fused quantitative layer (tools + literature vote) produced by the
  // Consensus Agent; absent in older replays and when fusion is disabled.
  consensus_adjusted_predictions?: Record<
    string,
    {
      endpoint: string;
      fused_score: number;
      strategy: string;
      selected_by: "judge" | "default";
      raw_mean_score: number;
      tool_scores: number[];
      literature_vote: {
        tool: string;
        score: number;
        risk: string;
        dominant_tier: string;
        vote_multiplier: number;
        tool_consensus: number;
      } | null;
    }
  >;
  reference_evidence?: ToxicityReferenceEvidence[];
  literature_evidence?: LiteratureEvidence[];
  // Endpoint-tagged quantitative records extracted from literature; input
  // to the fusion layer above.
  literature_quantitative_evidence?: Array<{
    endpoint: string;
    evidence_type: string;
    value: number | null;
    unit: string | null;
    negated: boolean;
    pmid: string | null;
    quote: string;
  }>;
  arbitration_result?: ArbitrationResult | null;
  final_toxicity_assessment?: FinalToxicityAssessment | null;
  bioisostere_suggestions?: BioisostereSuggestion[];
  optimization_context?: Record<string, unknown>;
  solubility_audit?: SolubilityRunAudit | null;
  detox_ranking_audit?: Record<string, unknown>;
  candidate_ranking_results?: DetoxRankingRow[];
  errors?: Array<{ node: string; message: string }>;
  warnings?: string[];
}

export interface TimelineEntry {
  agent: string;
  t0: number;
  t1: number;
  status: string;
}

export interface DebateMatrix {
  endpoints: string[];
  advocates: string[];
  cells: Record<
    string,
    Record<
      string,
      {
        score: number;
        ev: number;
        sp: number;
        cv: number;
      }
    >
  >;
}

export interface ConflictNarrative {
  endpoint: string;
  advocates: { for: string[]; against: string[] };
  summary: string;
  ruling: string;
  rationale: string;
}

export interface DebateRound {
  round: number;
  phase: string;
  advocates?: Array<{ agent: string; stance?: string; argument?: string }>;
  outcome?: string;
  verdict?: string;
  overall_confidence?: number;
  endpoint_assessments?: Record<string, unknown>;
}

export interface CaseDerived {
  molecule_svg_original: string;
  molecule_svg_highlighted: string;
  bioisostere_svgs: string[];
  timeline: TimelineEntry[];
  debate_matrix: DebateMatrix;
  conflict_narratives: ConflictNarrative[];
  multi_round_steps: DebateRound[];
  detox_ranking?: DetoxRankingAudit;
}

export interface SolubilityRunAudit {
  enabled?: boolean;
  status?: string;
  status_statement?: string;
  status_statement_zh?: string;
  requested_provider?: string | null;
  actual_provider?: string | null;
  fallback_occurred?: boolean;
  fallback_reason?: string | null;
  normalization?: Record<string, unknown>;
  group_weights?: Record<string, number>;
  within_group_weights?: Record<string, number>;
  limitations?: string[];
  [key: string]: unknown;
}

export interface DetoxRankingRow {
  candidate_id?: string;
  pareto_front?: number | null;
  utility?: number | null;
  weighted_geometric_utility?: number | null;
  crowding_distance?: number | null;
  final_rank?: number | null;
  portfolio_position?: number | null;
  portfolio_score?: number | null;
  constraint_violations?: string[];
  decision_status?: string;
  solubility?: Record<string, unknown> | null;
  utility_weights?: Record<string, number>;
  log_utility_contributions?: Record<string, number | null>;
  pareto_objective_names?: string[];
  utility_objective_names?: string[];
  chemistry_audit?: Record<string, number | null>;
  raw_objectives?: Record<string, number | null>;
  robust_objectives?: Record<string, number | null>;
  objective_uncertainty?: Record<string, number | null>;
  desirabilities?: Record<string, number>;
  endpoint_evidence?: Record<string, unknown>;
}

export interface OptimizationCandidateAudit {
  candidate_id?: string;
  eligibility_status?: string;
  eligibility_failures?: string[];
  [key: string]: unknown;
}

export interface DetoxRankingAudit {
  solubility?: SolubilityRunAudit | null;
  contract?: Record<string, unknown>;
  ranked: DetoxRankingRow[];
  preselection_roster?: OptimizationCandidateAudit[];
  evaluation_cohort_candidate_ids?: string[];
}

export interface Case {
  meta: CaseMeta;
  state: DrugToxState;
  derived: CaseDerived;
}

export interface ReportConclusion {
  verdict: Verdict;
  clinical_verdict?: Verdict;
  ecotox_verdict?: "high_risk" | "moderate_risk" | "low_risk" | "not_assessed";
  ecotox_concern?: boolean;
  overall_risk_index: number | null;
  confidence: number;
  /** @deprecated use overall_risk_index */
  overall_probability: number | null;
  overall_normalized_toxicity_score?: number | null;
  toxicity_summary_status?: "complete" | "incomplete" | "not_available";
  toxicity_aggregation_method?: string;
  incomplete_toxicity_endpoints?: string[];
  per_endpoint: Record<string, {
    probability?: number | null;
    confidence?: string;
    status?: "complete" | "incomplete";
    standardized_toxicity_risk?: number | null;
    model_confidence_by_tool?: Record<string, number | null>;
    final_tool_roster?: string[];
    aggregation_method?: string;
    audit_records?: Array<Record<string, unknown>>;
  }>;
  summary: string;
  recommendation?: string;
}

export interface ReportLiterature {
  left_column: string[];
  right_column: string[];
}

export interface ReportFigure {
  id: string;
  title: string;
  svg: string;
  caption: string;
}

export type SimgStatus = "ready" | "error" | "timeout" | "unsupported" | "unavailable";

export type SimgFigureId = "interaction_matrix" | "atomic_charge_graph" | "element_simg_graph";

export interface SimgFigure {
  figure_id: SimgFigureId;
  title: string;
  mime_type: "image/png";
  data_base64: string;
  byte_length: number;
  sha256: string;
  width: number;
  height: number;
  plotter: string;
}

export interface SimgAnalysis {
  contract_version: string;
  status: SimgStatus;
  input_smiles: string;
  canonical_smiles: string | null;
  atoms: Array<Record<string, unknown>>;
  connectivity: Array<Record<string, unknown>>;
  figures?: SimgFigure[];
  runtime: Record<string, unknown>;
  provenance: Record<string, unknown>;
  warnings: string[];
  errors: Array<Record<string, unknown>>;
  timing: Record<string, number>;
}

export interface ReportStructureInterpretation {
  figures: ReportFigure[];
  narrative: string;
  simg?: SimgAnalysis;
}

export interface ReportBioisostereResult {
  title: string;
  result_svg: string;
  summary: string;
  solubility_audit?: SolubilityRunAudit | null;
  ranking_contract?: Record<string, unknown>;
  candidate_ranking_results?: DetoxRankingRow[];
  optimization_candidates?: OptimizationCandidateAudit[];
  candidate_evaluation_cohort?: OptimizationCandidateAudit[];
}

export interface ReportMultiRoundSteps {
  rounds: DebateRound[];
  debate_matrix?: DebateMatrix;
  conflict_narratives?: ConflictNarrative[];
}

export interface ReportPayload {
  case_id: string;
  sections: {
    conclusion: ReportConclusion;
    literature: ReportLiterature;
    structure_interpretation: ReportStructureInterpretation;
    bioisostere_result: ReportBioisostereResult;
    multi_round_steps: ReportMultiRoundSteps;
  };
}

export interface AgentMetadata {
  name: string;
  role: string;
  capabilities: string[];
  color: string;
}
