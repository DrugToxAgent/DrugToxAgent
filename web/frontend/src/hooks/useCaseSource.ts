import { useEffect, useMemo, useReducer } from "react";
import { useCase, useRunReport } from "@/lib/api";
import { caseStateReducer, connectRunStream, emptyCaseState, type StreamingState } from "@/lib/sse";
import type { Case, CaseDerived, CaseMeta, DrugToxState } from "@/lib/types";

type Mode = "replay" | "live";

interface CaseSource {
  caseData: Case | undefined;
  meta: CaseMeta | undefined;
  state: DrugToxState | undefined;
  derived: CaseDerived | undefined;
  isLoading: boolean;
  error: unknown;
  isStreaming: boolean;
  mode: Mode;
  streamState?: StreamingState;
}

const emptyDerived: CaseDerived = {
  molecule_svg_original: "",
  molecule_svg_highlighted: "",
  bioisostere_svgs: [],
  timeline: [],
  debate_matrix: { endpoints: [], advocates: [], cells: {} },
  conflict_narratives: [],
  multi_round_steps: [],
};

function liveCaseFromStream(runId: string, streamState: StreamingState): Case {
  const state: DrugToxState = {
    run_id: runId,
    smiles: "",
    drug_name: runId,
    target_endpoints: [],
    agent_status: streamState.agent_status,
    final_toxicity_assessment: streamState.verdict
      ? { verdict: streamState.verdict, summary: "Live run completed. Loading final report..." }
      : null,
  };

  return {
    meta: {
      case_id: runId,
      drug_name: runId,
      smiles: "",
      target_endpoints: [],
      verdict: streamState.verdict || "inconclusive",
      top_score: 0,
      computed_at: "",
      run_id: runId,
      phase: "live",
    },
    state,
    derived: emptyDerived,
  };
}

export function useCaseSource(id?: string, mode: Mode = "replay"): CaseSource {
  const replay = useCase(mode === "replay" ? id : undefined);
  const [streamState, dispatch] = useReducer(caseStateReducer, id ?? "", emptyCaseState);
  const report = useRunReport(id, Boolean(mode === "live" && id && streamState.done && !streamState.error));

  useEffect(() => {
    if (mode !== "live" || !id) {
      return undefined;
    }

    dispatch({ type: "RESET", run_id: id });
    const source = connectRunStream(id, dispatch);
    return () => source.close();
  }, [id, mode]);

  const streamCase = useMemo(
    () => (mode === "live" && id ? liveCaseFromStream(id, streamState) : undefined),
    [id, mode, streamState],
  );

  if (mode === "live") {
    const caseData = report.data || streamCase;
    const error = streamState.error || report.error;

    return {
      caseData,
      meta: caseData?.meta,
      state: caseData?.state,
      derived: caseData?.derived,
      isLoading: Boolean(id && !caseData),
      error,
      isStreaming: Boolean(id && !streamState.done && !streamState.error),
      mode: "live",
      streamState,
    };
  }

  return {
    caseData: replay.data,
    meta: replay.data?.meta,
    state: replay.data?.state,
    derived: replay.data?.derived,
    isLoading: replay.isLoading,
    error: replay.error,
    isStreaming: false,
    mode,
  };
}
