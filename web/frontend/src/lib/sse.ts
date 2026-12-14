import type { Verdict } from "./types";

type AgentStatus = {
  status?: string;
  started_at?: string | null;
  completed_at?: string | null;
};

export interface StreamingState {
  run_id: string;
  agent_status: Record<string, AgentStatus>;
  events: Array<{ type: string; [key: string]: unknown }>;
  verdict?: Verdict;
  done: boolean;
  error?: string;
}

export function emptyCaseState(runId: string): StreamingState {
  return {
    run_id: runId,
    agent_status: {},
    events: [],
    done: false,
  };
}

export type SSEAction =
  | { type: "RESET"; run_id: string }
  | { type: "AGENT_STARTED"; agent: string; t0?: number; started_at?: string | null }
  | { type: "AGENT_COMPLETED"; agent: string; t1?: number; duration?: number; completed_at?: string | null }
  | { type: "BB_PUBLISH"; topic: string; agent?: string; keys?: string[] }
  | { type: "CONSENSUS_ROUND"; round?: number; phase?: string }
  | { type: "DONE"; run_id?: string; verdict?: Verdict; overall_confidence?: number }
  | { type: "ERROR"; err: string };

export function caseStateReducer(state: StreamingState, action: SSEAction): StreamingState {
  switch (action.type) {
    case "RESET":
      return emptyCaseState(action.run_id);

    case "AGENT_STARTED":
      return {
        ...state,
        agent_status: {
          ...state.agent_status,
          [action.agent]: {
            ...(state.agent_status[action.agent] || {}),
            status: "running",
            started_at: action.started_at ?? state.agent_status[action.agent]?.started_at ?? null,
          },
        },
        events: [...state.events, { type: "agent_started", agent: action.agent, t0: action.t0 }],
      };

    case "AGENT_COMPLETED":
      return {
        ...state,
        agent_status: {
          ...state.agent_status,
          [action.agent]: {
            ...(state.agent_status[action.agent] || {}),
            status: "completed",
            completed_at: action.completed_at ?? state.agent_status[action.agent]?.completed_at ?? null,
          },
        },
        events: [
          ...state.events,
          { type: "agent_completed", agent: action.agent, t1: action.t1, duration: action.duration },
        ],
      };

    case "BB_PUBLISH":
      return {
        ...state,
        events: [
          ...state.events,
          {
            type: "blackboard_pub",
            topic: action.topic,
            agent: action.agent,
            keys: action.keys,
          },
        ],
      };

    case "CONSENSUS_ROUND":
      return {
        ...state,
        events: [
          ...state.events,
          { type: "consensus_round", round: action.round, phase: action.phase },
        ],
      };

    case "DONE":
      return {
        ...state,
        run_id: action.run_id || state.run_id,
        done: true,
        verdict: action.verdict,
      };

    case "ERROR":
      return {
        ...state,
        done: true,
        error: action.err,
      };

    default:
      return state;
  }
}

function parseMessageData(event: Event): Record<string, unknown> {
  const data = (event as MessageEvent).data;
  if (!data) return {};
  try {
    return JSON.parse(String(data)) as Record<string, unknown>;
  } catch {
    return {};
  }
}

export function connectRunStream(
  runId: string,
  dispatch: (action: SSEAction) => void,
): EventSource {
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);

  source.addEventListener("agent_started", (event) => {
    dispatch({ type: "AGENT_STARTED", ...(parseMessageData(event) as { agent: string }) });
  });
  source.addEventListener("agent_completed", (event) => {
    dispatch({ type: "AGENT_COMPLETED", ...(parseMessageData(event) as { agent: string }) });
  });
  source.addEventListener("blackboard_pub", (event) => {
    dispatch({ type: "BB_PUBLISH", ...(parseMessageData(event) as { topic: string }) });
  });
  source.addEventListener("consensus_round", (event) => {
    dispatch({ type: "CONSENSUS_ROUND", ...parseMessageData(event) });
  });
  source.addEventListener("done", (event) => {
    dispatch({ type: "DONE", ...parseMessageData(event) });
    source.close();
  });
  source.addEventListener("error", (event) => {
    const data = parseMessageData(event);
    dispatch({
      type: "ERROR",
      err: String(data.message || data.err || "Stream connection error"),
    });
    source.close();
  });

  return source;
}
