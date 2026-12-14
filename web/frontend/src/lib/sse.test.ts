import { caseStateReducer, emptyCaseState } from "./sse";

test("emptyCaseState initializes correctly", () => {
  const state = emptyCaseState("test-run");
  expect(state.run_id).toBe("test-run");
  expect(state.done).toBe(false);
  expect(state.agent_status).toEqual({});
});

test("AGENT_STARTED adds agent to agent_status", () => {
  const initial = emptyCaseState("r1");
  const next = caseStateReducer(initial, {
    type: "AGENT_STARTED",
    agent: "structure",
    t0: 0,
  });
  expect(next.agent_status.structure.status).toBe("running");
});

test("AGENT_COMPLETED marks agent completed", () => {
  const initial = emptyCaseState("r1");
  initial.agent_status.structure = { status: "running" };
  const next = caseStateReducer(initial, {
    type: "AGENT_COMPLETED",
    agent: "structure",
    t1: 0.84,
  });
  expect(next.agent_status.structure.status).toBe("completed");
});

test("DONE sets done=true", () => {
  const initial = emptyCaseState("r1");
  const next = caseStateReducer(initial, { type: "DONE", verdict: "toxic" });
  expect(next.done).toBe(true);
  expect(next.verdict).toBe("toxic");
});

test("ERROR records error", () => {
  const initial = emptyCaseState("r1");
  const next = caseStateReducer(initial, { type: "ERROR", err: "API timeout" });
  expect(next.error).toBe("API timeout");
});
