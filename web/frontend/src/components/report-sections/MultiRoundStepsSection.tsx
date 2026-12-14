import EmptyState from "@/components/shared/EmptyState";
import type { ReportMultiRoundSteps } from "@/lib/types";

interface Props {
  steps: ReportMultiRoundSteps;
}

export default function MultiRoundStepsSection({ steps }: Props) {
  const rounds = steps.rounds || [];

  return (
    <section style={{ marginBottom: 24 }}>
      <div className="section-num">Multi-Round Agent Steps</div>
      <h2 style={{ fontSize: 20, margin: "4px 0 8px" }}>Swarm Debate Process</h2>
      {rounds.length === 0 ? (
        <EmptyState
          label="debate"
          message="No debate rounds were run because consensus was reached without conflicts."
        />
      ) : (
        <ol className="readable-copy" style={{ paddingLeft: 18 }}>
          {rounds.map((round) => (
            <li key={round.round} style={{ marginBottom: 8 }}>
              <strong>Round {round.round}: {round.phase}</strong>
              {round.outcome ? <div className="muted">{round.outcome}</div> : null}
              {round.verdict ? (
                <div>
                  Verdict: <strong>{round.verdict}</strong>
                  {round.overall_confidence !== undefined ? (
                    <span className="muted"> / confidence {round.overall_confidence.toFixed(2)}</span>
                  ) : null}
                </div>
              ) : null}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
