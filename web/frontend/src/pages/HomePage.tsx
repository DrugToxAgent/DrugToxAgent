import AgentsOverview from "@/components/home/AgentsOverview";
import CaseGallery from "@/components/home/CaseGallery";
import ChatInput from "@/components/home/ChatInput";
import EndpointChips from "@/components/home/EndpointChips";
import StatsStrip from "@/components/home/StatsStrip";
import { useAgents, useCases } from "@/lib/api";

export default function HomePage() {
  const casesQuery = useCases();
  const agentsQuery = useAgents();
  const cases = casesQuery.data || [];
  const agents = agentsQuery.data || [];
  const endpoints = Array.from(new Set(cases.flatMap((item) => item.target_endpoints)));

  return (
    <div style={{ maxWidth: "var(--content-max)", margin: "0 auto", padding: "28px 24px 36px" }}>
      <section
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(0, 1.25fr) minmax(280px, 0.75fr)",
          gap: 24,
          alignItems: "end",
          marginBottom: 24,
        }}
      >
        <div>
          <div className="section-num">Replay Workbench</div>
          <h1 style={{ fontSize: 36, lineHeight: 1.05, margin: "8px 0 10px" }}>
            DrugToxAgent Workbench
          </h1>
          <p className="muted" style={{ maxWidth: 660, fontSize: 13, lineHeight: 1.7 }}>
            Inspect the baked Fostamatinib run across structure alerts, endpoint predictions,
            literature evidence, consensus, and historical optimization replay data.
          </p>
          <div style={{ marginTop: 14 }}>
            <EndpointChips endpoints={endpoints.length > 0 ? endpoints : ["DILI", "hERG", "Ames"]} />
          </div>
        </div>
        <ChatInput />
      </section>

      <div style={{ display: "grid", gap: 26 }}>
        <StatsStrip cases={cases} agents={agents} />
        <CaseGallery cases={cases} isLoading={casesQuery.isLoading} />
        <AgentsOverview agents={agents} isLoading={agentsQuery.isLoading} />
      </div>
    </div>
  );
}
