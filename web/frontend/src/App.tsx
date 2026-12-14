import { Route, Routes } from "react-router-dom";
import Footer from "@/components/layout/Footer";
import TopNav from "@/components/layout/TopNav";
import CasePage from "@/pages/CasePage";
import HomePage from "@/pages/HomePage";
import MethodsPage from "@/pages/MethodsPage";
import NotFoundPage from "@/pages/NotFoundPage";
import ReportPage from "@/pages/ReportPage";

export default function App() {
  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <TopNav />
      <main style={{ flex: 1 }}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/case/:caseId" element={<CasePage />} />
          <Route path="/run/:runId" element={<CasePage />} />
          <Route path="/case/:caseId/report" element={<ReportPage />} />
          <Route path="/methods" element={<MethodsPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>
      <Footer />
    </div>
  );
}
