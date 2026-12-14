import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import App from "./App";

test("App renders the workbench shell", () => {
  const qc = new QueryClient();

  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <App />
      </MemoryRouter>
    </QueryClientProvider>
  );

  expect(screen.getByRole("link", { name: "DrugToxAgent" })).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: /DrugToxAgent Workbench/i })).toBeInTheDocument();
});
