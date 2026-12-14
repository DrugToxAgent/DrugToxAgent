"""Live analysis trigger endpoint."""
from __future__ import annotations

import copy

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StrictBool

from ..runner import start_run
from utils.solubility_intent import classify_solubility_intent

router = APIRouter()


class AnalyzeRequest(BaseModel):
    input: str = Field(..., min_length=1, description="SMILES string or drug name")
    endpoints: list[str] = Field(
        default_factory=lambda: ["DILI", "hERG", "Ames"],
        description="Target toxicity endpoints",
    )
    drug_name: str | None = None
    optimization_context: "OptimizationContextRequest" = Field(
        default_factory=lambda: OptimizationContextRequest()
    )


class OptimizationContextRequest(BaseModel):
    solubility_enabled: StrictBool = False
    solubility_intent_audit: dict | None = None


class SolubilityIntentRequest(BaseModel):
    reply: str = Field(..., min_length=1)


def _complete_solubility_choice_audit(
    audit: dict | None,
    *,
    enabled: bool,
    explicit_choice: bool,
) -> dict:
    frozen = copy.deepcopy(audit or {})
    decision = "enabled" if enabled else "disabled"
    supplied = audit is not None
    frozen.setdefault("prompt_id", "api-solubility-choice-v1")
    frozen.setdefault("prompt", None)
    frozen.setdefault("model", "not_applicable")
    frozen.setdefault("raw_response", None)
    if not isinstance(frozen.get("structured_response"), dict):
        frozen["structured_response"] = {"decision": decision}
    frozen["manual_fallback"] = bool(frozen.get("manual_fallback", False))
    frozen.setdefault("fallback_reason", None)
    frozen.setdefault(
        "selection_channel",
        "client_supplied_audit"
        if supplied
        else ("api_explicit" if explicit_choice else "api_default"),
    )
    frozen["final_decision"] = decision
    return frozen


@router.post("/analyze/solubility-intent")
async def solubility_intent(req: SolubilityIntentRequest):
    """Classify one clarification reply without creating an analysis run."""
    return await run_in_threadpool(classify_solubility_intent, req.reply)


@router.post("/analyze")
async def analyze(req: AnalyzeRequest):
    """Start an async DrugToxAgent run and return live polling URLs."""
    context = req.optimization_context.model_dump()
    context["solubility_intent_audit"] = _complete_solubility_choice_audit(
        context.get("solubility_intent_audit"),
        enabled=context["solubility_enabled"],
        explicit_choice="solubility_enabled" in req.optimization_context.model_fields_set,
    )
    run_id = start_run(
        input_text=req.input,
        endpoints=req.endpoints,
        drug_name=req.drug_name,
        optimization_context=context,
    )
    return {
        "run_id": run_id,
        "status_url": f"/api/runs/{run_id}/status",
        "stream_url": f"/api/runs/{run_id}/stream",
    }
