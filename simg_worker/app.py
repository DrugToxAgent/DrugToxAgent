"""FastAPI application for the persistent WSL SIMG* worker."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from typing import Any, Callable, Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .contract import ContractError, empty_result, validate_result


class RuntimeProtocol(Protocol):
    def health(self) -> dict[str, Any]: ...

    def analyze(self, smiles: str) -> dict[str, Any]: ...


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(strict=True)

    smiles: str


def create_app(
    runtime_factory: Callable[[], RuntimeProtocol] | None = None,
) -> FastAPI:
    factory = runtime_factory or _default_runtime_factory

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.runtime = None
        application.state.startup_error = None
        application.state.inference_slots = threading.BoundedSemaphore(1)
        try:
            application.state.runtime = await asyncio.to_thread(factory)
        except Exception as exc:
            application.state.startup_error = f"{type(exc).__name__}: {exc}"
        yield

    application = FastAPI(
        title="DrugToxAgent SIMG* Worker",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        del request
        result = empty_result(
            "",
            "unsupported",
            warnings=["The analysis request must contain a string smiles field."],
            errors=[
                {
                    "code": "invalid_request",
                    "message": "The analysis request must contain a string smiles field.",
                    "stage": "request_validation",
                    "details": exc.errors(),
                }
            ],
        )
        return JSONResponse(result, status_code=200)

    @application.get("/health")
    async def health(request: Request):
        runtime = request.app.state.runtime
        if runtime is None:
            payload = {
                "status": "error",
                "model_loaded": False,
                "device": None,
                "warnings": [request.app.state.startup_error or "SIMG* runtime is not loaded."],
            }
            return JSONResponse(payload, status_code=503)
        return JSONResponse(runtime.health(), status_code=200)

    @application.post("/v1/analyze")
    async def analyze(payload: AnalyzeRequest, request: Request):
        runtime = request.app.state.runtime
        if runtime is None:
            message = request.app.state.startup_error or "SIMG* runtime is not loaded."
            return empty_result(
                payload.smiles,
                "unavailable",
                warnings=[message],
                errors=[{"code": "model_unavailable", "message": message, "stage": "startup"}],
            )

        try:
            result = await asyncio.to_thread(
                _analyze_with_admission,
                runtime,
                request.app.state.inference_slots,
                payload.smiles,
            )
            validate_result(result)
            return result
        except ContractError as exc:
            message = f"{type(exc).__name__}: {exc}"
            return empty_result(
                payload.smiles,
                "error",
                warnings=[message],
                errors=[
                    {
                        "code": "invalid_runtime_contract",
                        "message": message,
                        "stage": "contract_validation",
                    }
                ],
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return empty_result(
                payload.smiles,
                "error",
                warnings=[message],
                errors=[
                    {
                        "code": "worker_dispatch_failed",
                        "message": message,
                        "stage": "worker_route",
                    }
                ],
            )

    return application


def _analyze_with_admission(
    runtime: RuntimeProtocol,
    inference_slots: threading.BoundedSemaphore,
    smiles: str,
) -> dict[str, Any]:
    if not inference_slots.acquire(blocking=False):
        message = "SIMG* worker is busy with another inference request."
        return empty_result(
            smiles,
            "unavailable",
            warnings=[
                message,
                "SIMG* evidence is unavailable; the toxicity report will continue without it.",
            ],
            errors=[{"code": "worker_busy", "message": message, "stage": "admission"}],
        )
    try:
        return runtime.analyze(smiles)
    finally:
        inference_slots.release()


def _default_runtime_factory() -> RuntimeProtocol:
    from .runtime import RuntimeConfig, SimgRuntime

    return SimgRuntime(RuntimeConfig())


app = create_app()
