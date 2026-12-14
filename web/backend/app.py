"""FastAPI application factory for DrugToxAgent web platform."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import DEV_CORS_ORIGIN, STATIC_DIST
from .routes import agents as agents_route
from .routes import analyze as analyze_route
from .routes import cases as cases_route
from .routes import report as report_route
from .routes import runs as runs_route


def create_app() -> FastAPI:
    app = FastAPI(title="DrugToxAgent Web API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[DEV_CORS_ORIGIN],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/ping")
    async def ping():
        return {"status": "ok"}

    app.include_router(cases_route.router, prefix="/api")
    app.include_router(agents_route.router, prefix="/api")
    app.include_router(report_route.router, prefix="/api")
    app.include_router(analyze_route.router, prefix="/api")
    app.include_router(runs_route.router, prefix="/api")

    return app


app = create_app()


# Production-only: mount React build if present
if STATIC_DIST.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(STATIC_DIST), html=True), name="spa")
