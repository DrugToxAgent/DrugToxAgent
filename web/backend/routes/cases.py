"""Case replay endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import CASES_DIR
from ..replay import case_exists, get_case, list_cases

router = APIRouter()


@router.get("/cases")
async def get_cases():
    """Return case metadata for all baked cases."""
    return list_cases()


@router.get("/cases/{case_id}")
async def get_case_by_id(case_id: str):
    """Return full case JSON for a baked case."""
    if not case_exists(case_id):
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
    return get_case(case_id)


@router.get("/cases/{case_id}/docking")
async def get_case_docking(case_id: str):
    """Serve user-provided docking SVG for a baked case."""
    if not case_id.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(status_code=404, detail=f"Invalid case_id: {case_id}")

    svg_path = CASES_DIR / f"{case_id}_docking.svg"
    if not svg_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"No docking image available for case: {case_id}",
        )

    return FileResponse(str(svg_path), media_type="image/svg+xml")
