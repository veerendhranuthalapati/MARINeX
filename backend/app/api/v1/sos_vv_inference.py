"""Experimental SOS VV-only patch inference API (isolated from production detection)."""

from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.schemas.sos_vv_inference import SosVvExperimentalInfoResponse, SosVvInferenceResponse
from app.services.inference.sos_vv_experimental import get_model_info, run_patch_inference

router = APIRouter(prefix="/ml/sos-vv/experimental", tags=["ML Experimental (SOS VV)"])


@router.get("/info", response_model=SosVvExperimentalInfoResponse)
def sos_vv_experimental_info():
    """Model card for the frozen SOS VV experimental patch segmenter."""
    data = get_model_info()
    return SosVvExperimentalInfoResponse(
        model_id=data.get("model_id", ""),
        model_version=data.get("model_version", ""),
        experimental=True,
        status=data.get("status", "EXPERIMENTAL"),
        checkpoint_sha256=data.get("checkpoint_sha256"),
        input_requirements=data.get("input_requirements", {}),
        preprocessing=data.get("preprocessing", {}),
        provenance=data.get("provenance", {}),
        error=data.get("error"),
    )


@router.post("/infer", response_model=SosVvInferenceResponse)
async def sos_vv_experimental_infer(
    file: UploadFile = File(..., description="256x256 uint8 SOS Sentinel VV patch (PNG)"),
    threshold: float = Query(0.50, ge=0.05, le=0.95),
    include_visualization: bool = Query(True),
    include_probability_map: bool = Query(
        False,
        description="Include raw float32 probability map (base64) for validation tooling",
    ),
    force_cpu: bool = Query(False, description="Run on CPU even if CUDA is available"),
):
    """
    Patch-level segmentation for SOS-format VV imagery only.

    Does not invoke production PRODUCTION_ML / Sigma0 preprocessing.
    EXPERIMENTAL outputs only — not for operational slick reporting.
    """
    body = await file.read()
    if not body:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        result = run_patch_inference(
            body,
            threshold=threshold,
            include_visualization=include_visualization,
            include_probability_map=include_probability_map,
            force_cpu=force_cpu,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    return SosVvInferenceResponse(**result)
