"""Experimental Cantarell-adapted V3 scene inference (isolated from production)."""

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.schemas.cantarell_v3_inference import CantarellV3ExperimentalInfoResponse, CantarellV3InferenceResponse
from app.services.inference.cantarell_v3_experimental import get_model_info, run_scene_inference

router = APIRouter(prefix="/ml/cantarell-v3/experimental", tags=["ML Experimental (Cantarell V3)"])


@router.get("/info", response_model=CantarellV3ExperimentalInfoResponse)
def cantarell_v3_experimental_info():
    data = get_model_info()
    return CantarellV3ExperimentalInfoResponse(
        model_id=data.get("model_id", "marinex-unet-v3-cantarell"),
        model_version=data.get("model_version", ""),
        experimental=True,
        status=data.get("status", "EXPERIMENTAL — CANTARELL-ADAPTED MODEL"),
        checkpoint_sha256=data.get("checkpoint_sha256"),
        input_requirements=data.get("input_requirements", {}),
        preprocessing=data.get("preprocessing", {}),
        provenance=data.get("provenance", {}),
        disclaimer=data.get("disclaimer", "EXPERIMENTAL — CANTARELL-ADAPTED MODEL"),
        error=data.get("error"),
    )


@router.post("/infer", response_model=CantarellV3InferenceResponse)
async def cantarell_v3_experimental_infer(
    file: UploadFile = File(..., description="600×800 Cantarell IMG-RGB PNG"),
    threshold: float = Query(0.50, ge=0.05, le=0.95),
    include_visualization: bool = Query(True),
    include_probability_map: bool = Query(False),
    force_cpu: bool = Query(True, description="Default CPU for safety on laptop GPU"),
):
    body = await file.read()
    if not body:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        result = run_scene_inference(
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
    return CantarellV3InferenceResponse(**result)
