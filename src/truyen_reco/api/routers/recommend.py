from fastapi import APIRouter, HTTPException, Query

from truyen_reco.api.schemas import OnboardingResponse, RecommendRequest, RecommendResponse
from truyen_reco.api.service import get_service

router = APIRouter(tags=["recommend"])


@router.get("/onboarding", response_model=OnboardingResponse)
def onboarding(n: int = Query(12, ge=1, le=48)):
    """Lưới ảnh bìa trải đều các cụm nét vẽ, cho người đọc mới chọn."""
    try:
        return OnboardingResponse(items=get_service().onboarding(n_options=n))
    except FileNotFoundError:
        raise HTTPException(503, "Chưa có artifact trong thư mục dữ liệu.")


@router.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest):
    try:
        service = get_service()
    except FileNotFoundError:
        raise HTTPException(503, "Chưa có artifact trong thư mục dữ liệu.")

    if not request.user_id and not request.picked_ids:
        raise HTTPException(400, "Cần user_id hoặc picked_ids từ màn onboarding.")

    result = service.recommend(
        user_id=request.user_id,
        picked_ids=request.picked_ids,
        top_k=request.top_k,
        discovery=request.discovery,
        countries=request.countries,
        engine=request.engine,
    )
    return RecommendResponse(**result)
