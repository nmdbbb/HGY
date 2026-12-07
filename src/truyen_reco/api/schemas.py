from typing import Literal

from pydantic import BaseModel, Field


class ComicCard(BaseModel):
    media_id: int
    title: str
    country: str | None = None
    cover_url: str | None = None
    reason: str | None = None
    breakdown: str | None = None


class OnboardingResponse(BaseModel):
    items: list[ComicCard]


class RecommendRequest(BaseModel):
    user_id: str | None = Field(default=None, max_length=64)
    picked_ids: list[int] = Field(default_factory=list, max_length=100,
                                  description="Truyện người mới chọn ở màn onboarding")
    countries: list[Literal["JP", "KR", "CN"]] | None = Field(
        default=None, max_length=3,
        description="Lọc manga (JP), manhwa (KR), manhua (CN)")
    top_k: int = Field(default=10, ge=1, le=50)
    engine: Literal["auto", "rerank", "feed", "discover", "gated", "hybrid"] = Field(
        default="auto",
        description="auto (mặc định): hệ xếp hạng nhiều nguồn (rerank) nếu "
                    "đã huấn luyện, nếu chưa thì hybrid. hybrid: ứng viên ALS rồi "
                    "xếp lại theo bốn mặt nội dung. feed, discover, gated: ba "
                    "mô hình hai tháp, chọn tường minh; discover chấm được cả "
                    "truyện mới. Số đo xem docs/report/muc-danh-gia.md.")
    discovery: float = Field(
        default=0.0, ge=0.0, le=2.0,
        description="Ưu tiên truyện ít người đọc, chỉ áp cho rerank. 0 là "
                    "chính xác nhất.")


class RecommendResponse(BaseModel):
    items: list[ComicCard]
    facet_weights: dict[str, float] = Field(
        description="Trọng số mặt của hệ hai tầng; rỗng với các engine hai "
                    "tháp vì chúng không chấm theo mặt")
    engine: str = Field(description="Mô hình thực sự đã dùng — rơi về 'hybrid' "
                                    "nếu chưa có trọng số hai tháp")
