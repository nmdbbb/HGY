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
    engine: Literal["auto", "feed", "discover", "gated", "hybrid"] = Field(
        default="auto",
        description="auto (mặc định): feed cho người chưa có lịch sử đọc, "
                    "gated cho người đã có. feed: thiên về truyện đang được "
                    "đọc. discover: không dùng đầu độ phổ biến, chấm được cả "
                    "truyện mới. gated: mức thích truyện phổ biến riêng cho "
                    "mỗi người. hybrid: hệ hai tầng cũ, để so sánh. Số đo xem "
                    "docs/report/muc-danh-gia.md.")


class RecommendResponse(BaseModel):
    items: list[ComicCard]
    facet_weights: dict[str, float] = Field(
        description="Trọng số mặt của hệ hai tầng; rỗng với các engine hai "
                    "tháp vì chúng không chấm theo mặt")
    engine: str = Field(description="Mô hình thực sự đã dùng — rơi về 'hybrid' "
                                    "nếu chưa có trọng số hai tháp")
