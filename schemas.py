from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class MenuItem(BaseModel):
    """Single receipt line item conforming to CORD-v2 conventions."""

    nm: str = Field(description="Name of item")
    cnt: Optional[str] = Field(default=None, description="Quantity count")
    price: str = Field(description="Price of item")

    @model_validator(mode="before")
    @classmethod
    def normalize_price_keys(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("price"):
            fallback_price = data.get("sub_total_price") or data.get("unitprice")
            if fallback_price is not None:
                data = {**data, "price": str(fallback_price)}
        return data


class SubTotal(BaseModel):
    """Subtotal and tax breakdown."""

    subtotal_price: Optional[str] = None
    tax_price: Optional[str] = None


class Total(BaseModel):
    """Final receipt total."""

    total_price: str


class ReceiptSchema(BaseModel):
    """Validated receipt structure with CORD-v2 anti-corruption normalizers."""

    menu: List[MenuItem]
    sub_total: Optional[SubTotal] = None
    total: Total

    @field_validator("menu", mode="before")
    @classmethod
    def coerce_single_menu_dict(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return [value]
        return value

    @field_validator("sub_total", mode="before")
    @classmethod
    def coerce_subtotal_list(cls, value: Any) -> Any:
        if isinstance(value, list):
            return value[0] if value else None
        return value


class ExtractionRequest(BaseModel):
    """Request payload for raw OCR text extraction."""

    raw_ocr_text: str


class ExtractionMeta(BaseModel):
    """Inference telemetry returned alongside extracted receipt data."""

    model: str
    latency_ms: float
    fallback_used: bool
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None


class ExtractionResponse(BaseModel):
    """Standard API response for receipt extraction."""

    id: Optional[str] = None
    status: str
    data: ReceiptSchema
    warnings: List[str] = Field(default_factory=list)
    meta: ExtractionMeta


class ImageExtractionResponse(ExtractionResponse):
    """API response for image upload extraction including raw OCR text."""

    ocr_text: str


class HealthResponse(BaseModel):
    """Readiness response for Ollama connectivity and model availability."""

    status: str
    ollama_url: str
    model: str
    model_available: bool


class ExtractionSummary(BaseModel):
    """Compact summary row for paginated extraction history."""

    id: str
    source: str
    total_price: str
    item_count: int
    warning_count: int
    is_corrected: bool
    model: str
    latency_ms: float
    fallback_used: bool
    created_at: str


class ExtractionListResponse(BaseModel):
    """Paginated list of stored extraction records."""

    items: List[ExtractionSummary]
    total: int
    limit: int
    offset: int


class ExtractionDetailResponse(BaseModel):
    """Full stored extraction record including optional human correction."""

    id: str
    request_id: Optional[str] = None
    source: str
    ocr_text: str
    data: ReceiptSchema
    corrected_data: Optional[ReceiptSchema] = None
    is_corrected: bool
    warnings: List[str] = Field(default_factory=list)
    meta: ExtractionMeta
    created_at: str
    updated_at: str


class ExtractionCorrectionRequest(BaseModel):
    """Payload for saving human-reviewed receipt corrections."""

    data: ReceiptSchema


class BatchExtractionRequest(BaseModel):
    """Request payload for batch OCR text extraction."""

    items: List[str] = Field(..., min_length=1)


class BatchItemResult(BaseModel):
    """Per-item outcome inside a batch extraction response."""

    index: int
    status: str
    id: Optional[str] = None
    data: Optional[ReceiptSchema] = None
    warnings: List[str] = Field(default_factory=list)
    meta: Optional[ExtractionMeta] = None
    error: Optional[str] = None


class BatchExtractionResponse(BaseModel):
    """Aggregated response for a batch extraction request."""

    total: int
    succeeded: int
    failed: int
    results: List[BatchItemResult]
