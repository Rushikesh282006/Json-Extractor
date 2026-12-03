import logging
import os
import re
import time
from contextlib import asynccontextmanager
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from ocr import extract_text_from_image
from fastapi.concurrency import run_in_threadpool
from pathlib import Path
from fastapi.responses import FileResponse

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("json_extractor")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "json-extractor")

# 1. Target Pydantic Schema (Matches CORD-v2 conventions)
class MenuItem(BaseModel):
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
    subtotal_price: Optional[str] = None
    tax_price: Optional[str] = None


class Total(BaseModel):
    total_price: str


class ReceiptSchema(BaseModel):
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
    raw_ocr_text: str

class ExtractionMeta(BaseModel):
    model: str
    latency_ms: float
    fallback_used: bool
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class ExtractionResponse(BaseModel):
    status: str
    data: ReceiptSchema
    warnings: List[str] = Field(default_factory=list)
    meta: ExtractionMeta

class ImageExtractionResponse(ExtractionResponse):
    ocr_text: str

class HealthResponse(BaseModel):
    status: str
    ollama_url: str
    model: str
    model_available: bool

# 2. Reusable HTTP Client Lifespan
http_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    # Shared persistent connection pool
    http_client = httpx.AsyncClient(
        base_url=OLLAMA_URL.rstrip("/"),
        timeout=httpx.Timeout(180.0, connect=5.0),
    )
    yield
    await http_client.aclose()

def parse_amount(raw: Optional[str]) -> Optional[Decimal]:
    """Parse receipt price strings like '13.50', '28,000', or '60.000' into Decimal."""
    if not raw:
        return None
    cleaned = re.sub(r"[^\d.,-]", "", raw.strip())
    if not cleaned or cleaned in {"-", ".", ","}:
        return None

    # Treat single '.' or ',' followed by 3 digits (e.g. 60.000, 28,000) as thousands separator
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", cleaned):
        normalized = cleaned.replace(".", "").replace(",", "")
    else:
        # Handle mixed separators like 1,234.50 or simple 13.50 / 13,50
        if "," in cleaned and "." in cleaned:
            normalized = cleaned.replace(",", "")
        elif "," in cleaned:
            normalized = cleaned.replace(",", ".")
        else:
            normalized = cleaned

    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def reconcile_receipt(data: ReceiptSchema) -> List[str]:
    """Run deterministic arithmetic consistency checks on extracted amounts."""
    warnings: List[str] = []
    tolerance = Decimal("0.05")

    item_amounts = [parse_amount(item.price) for item in data.menu]
    total_amt = parse_amount(data.total.total_price)
    sub_amt = parse_amount(data.sub_total.subtotal_price) if data.sub_total else None
    tax_amt = parse_amount(data.sub_total.tax_price) if data.sub_total else None

    if item_amounts and all(a is not None for a in item_amounts):
        items_sum = sum(a for a in item_amounts if a is not None)
        if sub_amt is not None and abs(items_sum - sub_amt) > tolerance:
            warnings.append(
                f"Menu items sum ({items_sum}) does not match subtotal_price ({sub_amt})."
            )
        elif sub_amt is None and tax_amt is None and total_amt is not None:
            if abs(items_sum - total_amt) > tolerance:
                warnings.append(
                    f"Menu items sum ({items_sum}) does not match total_price ({total_amt})."
                )

    if sub_amt is not None and total_amt is not None:
        expected_total = sub_amt + (tax_amt or Decimal("0"))
        if abs(expected_total - total_amt) > tolerance:
            warnings.append(
                f"Subtotal ({sub_amt}) + tax ({tax_amt or 0}) = {expected_total}, "
                f"which differs from total_price ({total_amt})."
            )

    return warnings

async def call_ollama(
    raw_ocr_text: str, response_format: Any
) -> Tuple[str, Optional[int], Optional[int]]:
    request_body: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise data extraction engine. Extract details into valid, raw JSON only.",
            },
            {
                "role": "user",
                "content": f"Extract the receipt details into JSON.\n\n{raw_ocr_text}",
            },
        ],
        "format": response_format,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_predict": 512,
        },
    }

    try:
        response = await http_client.post("/api/chat", json=request_body)
        response.raise_for_status()
        result = response.json()
        content = result["message"]["content"].strip()
        return content, result.get("prompt_eval_count"), result.get("eval_count")
    except httpx.ConnectError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not connect to Ollama at {OLLAMA_URL}.",
        ) from err
    except httpx.TimeoutException as err:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Ollama timed out while generating inference.",
        ) from err
    except (httpx.HTTPStatusError, KeyError) as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Ollama returned an upstream error or unexpected response structure.",
        ) from err
        
    


app = FastAPI(title="Deterministic JSON Extraction API", lifespan=lifespan)

UI_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(UI_FILE)

@app.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check():
    try:
        resp = await http_client.get("/api/tags")
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except httpx.HTTPError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Ollama unreachable at {OLLAMA_URL}.",
        ) from err

    target_prefix = OLLAMA_MODEL.split(":")[0]
    model_available = any(
        m == OLLAMA_MODEL or m.split(":")[0] == target_prefix for m in models
    )
    if not model_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model '{OLLAMA_MODEL}' is not loaded in Ollama.",
        )

    return HealthResponse(
        status="healthy",
        ollama_url=OLLAMA_URL,
        model=OLLAMA_MODEL,
        model_available=True,
    )



async def _run_extraction(raw_ocr_text: str) -> ExtractionResponse:
    t0 = time.perf_counter()
    fallback_used = False
    raw_content, prompt_toks, comp_toks = await call_ollama(
        raw_ocr_text, response_format="json"
    )

    try:
        validated_data = ReceiptSchema.model_validate_json(raw_content)
    except ValidationError:
        fallback_used = True
        schema = ReceiptSchema.model_json_schema()
        raw_content, prompt_toks, comp_toks = await call_ollama(
            raw_ocr_text, response_format=schema
        )
        try:
            validated_data = ReceiptSchema.model_validate_json(raw_content)
        except ValidationError as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to validate generated JSON against schema: {raw_content}",
            ) from err

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    warnings = reconcile_receipt(validated_data)
    logger.info(
        "extract_completed model=%s fallback=%s latency_ms=%.1f warnings=%d",
        OLLAMA_MODEL,
        fallback_used,
        latency_ms,
        len(warnings),
    )

    return ExtractionResponse(
        status="success",
        data=validated_data,
        warnings=warnings,
        meta=ExtractionMeta(
            model=OLLAMA_MODEL,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
        ),
    )


@app.post(
    "/extract",
    response_model=ExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_receipt(payload: ExtractionRequest):
    if not payload.raw_ocr_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="raw_ocr_text cannot be empty.",
        )
    return await _run_extraction(payload.raw_ocr_text)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB guard


@app.post(
    "/extract-image",
    response_model=ImageExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_receipt_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image file exceeds 10 MB limit.",
        )

    try:
        ocr_text = await run_in_threadpool(extract_text_from_image, image_bytes)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(err),
        ) from err

    if not ocr_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No readable text detected in the uploaded image.",
        )

    extraction = await _run_extraction(ocr_text)
    return ImageExtractionResponse(
        status=extraction.status,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
        ocr_text=ocr_text,
    )