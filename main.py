import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from config import Settings, configure_logging, request_id_ctx
from db import Database, format_extraction_csv
from extractor import check_ollama_health, run_extraction
from ocr import extract_text_from_image
from schemas import (
    BatchExtractionRequest,
    BatchExtractionResponse,
    BatchItemResult,
    ExtractionCorrectionRequest,
    ExtractionDetailResponse,
    ExtractionListResponse,
    ExtractionRequest,
    ExtractionResponse,
    HealthResponse,
    ImageExtractionResponse,
    ReceiptSchema,  # noqa: F401 - re-exported for backward compatibility
)

settings = Settings.from_env()
logger = configure_logging(level=settings.log_level, log_format=settings.log_format)

OLLAMA_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model
MAX_IMAGE_BYTES = settings.max_image_bytes

http_client: Optional[httpx.AsyncClient] = None
db: Optional[Database] = None


def get_db() -> Database:
    """Return the active Database instance, initializing lazily if needed."""
    global db
    if db is None:
        db = Database(settings.database_url)
        db.create_tables()
    return db


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client, db
    db = Database(settings.database_url)
    db.create_tables()
    http_client = httpx.AsyncClient(
        base_url=OLLAMA_URL.rstrip("/"),
        timeout=httpx.Timeout(
            settings.ollama_timeout_seconds,
            connect=settings.ollama_connect_timeout_seconds,
        ),
    )
    try:
        yield
    finally:
        await http_client.aclose()
        if db is not None:
            db.dispose()
            db = None


app = FastAPI(title="Deterministic JSON Extraction API", lifespan=lifespan)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "").strip()
    req_id = incoming_id[:64] if incoming_id else uuid.uuid4().hex[:12]
    token = request_id_ctx.set(req_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 1)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request_completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response
    finally:
        request_id_ctx.reset(token)


UI_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(UI_FILE)


@app.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check():
    return await check_ollama_health(http_client, settings)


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
    extraction = await run_extraction(http_client, settings, logger, payload.raw_ocr_text)
    record = await run_in_threadpool(
        get_db().save_extraction,
        source="text",
        ocr_text=payload.raw_ocr_text,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
        request_id=request_id_ctx.get(),
    )
    return ExtractionResponse(
        id=record.id,
        status=extraction.status,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
    )


@app.post(
    "/extract-image",
    response_model=ImageExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_receipt_image(file: UploadFile = File(...)):
    image_bytes = await read_bounded_upload(file, MAX_IMAGE_BYTES)

    try:
        ocr_text = await run_in_threadpool(
            extract_text_from_image,
            image_bytes,
            max_pixels=settings.max_image_pixels,
            preprocess=settings.ocr_preprocess,
        )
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

    extraction = await run_extraction(http_client, settings, logger, ocr_text)
    record = await run_in_threadpool(
        get_db().save_extraction,
        source="image",
        ocr_text=ocr_text,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
        request_id=request_id_ctx.get(),
    )
    return ImageExtractionResponse(
        id=record.id,
        status=extraction.status,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
        ocr_text=ocr_text,
    )


@app.post(
    "/extract-batch",
    response_model=BatchExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_receipt_batch(payload: BatchExtractionRequest):
    if len(payload.items) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Batch size {len(payload.items)} exceeds maximum of {settings.max_batch_size}.",
        )

    results: list[BatchItemResult] = []
    succeeded = 0
    failed = 0
    req_id = request_id_ctx.get()

    for idx, raw_text in enumerate(payload.items):
        if not raw_text.strip():
            failed += 1
            results.append(
                BatchItemResult(
                    index=idx,
                    status="error",
                    error="raw_ocr_text cannot be empty.",
                )
            )
            continue

        try:
            extraction = await run_extraction(http_client, settings, logger, raw_text)
            record = await run_in_threadpool(
                get_db().save_extraction,
                source="batch",
                ocr_text=raw_text,
                data=extraction.data,
                warnings=extraction.warnings,
                meta=extraction.meta,
                request_id=req_id,
            )
            succeeded += 1
            results.append(
                BatchItemResult(
                    index=idx,
                    status="ok",
                    id=record.id,
                    data=extraction.data,
                    warnings=extraction.warnings,
                    meta=extraction.meta,
                )
            )
        except HTTPException as err:
            failed += 1
            results.append(
                BatchItemResult(
                    index=idx,
                    status="error",
                    error=str(err.detail),
                )
            )
        except Exception as err:  # pragma: no cover - defensive guard per item
            logger.exception("batch_item_failed", extra={"index": idx})
            failed += 1
            results.append(
                BatchItemResult(
                    index=idx,
                    status="error",
                    error=str(err),
                )
            )

    return BatchExtractionResponse(
        total=len(payload.items),
        succeeded=succeeded,
        failed=failed,
        results=results,
    )


@app.get(
    "/extractions",
    response_model=ExtractionListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_extraction_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    items, total = await run_in_threadpool(get_db().list_extractions, limit, offset)
    return ExtractionListResponse(items=items, total=total, limit=limit, offset=offset)


@app.get(
    "/extractions/{extraction_id}",
    response_model=ExtractionDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_extraction_detail(extraction_id: str):
    detail = await run_in_threadpool(get_db().get_extraction, extraction_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction '{extraction_id}' not found.",
        )
    return detail


@app.patch(
    "/extractions/{extraction_id}",
    response_model=ExtractionDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def correct_extraction(extraction_id: str, payload: ExtractionCorrectionRequest):
    updated = await run_in_threadpool(get_db().apply_correction, extraction_id, payload.data)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction '{extraction_id}' not found.",
        )
    return updated


@app.get(
    "/extractions/{extraction_id}/export",
    status_code=status.HTTP_200_OK,
)
async def export_extraction(
    extraction_id: str,
    format: Literal["json", "csv"] = Query(default="json"),
):
    detail = await run_in_threadpool(get_db().get_extraction, extraction_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction '{extraction_id}' not found.",
        )

    if format == "csv":
        csv_body = format_extraction_csv(detail)
        return Response(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="extraction_{extraction_id}.csv"'
            },
        )

    active = detail.corrected_data if detail.is_corrected and detail.corrected_data else detail.data
    export_payload = {
        "id": detail.id,
        "source": detail.source,
        "is_corrected": detail.is_corrected,
        "data": active.model_dump(),
        "warnings": detail.warnings,
        "meta": detail.meta.model_dump(),
        "created_at": detail.created_at,
        "updated_at": detail.updated_at,
    }
    import json

    return Response(
        content=json.dumps(export_payload, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="extraction_{extraction_id}.json"'
        },
    )


async def read_bounded_upload(
    file: UploadFile, max_bytes: int, chunk_size: int = 64 * 1024
) -> bytes:
    total = 0
    buffer = bytearray()

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File Size is too large",
            )
        buffer.extend(chunk)

    if not total:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The Uploaded file is empty",
        )

    return bytes(buffer)
