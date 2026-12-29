import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from typing import Optional
from config import Settings, configure_logging, request_id_ctx
from ocr import extract_text_from_image
from schemas import (
    ExtractionRequest,
    ExtractionResponse,
    HealthResponse,
    ImageExtractionResponse,
    ReceiptSchema,
)
from extractor import check_ollama_health, run_extraction





settings = Settings.from_env()
logger = configure_logging(level=settings.log_level, log_format=settings.log_format)

OLLAMA_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model

# 2. Reusable HTTP Client Lifespan
http_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    # Shared persistent connection pool
    http_client = httpx.AsyncClient(
        base_url=OLLAMA_URL.rstrip("/"),
        timeout=httpx.Timeout(
            settings.ollama_timeout_seconds,
            connect=settings.ollama_connect_timeout_seconds,
        ),
    )
    yield
    await http_client.aclose()


        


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
    return await check_ollama_health(http_client,settings)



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
    return await run_extraction(http_client, settings, logger, payload.raw_ocr_text)

MAX_IMAGE_BYTES = settings.max_image_bytes


@app.post(
    "/extract-image",
    response_model=ImageExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_receipt_image(file: UploadFile = File(...)):
    image_bytes = await read_bounded_upload(file,MAX_IMAGE_BYTES)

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
    return ImageExtractionResponse(
        status=extraction.status,
        data=extraction.data,
        warnings=extraction.warnings,
        meta=extraction.meta,
        ocr_text=ocr_text,
    )


async def read_bounded_upload(file: UploadFile, max_bytes: int, chunk_size: int = 64 * 1024) -> bytes:
    chunk = b''
    total = 0
    buffer = bytearray()

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)

        if total > max_bytes:
            raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE,detail="File Size is too large")
        buffer.extend(chunk)

    
    if not total:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,detail="The Uploaded file is empty")
            
    return bytes(buffer)