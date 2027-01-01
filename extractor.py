
from typing import Any, Dict, Optional, Tuple
import logging
import time
import httpx



from fastapi import HTTPException, status
from pydantic import ValidationError

from config import Settings, request_id_ctx
from reconciliation import reconcile_receipt
from schemas import ExtractionMeta, ExtractionResponse, HealthResponse, ReceiptSchema

async def call_ollama(
    client: httpx.AsyncClient,
    settings: Settings,
    raw_ocr_text: str,
    response_format: Any,
) -> Tuple[str, Optional[int], Optional[int], Optional[float]]:
    options: Dict[str, Any] = {
        "temperature": 0.0,
        "num_ctx": settings.ollama_num_ctx,
        "num_predict": settings.ollama_num_predict,
    }
    if settings.ollama_num_threads is not None:
        options["num_thread"] = settings.ollama_num_threads

    request_body: Dict[str, Any] = {
        "model": settings.ollama_model,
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
        "keep_alive": settings.ollama_keep_alive,
        "options": options,
    }

    try:
        response = await client.post("/api/chat", json=request_body)
        response.raise_for_status()
        result = response.json()
        content = result["message"]["content"].strip()
        prompt_toks = result.get("prompt_eval_count")
        comp_toks = result.get("eval_count")
        eval_duration_ns = result.get("eval_duration")
        tokens_per_sec: Optional[float] = None
        if comp_toks and eval_duration_ns and eval_duration_ns > 0:
            tokens_per_sec = round(comp_toks / (eval_duration_ns / 1e9), 2)
        return content, prompt_toks, comp_toks, tokens_per_sec
    except httpx.ConnectError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not connect to Ollama at {settings.ollama_url}.",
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

async def run_extraction(client: httpx.AsyncClient, settings: Settings, logger: logging.Logger, raw_ocr_text: str) -> ExtractionResponse:
    t0 = time.perf_counter()
    fallback_used = False
    raw_content, prompt_toks, comp_toks, tok_per_sec = await call_ollama(
        client, settings, raw_ocr_text, response_format="json"
    )

    try:
        validated_data = ReceiptSchema.model_validate_json(raw_content)
    except ValidationError:
        fallback_used = True
        schema = ReceiptSchema.model_json_schema()
        raw_content, fb_prompt_toks, fb_comp_toks, tok_per_sec = await call_ollama(
            client, settings, raw_ocr_text, response_format=schema
        )
        if prompt_toks is not None or fb_prompt_toks is not None:
            prompt_toks = (prompt_toks or 0) + (fb_prompt_toks or 0)
        if comp_toks is not None or fb_comp_toks is not None:
            comp_toks = (comp_toks or 0) + (fb_comp_toks or 0)
        try:
            validated_data = ReceiptSchema.model_validate_json(raw_content)
        except ValidationError as err:
            req_id = request_id_ctx.get()
            logger.error(
                "schema_validation_failed_after_fallback",
                extra={"raw_output_preview": raw_content[:500]},
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    "Failed to validate generated JSON against receipt schema "
                    f"(request_id={req_id})."
                ),
            ) from err

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    warnings = reconcile_receipt(validated_data)
    logger.info(
        "extract_completed",
        extra={
            "model": settings.ollama_model,
            "fallback_used": fallback_used,
            "latency_ms": latency_ms,
            "warnings_count": len(warnings),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "tokens_per_sec": tok_per_sec,
        },
    )

    return ExtractionResponse(
        status="success",
        data=validated_data,
        warnings=warnings,
        meta=ExtractionMeta(
            model=settings.ollama_model,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            tokens_per_sec=tok_per_sec,
        ),
    )

async def check_ollama_health(client: httpx.AsyncClient, settings: Settings) -> HealthResponse:
    try:
        resp = await client.get("/api/tags")
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except httpx.HTTPError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Ollama unreachable at {settings.ollama_url}.",
        ) from err

    target_prefix = settings.ollama_model.split(":")[0]
    model_available = any(
        m == settings.ollama_model or m.split(":")[0] == target_prefix for m in models
    )
    if not model_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model '{settings.ollama_model}' is not loaded in Ollama.",
        )

    return HealthResponse(
        status="healthy",
        ollama_url=settings.ollama_url,
        model=settings.ollama_model,
        model_available=True,
    )