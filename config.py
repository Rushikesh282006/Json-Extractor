import json
import logging
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_RESERVED_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
        "request_id",
    }
)


class Settings(BaseModel):
    """Typed application settings loaded from environment variables."""

    ollama_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="json-extractor")
    ollama_timeout_seconds: float = Field(default=180.0, gt=0)
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    ollama_keep_alive: str = Field(default="15m")
    ollama_num_ctx: int = Field(default=2048, gt=0)
    ollama_num_predict: int = Field(default=512, gt=0)
    ollama_num_threads: Optional[int] = Field(default=None, gt=0)
    max_image_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=25_000_000, gt=0)
    ocr_preprocess: Literal["raw", "upscale", "upscale_sharpen"] = Field(
        default="upscale_sharpen"
    )
    database_url: str = Field(default="sqlite:///./extractions.db")
    max_batch_size: int = Field(default=20, gt=0)
    log_level: str = Field(default="INFO")
    log_format: Literal["json", "text"] = Field(default="json")

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from process environment variables with defaults."""
        log_fmt = os.getenv("LOG_FORMAT", "json").strip().lower()
        if log_fmt not in {"json", "text"}:
            log_fmt = "json"
        ocr_prep = os.getenv("OCR_PREPROCESS", "upscale_sharpen").strip().lower()
        if ocr_prep not in {"raw", "upscale", "upscale_sharpen"}:
            ocr_prep = "upscale_sharpen"
        raw_threads = os.getenv("OLLAMA_NUM_THREADS", "").strip()
        num_threads = int(raw_threads) if raw_threads else None
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "json-extractor"),
            ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180.0")),
            ollama_connect_timeout_seconds=float(
                os.getenv("OLLAMA_CONNECT_TIMEOUT_SECONDS", "5.0")
            ),
            ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "15m"),
            ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
            ollama_num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "512")),
            ollama_num_threads=num_threads,
            max_image_bytes=int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024))),
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "25000000")),
            ocr_preprocess=ocr_prep,
            database_url=os.getenv("DATABASE_URL", "sqlite:///./extractions.db").strip(),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "20")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            log_format=log_fmt,
        )


class RequestIdFilter(logging.Filter):
    """Attach the active request_id from ContextVar to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


class JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log entries."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_format: str = "json") -> logging.Logger:
    """Configure the application logger idempotently."""
    app_logger = logging.getLogger("json_extractor")
    app_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    app_logger.propagate = False

    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    if log_format == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s [req=%(request_id)s] - %(message)s"
            )
        )

    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    return app_logger
