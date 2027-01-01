import csv
import io
import json
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    String,
    Text,
    create_engine,
    desc,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from reconciliation import reconcile_receipt
from schemas import (
    ExtractionDetailResponse,
    ExtractionMeta,
    ExtractionSummary,
    ReceiptSchema,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ExtractionRecord(Base):
    """Persistent storage row for a receipt extraction and optional human correction."""

    __tablename__ = "extractions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: uuid.uuid4().hex)
    request_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    ocr_text: Mapped[str] = mapped_column(Text, nullable=False)
    data_json: Mapped[str] = mapped_column(Text, nullable=False)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    meta_json: Mapped[str] = mapped_column(Text, nullable=False)
    corrected_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_corrected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )


class Database:
    """Thin SQLAlchemy 2.0 wrapper supporting PostgreSQL and local SQLite."""

    def __init__(self, database_url: str) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        kwargs = {"connect_args": connect_args, "future": True}
        if not database_url.startswith("sqlite"):
            kwargs["pool_pre_ping"] = True
        self.database_url = database_url
        self.engine: Engine = create_engine(database_url, **kwargs)
        self.session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            class_=Session,
        )

    def create_tables(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def dispose(self) -> None:
        self.engine.dispose()

    def save_extraction(
        self,
        *,
        source: str,
        ocr_text: str,
        data: ReceiptSchema,
        warnings: List[str],
        meta: ExtractionMeta,
        request_id: Optional[str] = None,
    ) -> ExtractionRecord:
        record = ExtractionRecord(
            id=uuid.uuid4().hex,
            request_id=request_id if request_id and request_id != "-" else None,
            source=source,
            ocr_text=ocr_text,
            data_json=data.model_dump_json(),
            warnings_json=json.dumps(warnings),
            meta_json=meta.model_dump_json(),
            corrected_json=None,
            is_corrected=False,
        )
        with self.session_factory() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return record

    def list_extractions(
        self, limit: int = 20, offset: int = 0
    ) -> Tuple[List[ExtractionSummary], int]:
        with self.session_factory() as session:
            total = session.scalar(select(func.count()).select_from(ExtractionRecord)) or 0
            stmt = (
                select(ExtractionRecord)
                .order_by(desc(ExtractionRecord.created_at), desc(ExtractionRecord.id))
                .limit(limit)
                .offset(offset)
            )
            records = list(session.scalars(stmt).all())

        items = [_record_to_summary(r) for r in records]
        return items, int(total)

    def get_extraction(self, extraction_id: str) -> Optional[ExtractionDetailResponse]:
        with self.session_factory() as session:
            record = session.get(ExtractionRecord, extraction_id)
            if record is None:
                return None
            return _record_to_detail(record)

    def apply_correction(
        self, extraction_id: str, corrected_data: ReceiptSchema
    ) -> Optional[ExtractionDetailResponse]:
        warnings = reconcile_receipt(corrected_data)
        with self.session_factory() as session:
            record = session.get(ExtractionRecord, extraction_id)
            if record is None:
                return None
            record.corrected_json = corrected_data.model_dump_json()
            record.warnings_json = json.dumps(warnings)
            record.is_corrected = True
            record.updated_at = _utc_now()
            session.commit()
            session.refresh(record)
            return _record_to_detail(record)


def _active_data_dict(record: ExtractionRecord) -> dict:
    raw = record.corrected_json if record.is_corrected and record.corrected_json else record.data_json
    return json.loads(raw)


def _format_ts(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _record_to_summary(record: ExtractionRecord) -> ExtractionSummary:
    data_dict = _active_data_dict(record)
    warnings = json.loads(record.warnings_json) if record.warnings_json else []
    meta_dict = json.loads(record.meta_json)
    return ExtractionSummary(
        id=record.id,
        source=record.source,
        total_price=str(data_dict.get("total", {}).get("total_price", "")),
        item_count=len(data_dict.get("menu", [])),
        warning_count=len(warnings),
        is_corrected=record.is_corrected,
        model=str(meta_dict.get("model", "")),
        latency_ms=float(meta_dict.get("latency_ms", 0.0)),
        fallback_used=bool(meta_dict.get("fallback_used", False)),
        created_at=_format_ts(record.created_at),
    )


def _record_to_detail(record: ExtractionRecord) -> ExtractionDetailResponse:
    corrected = (
        ReceiptSchema.model_validate_json(record.corrected_json)
        if record.corrected_json
        else None
    )
    return ExtractionDetailResponse(
        id=record.id,
        request_id=record.request_id,
        source=record.source,
        ocr_text=record.ocr_text,
        data=ReceiptSchema.model_validate_json(record.data_json),
        corrected_data=corrected,
        is_corrected=record.is_corrected,
        warnings=json.loads(record.warnings_json) if record.warnings_json else [],
        meta=ExtractionMeta.model_validate_json(record.meta_json),
        created_at=_format_ts(record.created_at),
        updated_at=_format_ts(record.updated_at),
    )


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_csv_cell(value: object) -> object:
    """Neutralize spreadsheet formula injection in CSV string cells."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def format_extraction_csv(detail: ExtractionDetailResponse) -> str:
    """Serialize an extraction's active receipt items and totals as CSV."""
    active = detail.corrected_data if detail.is_corrected and detail.corrected_data else detail.data
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "extraction_id",
            "source",
            "is_corrected",
            "item_name",
            "item_qty",
            "item_price",
            "subtotal_price",
            "tax_price",
            "total_price",
            "warnings",
            "created_at",
        ]
    )
    subtotal_price = active.sub_total.subtotal_price if active.sub_total else ""
    tax_price = active.sub_total.tax_price if active.sub_total else ""
    warnings_joined = "; ".join(detail.warnings)

    if active.menu:
        for item in active.menu:
            writer.writerow(
                [
                    _safe_csv_cell(detail.id),
                    _safe_csv_cell(detail.source),
                    detail.is_corrected,
                    _safe_csv_cell(item.nm),
                    _safe_csv_cell(item.cnt or ""),
                    _safe_csv_cell(item.price),
                    _safe_csv_cell(subtotal_price or ""),
                    _safe_csv_cell(tax_price or ""),
                    _safe_csv_cell(active.total.total_price),
                    _safe_csv_cell(warnings_joined),
                    _safe_csv_cell(detail.created_at),
                ]
            )
    else:
        writer.writerow(
            [
                _safe_csv_cell(detail.id),
                _safe_csv_cell(detail.source),
                detail.is_corrected,
                "",
                "",
                "",
                _safe_csv_cell(subtotal_price or ""),
                _safe_csv_cell(tax_price or ""),
                _safe_csv_cell(active.total.total_price),
                _safe_csv_cell(warnings_joined),
                _safe_csv_cell(detail.created_at),
            ]
        )
    return buf.getvalue()
