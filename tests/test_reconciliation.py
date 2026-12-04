import sys
from decimal import Decimal
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from reconciliation import parse_amount, reconcile_receipt  # noqa: E402
from schemas import ReceiptSchema  # noqa: E402


def test_parse_amount_formats():
    assert parse_amount("13.50") == Decimal("13.50")
    assert parse_amount("$ 1,234.50") == Decimal("1234.50")
    assert parse_amount("1.234,50") == Decimal("1234.50")
    assert parse_amount("60.000") == Decimal("60000")
    assert parse_amount("28,000") == Decimal("28000")
    assert parse_amount("1.250.000") == Decimal("1250000")
    assert parse_amount("Rp. 91,000") == Decimal("91000")
    assert parse_amount(".91,000") == Decimal("91000")
    assert parse_amount("") is None
    assert parse_amount(None) is None
    assert parse_amount("N/A") is None


def test_reconcile_receipt_mixed_cord_separators_passes():
    receipt = ReceiptSchema.model_validate(
        {
            "menu": [
                {"nm": "OSHINE MT(L)", "price": "24.000"},
                {"nm": "COCONUT JELLY", "price": "4,000"},
            ],
            "sub_total": {"subtotal_price": "28,000"},
            "total": {"total_price": "28.000"},
        }
    )
    assert reconcile_receipt(receipt) == []


def test_reconcile_receipt_flags_item_and_total_mismatches():
    receipt = ReceiptSchema.model_validate(
        {
            "menu": [{"nm": "Burger", "price": "10.00"}],
            "sub_total": {"subtotal_price": "12.00", "tax_price": "1.20"},
            "total": {"total_price": "15.00"},
        }
    )
    warnings = reconcile_receipt(receipt)
    assert len(warnings) == 2
    assert "subtotal_price" in warnings[0]
    assert "total_price" in warnings[1]


def test_reconcile_receipt_without_subtotal_checks_items_against_total():
    receipt = ReceiptSchema.model_validate(
        {
            "menu": [{"nm": "Latte", "price": "5.00"}, {"nm": "Tea", "price": "3.00"}],
            "total": {"total_price": "9.00"},
        }
    )
    warnings = reconcile_receipt(receipt)
    assert len(warnings) == 1
    assert "total_price" in warnings[0]


def test_schema_normalizes_sub_total_price_and_list():
    receipt = ReceiptSchema.model_validate(
        {
            "menu": {"nm": "Toast", "sub_total_price": "28.182"},
            "sub_total": [{"subtotal_price": "28.182", "tax_price": "2.818"}],
            "total": {"total_price": "31.000"},
        }
    )
    assert len(receipt.menu) == 1
    assert receipt.menu[0].price == "28.182"
    assert receipt.sub_total is not None
    assert receipt.sub_total.tax_price == "2.818"
    assert reconcile_receipt(receipt) == []
