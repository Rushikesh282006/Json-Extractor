import re
from decimal import Decimal, InvalidOperation
from typing import List, Optional

from schemas import ReceiptSchema


def parse_amount(raw: Optional[str]) -> Optional[Decimal]:
    """Parse receipt price strings like '13.50', 'Rp. 91,000', or '60.000' into Decimal."""
    if not raw:
        return None
    cleaned = re.sub(r"[^\d.,-]", "", raw.strip()).strip(".,")
    if not cleaned or cleaned in {"-", ".", ","}:
        return None

    # Treat grouped '.ddd' or ',ddd' (e.g. 60.000, 28,000, 1.250.000) as thousands separators
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", cleaned):
        normalized = cleaned.replace(".", "").replace(",", "")
    elif "," in cleaned and "." in cleaned:
        # Whichever separator appears last with <=2 trailing digits is the decimal separator
        if cleaned.rfind(",") > cleaned.rfind("."):
            normalized = cleaned.replace(".", "").replace(",", ".")
        else:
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
