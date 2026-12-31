"""Field confidence and cross-field validation.

A model's own confidence is cheap to produce and often wrong, so it is only part of the score. Each
value is also *grounded*: it must be found in the OCR text, and the OCR must have been confident
about the line it sits on. A value the model produced that appears nowhere on the page is treated
as a likely hallucination and capped, however sure the model sounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from .normalize import (
    CURRENCIES,
    iban_ok,
    luhn_ok,
    normalize_currency,
    parse_date,
    parse_money,
    squash,
)
from .ocr import OcrPage
from .schemas import FIELD_KINDS, REQUIRED_FIELDS, DocType

W_MODEL, W_GROUND, W_OCR = 0.45, 0.35, 0.20
UNGROUNDED_CAP = 0.5


@dataclass
class FieldScore:
    name: str
    value: str | None
    normalized: str | None
    model_conf: float
    grounding: float
    ocr_conf: float
    confidence: float
    grounded: bool
    redacted: bool = False
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    field: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return self.__dict__.copy()


_NUM_TOKEN = re.compile(r"\d[\d.,]*\d|\d")
_DATE_TOKEN = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}|\d{1,2} [A-Za-z]{3,9},? \d{4}|[A-Za-z]{3,9} \d{1,2},? \d{4}"
)
_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")


def normalize_value(kind: str | None, value: str | None) -> str | None:
    if value is None:
        return None
    if kind == "money":
        m = parse_money(value)
        return None if m is None else f"{m:.2f}"
    if kind == "date":
        d = parse_date(value)
        return d.isoformat() if d else None
    if kind == "currency":
        return normalize_currency(value)
    if kind == "iban":
        return re.sub(r"\s+", "", value).upper()
    if kind == "card":
        return re.sub(r"\D", "", value)
    if kind == "email":
        return value.strip().lower()
    return value.strip()


def _ground(kind: str | None, value: str, page_texts: list[str]) -> float:
    """1.0 exact, partial for near matches, 0.0 if the value is nowhere in the OCR text."""
    text = "\n".join(page_texts)
    if kind == "money":
        target = parse_money(value)
        if target is None:
            return 0.0
        return 1.0 if any(parse_money(t) == target for t in _NUM_TOKEN.findall(text)) else 0.0
    if kind == "date":
        target = parse_date(value)
        if target is None:
            return 0.0
        return 1.0 if any(parse_date(t) == target for t in _DATE_TOKEN.findall(text)) else 0.0
    if kind == "currency":
        code = normalize_currency(value)
        return 1.0 if code and (code in text.upper() or any(s in text for s in "$€£")) else 0.0
    needle, hay = squash(value), squash(text)
    if not needle:
        return 0.0
    if needle in hay:
        return 1.0
    if len(needle) < 4:
        return 0.0
    best = 0.0
    n = len(needle)
    for i in range(0, max(1, len(hay) - n + 1)):
        best = max(best, SequenceMatcher(None, needle, hay[i : i + n]).ratio())
        if best > 0.98:
            break
    return round(best * 0.9, 3) if best >= 0.8 else 0.0


def _ocr_conf(value: str, pages: list[OcrPage]) -> float:
    """Mean OCR confidence of the lines that contain the value; page mean if not found on one line."""
    needle = squash(value)
    hits = [ln.conf for p in pages for ln in p.lines if needle and needle in squash(ln.text)]
    if hits:
        return sum(hits) / len(hits)
    means = [p.mean_conf for p in pages if p.lines]
    return 0.8 * (sum(means) / len(means)) if means else 0.0


def score_fields(extraction: dict[str, Any], pages: list[OcrPage]) -> list[FieldScore]:
    page_texts = [p.text for p in pages]
    scores: list[FieldScore] = []
    for name, raw in extraction["fields"].items():
        value, mconf = raw["value"], float(raw["confidence"])
        kind = FIELD_KINDS.get(name)
        if value is None or not str(value).strip():
            scores.append(FieldScore(name, None, None, mconf, 0.0, 0.0, 0.0, False))
            continue
        if _PLACEHOLDER.fullmatch(str(value).strip()):
            scores.append(FieldScore(name, value, None, mconf, 1.0, 1.0, 1.0, True, redacted=True))
            continue
        norm = normalize_value(kind, value)
        g = _ground(kind, str(value), page_texts)
        oc = _ocr_conf(str(value), pages)
        conf = W_MODEL * mconf + W_GROUND * g + W_OCR * oc
        issues: list[str] = []
        if g == 0.0:
            conf = min(conf, UNGROUNDED_CAP)
            issues.append("value not found in the OCR text (possible hallucination)")
        if kind and norm is None:
            conf = min(conf, 0.4)
            issues.append(f"could not read this as a {kind}")
        scores.append(
            FieldScore(
                name, value, norm, mconf, g, round(oc, 3), round(conf, 3), g > 0, False, issues
            )
        )
    return scores


def line_item_confidence(extraction: dict[str, Any], pages: list[OcrPage]) -> float | None:
    items = extraction.get("line_items") or []
    if not items:
        return None
    text = "\n".join(p.text for p in pages)
    vals = []
    for it in items:
        g = 1.0 if it.get("description") and squash(it["description"]) in squash(text) else 0.3
        vals.append(0.5 * float(it["confidence"]) + 0.5 * g)
    return round(sum(vals) / len(vals), 3)


# ------------------------------------------------------------------ validation


def _money(extraction: dict[str, Any], name: str) -> Decimal | None:
    return parse_money(extraction["fields"].get(name, {}).get("value"))


def validate(
    doc_type: DocType,
    extraction: dict[str, Any],
    tolerance: float = 0.02,
    today: date | None = None,
) -> list[Issue]:
    issues: list[Issue] = []
    f = extraction["fields"]
    tol = Decimal(str(tolerance))

    for name in REQUIRED_FIELDS.get(doc_type, []):
        v = f.get(name, {}).get("value")
        if v is None or not str(v).strip():
            issues.append(
                Issue("error", name, "missing_required", f"required field '{name}' was not found")
            )

    for name, raw in f.items():
        v, kind = raw["value"], FIELD_KINDS.get(name)
        if v is None or _PLACEHOLDER.fullmatch(str(v).strip()):
            continue
        if kind == "money" and parse_money(v) is None:
            issues.append(Issue("error", name, "bad_money", f"'{v}' is not an amount"))
        elif kind == "date" and parse_date(v) is None:
            issues.append(Issue("error", name, "bad_date", f"'{v}' is not a date"))
        elif kind == "currency" and (normalize_currency(v) or "") not in CURRENCIES:
            issues.append(Issue("error", name, "bad_currency", f"'{v}' is not a known currency"))
        elif kind == "iban" and not iban_ok(v):
            issues.append(
                Issue("warning", name, "iban_checksum", "IBAN checksum does not validate")
            )
        elif kind == "card" and not luhn_ok(v):
            issues.append(
                Issue("warning", name, "card_checksum", "card number fails the Luhn check")
            )
        elif kind == "email" and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", v.strip()):
            issues.append(Issue("warning", name, "bad_email", f"'{v}' is not an e-mail address"))

    items = extraction.get("line_items") or []
    amounts = [parse_money(i.get("amount")) for i in items]

    if doc_type is DocType.invoice:
        sub, tax, total = (
            _money(extraction, "subtotal"),
            _money(extraction, "tax"),
            _money(extraction, "total"),
        )
        if sub is not None and total is not None:
            expected = sub + (tax or Decimal(0))
            if abs(expected - total) > tol:
                issues.append(
                    Issue(
                        "error",
                        "total",
                        "totals_mismatch",
                        f"subtotal {sub} + tax {tax or 0} = {expected}, but the total is {total}",
                    )
                )
        if sub is not None and amounts and all(a is not None for a in amounts):
            line_sum = sum(a for a in amounts if a is not None)
            if abs(line_sum - sub) > tol:
                issues.append(
                    Issue(
                        "error",
                        "subtotal",
                        "lines_mismatch",
                        f"line items add up to {line_sum}, but the subtotal is {sub}",
                    )
                )
        for i, it in enumerate(items):
            q, u, a = (
                parse_money(it.get("quantity")),
                parse_money(it.get("unit_price")),
                parse_money(it.get("amount")),
            )
            if q is not None and u is not None and a is not None and abs(q * u - a) > tol:
                issues.append(
                    Issue("warning", f"line_items[{i}]", "line_math", f"{q} x {u} is not {a}")
                )
        inv, due = parse_date(f["invoice_date"]["value"]), parse_date(f["due_date"]["value"])
        if inv and due and due < inv:
            issues.append(
                Issue(
                    "warning",
                    "due_date",
                    "due_before_invoice",
                    "due date is before the invoice date",
                )
            )
    elif doc_type is DocType.receipt:
        total, tax = _money(extraction, "total"), _money(extraction, "tax")
        if total is not None and amounts and all(a is not None for a in amounts):
            expected = sum(a for a in amounts if a is not None) + (tax or Decimal(0))
            if abs(expected - total) > tol:
                issues.append(
                    Issue(
                        "warning",
                        "total",
                        "totals_mismatch",
                        f"items + tax = {expected}, but the total is {total}",
                    )
                )
    elif doc_type is DocType.id_card:
        dob, exp = parse_date(f["date_of_birth"]["value"]), parse_date(f["expiry_date"]["value"])
        if dob and exp and exp <= dob:
            issues.append(
                Issue(
                    "error",
                    "expiry_date",
                    "expiry_before_birth",
                    "expiry date is not after the date of birth",
                )
            )
        if exp and exp < (today or date.today()):
            issues.append(Issue("warning", "expiry_date", "expired", "the document has expired"))
    return issues
