"""Turn printed text into typed values, and check checksums."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

CURRENCIES = {"USD", "EUR", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "INR", "CNY"}
_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d.%m.%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d %b %y",
    "%Y/%m/%d",
]


def parse_money(text: str | None) -> Decimal | None:
    """'1,284.50', '1.284,50', 'EUR 99', '$12' -> Decimal. Returns None if there is no number."""
    if not text:
        return None
    s = re.sub(r"[^\d.,\-]", "", str(text))
    if not s or not re.search(r"\d", s):
        return None
    last_dot, last_comma = s.rfind("."), s.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        decimal_sep = "." if last_dot > last_comma else ","
        thousands = "," if decimal_sep == "." else "."
        s = s.replace(thousands, "").replace(decimal_sep, ".")
    elif last_comma >= 0:
        # one comma: decimal if followed by 1-2 digits, else a thousands separator
        s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    s = re.sub(r"\s+", " ", str(text).strip().replace(",", ", ").replace(",  ", ", "))
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def normalize_currency(text: str | None) -> str | None:
    if not text:
        return None
    s = str(text).strip()
    for sym, code in _SYMBOLS.items():
        if sym in s:
            return code
    code = re.sub(r"[^A-Za-z]", "", s).upper()
    return code if code in CURRENCIES else None


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    s = re.sub(r"\s+", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def squash(text: str) -> str:
    """Lower-case alphanumerics only: the form used to compare OCR text with extracted values."""
    return re.sub(r"[^0-9a-z]", "", str(text).lower())
