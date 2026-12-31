"""PII detection and redaction on OCR output.

Detectors work on each OCR line. Checksummed types (card numbers, IBANs) are validated, so an
invoice number is not mistaken for a card. Context types (names, birth dates, ID numbers) need a
label on the same line, which keeps false positives low on forms. Spans are mapped to pixel boxes
through the per-character geometry, so only the sensitive part of a line is blacked out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from PIL import Image, ImageDraw

from .normalize import iban_ok, luhn_ok
from .ocr import Box, OcrPage

LABELS = {
    "email": "EMAIL",
    "phone": "PHONE",
    "iban": "IBAN",
    "credit_card": "CARD",
    "ssn": "SSN",
    "date_of_birth": "DOB",
    "person_name": "NAME",
    "id_number": "ID_NUMBER",
}
ALL_TYPES = set(LABELS)

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.-]?|\(\d{2,4}\)[\s.-]?)(?:\d[\s.-]?){7,12}\d(?!\d)")
_PHONE_LABELLED = re.compile(
    r"(?:tel|telephone|phone|mobile|cell|fax)\.?\s*[:\-]?\s*(\+?[\d(][\d\s().-]{6,17}\d)", re.I
)
_DATE = r"(?:\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}|\d{4}-\d{2}-\d{2}|\d{1,2} [A-Za-z]{3,9},? \d{4}|[A-Za-z]{3,9} \d{1,2},? \d{4})"
_DOB = re.compile(
    rf"(?:date of birth|birth date|birthdate|d\.?o\.?b\.?|born)\.?\s*[:\-]?\s*({_DATE})", re.I
)
_NAME = re.compile(
    r"(?i:bill(?:ed)? to|full name|given names?|surname|cardholder|customer|attn|name)\s*[:\-]?\s*"
    r"((?:[A-Z][a-zA-Z'\-]+)(?:\s+[A-Z][a-zA-Z'\-]+){1,3})"
)
_IDNUM = re.compile(
    r"(?:document|doc\.?|passport|licen[cs]e|identity|id)\s*(?:no\.?|number|#)?\s*[:\-]?\s*([A-Z0-9]{6,12})\b",
    re.I,
)


@dataclass(frozen=True)
class PiiSpan:
    type: str
    line: int
    start: int
    end: int
    text: str
    confidence: float

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "line": self.line,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "confidence": self.confidence,
        }


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def detect_line(text: str, line_no: int, wanted: set[str]) -> list[PiiSpan]:
    found: list[PiiSpan] = []

    def add(kind: str, start: int, end: int, conf: float) -> None:
        if kind not in wanted:
            return
        if any(_overlaps((start, end), (s.start, s.end)) for s in found):
            return  # an earlier, more specific detector already claimed these characters
        found.append(PiiSpan(kind, line_no, start, end, text[start:end], conf))

    for m in _EMAIL.finditer(text):
        add("email", m.start(), m.end(), 0.99)
    for m in _IBAN.finditer(text):
        if iban_ok(m.group()):
            add("iban", m.start(), m.end(), 0.98)
    for m in _CARD.finditer(text):
        if luhn_ok(m.group()):
            add("credit_card", m.start(), m.end(), 0.98)
    for m in _SSN.finditer(text):
        add("ssn", m.start(), m.end(), 0.9)
    for m in _DOB.finditer(text):
        add("date_of_birth", m.start(1), m.end(1), 0.9)
    for m in _PHONE_LABELLED.finditer(text):
        add("phone", m.start(1), m.end(1), 0.9)
    for m in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 8 <= len(digits) <= 15:
            add("phone", m.start(), m.end(), 0.85)
    for m in _NAME.finditer(text):
        add("person_name", m.start(1), m.end(1), 0.8)
    for m in _IDNUM.finditer(text):
        if re.search(r"\d", m.group(1)):
            add("id_number", m.start(1), m.end(1), 0.8)
    return found


def detect_pii(
    page: OcrPage, wanted: set[str], known_names: list[str] | None = None
) -> list[PiiSpan]:
    """All PII spans on a page. `known_names` are names found elsewhere (e.g. by the extractor)."""
    spans: list[PiiSpan] = []
    for i, line in enumerate(page.lines):
        spans.extend(detect_line(line.text, i, wanted))
    if "person_name" in wanted:
        for name in {n.strip() for n in known_names or [] if n and len(n.strip()) > 3}:
            for i, line in enumerate(page.lines):
                for m in re.finditer(re.escape(name), line.text, re.I):
                    if not any(
                        s.line == i and _overlaps((m.start(), m.end()), (s.start, s.end))
                        for s in spans
                    ):
                        spans.append(PiiSpan("person_name", i, m.start(), m.end(), m.group(), 0.85))
    return sorted(spans, key=lambda s: (s.line, s.start))


def redaction_boxes(page: OcrPage, spans: list[PiiSpan], pad: int = 3) -> list[tuple[PiiSpan, Box]]:
    out = []
    for s in spans:
        x0, y0, x1, y1 = page.lines[s.line].span_box(s.start, s.end)
        out.append((s, (max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad)))
    return out


def redact_image(image: Image.Image, boxes: list[Box]) -> Image.Image:
    out = image.copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        d.rectangle(b, fill=(0, 0, 0))
    return out


def mask_lines(page: OcrPage, spans: list[PiiSpan]) -> list[str]:
    """Each OCR line with PII spans replaced by a [LABEL] tag."""
    by_line: dict[int, list[PiiSpan]] = {}
    for s in spans:
        by_line.setdefault(s.line, []).append(s)
    lines = []
    for i, line in enumerate(page.lines):
        text = line.text
        for s in sorted(by_line.get(i, []), key=lambda s: -s.start):
            text = text[: s.start] + f"[{LABELS[s.type]}]" + text[s.end :]
        lines.append(text)
    return lines


def mask_text(page: OcrPage, spans: list[PiiSpan]) -> str:
    return "\n".join(mask_lines(page, spans))


def mask_value(value: str | None, spans: list[PiiSpan]) -> str | None:
    """Mask an extracted value if it contains any detected PII text."""
    if value is None:
        return None
    out = value
    for s in sorted(spans, key=lambda s: -len(s.text)):
        if s.text and s.text.lower() in out.lower():
            out = re.sub(re.escape(s.text), f"[{LABELS[s.type]}]", out, flags=re.I)
    return out
