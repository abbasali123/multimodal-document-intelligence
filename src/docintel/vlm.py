"""Vision-language extractors.

`VisionExtractor.extract` returns the raw JSON text a model produced for a page image plus its OCR
text. The OpenAI implementation decodes against the strict JSON schema, so the structure is
guaranteed by the decoder. `RuleExtractor` is the offline stand-in: a deterministic parser over the
OCR rows that produces the same JSON shape, with confidences reflecting how it matched.
"""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

from .schemas import EXTRACTION_MODELS, DocType, empty_extraction, strict_json_schema

SYSTEM_PROMPT = """You extract structured data from document images.
- Read the page image. The OCR text is a hint and may contain recognition errors; trust the image where they disagree.
- Copy values exactly as printed (do not reformat dates or numbers).
- Use null for anything that is not on the page. Never invent a value.
- Text like [EMAIL] or [NAME] marks personal data that was removed on purpose: return null for those fields.
- confidence is your own certainty from 0 to 1 for that value (use 0 for null)."""


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        # gpt-4o-mini list price per 1M tokens
        return self.input_tokens * 0.15 / 1e6 + self.output_tokens * 0.60 / 1e6


class VisionExtractor(Protocol):
    name: str
    usage: ModelUsage
    external: bool  # True when page content leaves this process

    async def extract(
        self,
        doc_type: DocType,
        images: list[Image.Image],
        ocr_text: str,
        previous_errors: list[str] | None = None,
    ) -> str: ...


def _data_url(img: Image.Image, max_side: int = 1600) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAIExtractor:
    external = True

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", client: Any | None = None):
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key, timeout=60, max_retries=2)
        self.client = client
        self.model = model
        self.name = f"openai:{model}"
        self.usage = ModelUsage()

    async def extract(self, doc_type, images, ocr_text, previous_errors=None) -> str:
        model_cls = EXTRACTION_MODELS[doc_type]
        schema = strict_json_schema(model_cls)
        text = f"Document type: {doc_type.value}\n\nOCR text (reading order, columns separated by two spaces):\n{ocr_text[:6000]}"
        if previous_errors:
            text += "\n\nYour previous answer was rejected:\n- " + "\n- ".join(previous_errors)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for img in images[:3]:
            content.append(
                {"type": "image_url", "image_url": {"url": _data_url(img), "detail": "high"}}
            )
        resp = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=1800,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": f"{doc_type.value}_extraction",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
        self.usage.calls += 1
        if resp.usage:
            self.usage.input_tokens += resp.usage.prompt_tokens
            self.usage.output_tokens += resp.usage.completion_tokens
        return resp.choices[0].message.content or "{}"


# ------------------------------------------------------------------ rule-based offline extractor

_AMOUNT = r"([\d][\d.,]*)"
_CUR = r"(?:([A-Z]{3}|[$€£])\s*)?"
_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")


def _first(pattern: str, text: str, flags: int = re.I | re.M) -> str | None:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


class RuleExtractor:
    """Parses OCR rows with regexes. Deterministic, no network, same output contract as a model."""

    name = "rule-based"
    external = False

    def __init__(self) -> None:
        self.usage = ModelUsage()

    async def extract(self, doc_type, images, ocr_text, previous_errors=None) -> str:
        self.usage.calls += 1
        return json.dumps(self.parse(doc_type, ocr_text))

    # --- helpers
    @staticmethod
    def _f(value: str | None, conf: float = 0.93) -> dict[str, Any]:
        if value is None or _PLACEHOLDER.fullmatch(value.strip()) or value.strip() == "":
            return {"value": None, "confidence": 0.0}
        return {"value": value, "confidence": conf}

    @staticmethod
    def _money(label: str, text: str) -> tuple[str | None, str | None]:
        m = re.search(rf"(?<![A-Za-z]){label}[^:\n]*:\s*{_CUR}{_AMOUNT}", text, re.I | re.M)
        return (m.group(2), m.group(1)) if m else (None, None)

    def parse(self, doc_type: DocType, text: str) -> dict[str, Any]:
        out = empty_extraction(doc_type)
        f = out["fields"]
        text = "\n".join(r for r in text.splitlines() if not r.startswith("--- page"))
        rows = [r for r in text.splitlines() if r.strip()]
        if doc_type is DocType.invoice:
            f["vendor_name"] = self._f(re.split(r"\s{2,}", rows[0])[0] if rows else None, 0.85)
            f["invoice_number"] = self._f(
                _first(r"Invoice\s*(?:No\.?|Number|#)\s*:?\s*([A-Z0-9][A-Z0-9\-/]+)", text)
            )
            f["invoice_date"] = self._f(_first(r"Invoice\s*date\s*:\s*(.+?)(?:\s{2,}|$)", text))
            f["due_date"] = self._f(_first(r"Due\s*date\s*:\s*(.+?)(?:\s{2,}|$)", text))
            sub, _ = self._money("Subtotal", text)
            tax, _ = self._money("(?:Tax|VAT)", text)
            total, cur = self._money("Total", text)
            f["subtotal"], f["tax"], f["total"] = self._f(sub), self._f(tax), self._f(total)
            f["currency"] = self._f(cur)
            f["bill_to_name"] = self._f(_first(r"^\s*Name\s*:\s*(.+?)(?:\s{2,}|$)", text), 0.88)
            f["bill_to_email"] = self._f(_first(r"Email\s*:\s*(\S+@\S+)", text))
            f["iban"] = self._f(
                _first(r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?)\b", text, re.M)
            )
            out["line_items"] = self._invoice_items(rows)
        elif doc_type is DocType.receipt:
            f["merchant"] = self._f(re.split(r"\s{2,}", rows[0])[0] if rows else None, 0.85)
            f["date"] = self._f(_first(r"Date\s*:\s*(\S+)", text))
            total, cur = self._money("Total", text)
            tax, tcur = self._money("Tax", text)
            f["total"], f["tax"], f["currency"] = self._f(total), self._f(tax), self._f(cur or tcur)
            f["card_number"] = self._f(_first(r"Card\s*:\s*([\d ]{12,23}|\[[A-Z_]+\])", text))
            out["line_items"] = [
                {
                    "description": m.group(1).strip(),
                    "quantity": None,
                    "unit_price": None,
                    "amount": m.group(2),
                    "confidence": 0.9,
                }
                for r in rows
                if (m := re.fullmatch(r"([A-Za-z][A-Za-z0-9 .'\-]+?)\s{2,}(\d+\.\d{2})", r.strip()))
            ]
        elif doc_type is DocType.id_card:
            f["full_name"] = self._f(_first(r"(?:Full name|Name)\s*:\s*(.+?)(?:\s{2,}|$)", text))
            f["document_number"] = self._f(_first(r"Document\s*(?:No\.?|Number)\s*:\s*(\S+)", text))
            f["date_of_birth"] = self._f(
                _first(r"(?:Date of birth|DOB)\s*:\s*(.+?)(?:\s{2,}|$)", text)
            )
            f["expiry_date"] = self._f(_first(r"Expiry\s*date\s*:\s*(.+?)(?:\s{2,}|$)", text))
            f["nationality"] = self._f(_first(r"Nationality\s*:\s*(.+?)(?:\s{2,}|$)", text))
        return out

    @staticmethod
    def _invoice_items(rows: list[str]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        in_table = False
        for r in rows:
            if re.match(r"\s*Description\s{2,}", r, re.I):
                in_table = True
                continue
            if in_table and re.match(r"\s*(Subtotal|Tax|VAT|Total)", r, re.I):
                break
            if in_table:
                parts = re.split(r"\s{2,}", r.strip())
                if len(parts) >= 4:
                    items.append(
                        {
                            "description": parts[0],
                            "quantity": parts[1],
                            "unit_price": parts[2],
                            "amount": parts[3],
                            "confidence": 0.9,
                        }
                    )
        return items


# ------------------------------------------------------------------ classification (local)

_KEYWORDS: dict[DocType, list[str]] = {
    DocType.invoice: ["invoice", "bill to", "due date", "subtotal", "amount due", "iban"],
    DocType.receipt: ["receipt", "thank you", "card:", "change", "cashier", "total:"],
    DocType.id_card: [
        "identity",
        "passport",
        "date of birth",
        "document no",
        "nationality",
        "surname",
    ],
}


def classify(ocr_text: str) -> tuple[DocType, float]:
    """Keyword vote on OCR text. Runs locally, so classification never sends the page anywhere."""
    t = ocr_text.lower()
    scores = {d: sum(1 for k in kws if k in t) for d, kws in _KEYWORDS.items()}
    best = max(scores, key=lambda d: scores[d])
    second = sorted(scores.values())[-2]
    if scores[best] == 0:
        return DocType.other, 0.2
    margin = scores[best] - second
    return best, min(0.99, 0.3 + 0.12 * scores[best] + 0.1 * margin)
