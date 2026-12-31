"""Extraction schemas and the strict JSON schema used for constrained decoding.

Every extracted scalar is a `FieldValue`: the value as printed on the page (a string, so the model
never has to guess a number format) plus the model's own confidence. The shape is fixed per
document type so the model can be decoded against it with `response_format=json_schema, strict`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DocType(StrEnum):
    invoice = "invoice"
    receipt = "receipt"
    id_card = "id_card"
    other = "other"


class FieldValue(BaseModel):
    value: str | None
    confidence: float = Field(ge=0, le=1)


class LineItem(BaseModel):
    description: str
    quantity: str | None
    unit_price: str | None
    amount: str | None
    confidence: float = Field(ge=0, le=1)


class InvoiceFields(BaseModel):
    vendor_name: FieldValue
    invoice_number: FieldValue
    invoice_date: FieldValue
    due_date: FieldValue
    currency: FieldValue
    subtotal: FieldValue
    tax: FieldValue
    total: FieldValue
    bill_to_name: FieldValue
    bill_to_email: FieldValue
    iban: FieldValue


class InvoiceExtraction(BaseModel):
    fields: InvoiceFields
    line_items: list[LineItem]


class ReceiptFields(BaseModel):
    merchant: FieldValue
    date: FieldValue
    currency: FieldValue
    total: FieldValue
    tax: FieldValue
    card_number: FieldValue


class ReceiptExtraction(BaseModel):
    fields: ReceiptFields
    line_items: list[LineItem]


class IdFields(BaseModel):
    full_name: FieldValue
    document_number: FieldValue
    date_of_birth: FieldValue
    expiry_date: FieldValue
    nationality: FieldValue


class IdExtraction(BaseModel):
    fields: IdFields
    line_items: list[LineItem]


EXTRACTION_MODELS: dict[DocType, type[BaseModel]] = {
    DocType.invoice: InvoiceExtraction,
    DocType.receipt: ReceiptExtraction,
    DocType.id_card: IdExtraction,
}

# Fields a document must have to be auto-approved.
REQUIRED_FIELDS: dict[DocType, list[str]] = {
    DocType.invoice: ["vendor_name", "invoice_number", "invoice_date", "currency", "total"],
    DocType.receipt: ["merchant", "date", "total"],
    DocType.id_card: ["full_name", "document_number", "date_of_birth"],
}

# How each field's text is normalised and checked.
FIELD_KINDS: dict[str, str] = {
    "invoice_date": "date",
    "due_date": "date",
    "date": "date",
    "date_of_birth": "date",
    "expiry_date": "date",
    "subtotal": "money",
    "tax": "money",
    "total": "money",
    "currency": "currency",
    "iban": "iban",
    "bill_to_email": "email",
    "card_number": "card",
}


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema rewritten for OpenAI strict structured outputs.

    Strict mode needs: no $ref, `additionalProperties: false` on every object, and every property
    listed in `required`. Optionality is expressed as a nullable type instead.
    """
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(defs[name])
            out = {k: resolve(v) for k, v in node.items() if k not in {"title", "default"}}
            if out.get("type") == "object" or "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}).keys())
            # strict mode rejects numeric bounds on some models; the pydantic validator re-checks them
            out.pop("minimum", None)
            out.pop("maximum", None)
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(raw)


def empty_extraction(doc_type: DocType) -> dict[str, Any]:
    """A schema-valid extraction with every field null. Used as the safe fallback."""
    model = EXTRACTION_MODELS[doc_type]
    fields = {
        name: {"value": None, "confidence": 0.0}
        for name in model.model_fields["fields"].annotation.model_fields
    }  # type: ignore[union-attr]
    return {"fields": fields, "line_items": []}
