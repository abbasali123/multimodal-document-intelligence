"""Confidence-based routing: auto-approve, send to human review, or reject as unreadable."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .confidence import FieldScore, Issue
from .schemas import REQUIRED_FIELDS, DocType


@dataclass
class Thresholds:
    auto_approve_min: float = 0.90
    unreadable_ocr_min: float = 0.45
    audit_sample_rate: float = 0.05


@dataclass
class Route:
    decision: str  # auto_approved | needs_review | rejected
    reasons: list[str] = field(default_factory=list)


def audit_sampled(doc_id: str, rate: float) -> bool:
    """Deterministic sampling so the same document always gets the same answer."""
    if rate <= 0:
        return False
    bucket = int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16) % 10_000
    return bucket < rate * 10_000


def decide(
    doc_id: str,
    doc_type: DocType,
    scores: list[FieldScore],
    issues: list[Issue],
    ocr_mean: float,
    has_text: bool,
    th: Thresholds,
    line_item_conf: float | None = None,
    type_confidence: float = 1.0,
    extraction_failed: bool = False,
) -> Route:
    if not has_text or ocr_mean < th.unreadable_ocr_min:
        return Route(
            "rejected",
            [
                f"unreadable: mean OCR confidence {ocr_mean:.2f} is below {th.unreadable_ocr_min:.2f}"
                if has_text
                else "no text could be read from the page"
            ],
        )
    reasons: list[str] = []
    if doc_type is DocType.other:
        reasons.append("document type not recognised")
    if extraction_failed:
        reasons.append("the model could not produce valid structured output")
    by_name = {s.name: s for s in scores}
    for name in REQUIRED_FIELDS.get(doc_type, []):
        s = by_name.get(name)
        if s is None or s.value is None:
            reasons.append(f"{name}: missing")
        elif not s.redacted and s.confidence < th.auto_approve_min:
            reasons.append(f"{name}: confidence {s.confidence:.2f} < {th.auto_approve_min:.2f}")
    for i in issues:
        if i.severity == "error":
            reasons.append(f"check failed: {i.message}")
    if line_item_conf is not None and line_item_conf < th.auto_approve_min - 0.2:
        reasons.append(f"line items: confidence {line_item_conf:.2f}")
    if type_confidence < 0.6 and doc_type is not DocType.other:
        reasons.append(f"document type uncertain ({type_confidence:.2f})")
    if reasons:
        return Route("needs_review", reasons)
    if audit_sampled(doc_id, th.audit_sample_rate):
        return Route("needs_review", ["random quality-audit sample of auto-approved documents"])
    return Route("auto_approved", ["all required fields confident and all checks passed"])
