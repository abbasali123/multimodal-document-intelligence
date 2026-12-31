"""Run an extractor and guarantee a schema-valid result.

Layers of protection against bad structured output:
1. the provider decodes against a strict JSON schema (structure cannot be wrong),
2. pydantic validates the result (types, confidence bounds, no extra keys),
3. on failure the errors are sent back and the model retries (`max_repairs`),
4. if it still fails, an all-null extraction is returned and the document goes to review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from PIL import Image
from pydantic import ValidationError

from .schemas import EXTRACTION_MODELS, DocType, empty_extraction
from .vlm import VisionExtractor


@dataclass
class ExtractionResult:
    data: dict[str, Any]
    attempts: int = 0
    repairs: int = 0
    errors: list[str] = field(default_factory=list)
    fell_back: bool = False


def _errors(e: ValidationError | json.JSONDecodeError) -> list[str]:
    if isinstance(e, json.JSONDecodeError):
        return [f"not valid JSON: {e.msg} at position {e.pos}"]
    out = []
    for err in e.errors()[:8]:
        if err["type"] == "json_invalid":
            out.append(f"not valid JSON: {err['msg']}")
        else:
            out.append(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}")
    return out


async def extract_structured(
    extractor: VisionExtractor,
    doc_type: DocType,
    images: list[Image.Image],
    ocr_text: str,
    max_repairs: int = 2,
) -> ExtractionResult:
    model = EXTRACTION_MODELS[doc_type]
    result = ExtractionResult(data=empty_extraction(doc_type))
    previous: list[str] | None = None
    for attempt in range(max_repairs + 1):
        result.attempts = attempt + 1
        raw = await extractor.extract(doc_type, images, ocr_text, previous)
        try:
            parsed = model.model_validate_json(raw)
        except (ValidationError, json.JSONDecodeError) as e:
            previous = _errors(e)
            result.errors = previous
            if attempt < max_repairs:
                result.repairs += 1
            continue
        result.data = parsed.model_dump()
        result.errors = []
        return result
    result.fell_back = True
    return result
