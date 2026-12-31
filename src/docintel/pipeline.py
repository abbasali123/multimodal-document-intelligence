"""The document pipeline: render -> OCR -> classify -> PII -> extract -> score -> route -> index."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from .confidence import line_item_confidence, score_fields, validate
from .config import Settings
from .extraction import extract_structured
from .ocr import OcrEngine, OcrPage
from .pii import PiiSpan, detect_pii, mask_lines, mask_value, redact_image, redaction_boxes
from .render import load_pages, to_png
from .retrieval import Embedder, page_regions
from .routing import Thresholds, decide
from .schemas import FIELD_KINDS, DocType
from .store import Store
from .vlm import RuleExtractor, VisionExtractor, classify

log = logging.getLogger("docintel")

# Document types that are personal data from top to bottom. They are never sent to an external model.
LOCAL_ONLY_TYPES = {DocType.id_card}
NAME_FIELDS = ("bill_to_name", "full_name")


@dataclass
class Components:
    settings: Settings
    store: Store
    ocr: OcrEngine
    extractor: VisionExtractor
    embedder: Embedder
    local_extractor: VisionExtractor | None = None

    def __post_init__(self) -> None:
        if self.local_extractor is None:
            self.local_extractor = RuleExtractor()


def _thresholds(s: Settings) -> Thresholds:
    return Thresholds(s.auto_approve_min, s.unreadable_ocr_min, s.audit_sample_rate)


def _page_dict(page: OcrPage, masked: list[str]) -> list[dict[str, Any]]:
    return [
        {"text": masked[i], "box": list(ln.box), "conf": round(ln.conf, 3)}
        for i, ln in enumerate(page.lines)
    ]


class DocumentProcessor:
    def __init__(self, c: Components):
        self.c = c

    async def process(
        self,
        doc_id: str,
        data: bytes | None = None,
        forced_type: DocType | None = None,
        images: list[Image.Image] | None = None,
    ) -> None:
        t0 = time.time()
        s, store = self.c.settings, self.c.store
        try:
            await self._run(doc_id, data, forced_type, t0, images)
        except Exception as e:  # noqa: BLE001 - one bad document must not take the worker down
            log.exception("processing %s failed", doc_id)
            store.update_document(
                doc_id,
                status="failed",
                error=f"{type(e).__name__}: {e}"[:400],
                elapsed_s=time.time() - t0,
            )
            store.audit("system", "process_failed", doc_id, str(e)[:200])
        _ = s

    async def _run(
        self,
        doc_id: str,
        data: bytes | None,
        forced_type: DocType | None,
        t0: float,
        preloaded: list[Image.Image] | None = None,
    ) -> None:
        s, store = self.c.settings, self.c.store
        images: list[Image.Image] = preloaded or await asyncio.to_thread(
            load_pages, data or b"", s.max_pages
        )
        pages: list[OcrPage] = []
        for n, img in enumerate(images, 1):
            store.write_image(doc_id, n, "original", to_png(img))
            pages.append(await asyncio.to_thread(self.c.ocr.read, img))

        has_text = any(p.lines for p in pages)
        ocr_text = "\n\n".join(
            f"--- page {i} ---\n" + "\n".join(p.rows()) for i, p in enumerate(pages, 1)
        )
        if forced_type:
            doc_type, type_conf = forced_type, 1.0
        else:
            doc_type, type_conf = classify(ocr_text)

        wanted = s.pii_type_set
        spans: list[list[PiiSpan]] = [detect_pii(p, wanted) for p in pages]

        # ---- choose where extraction runs, and what it may see
        extractor: VisionExtractor = self.c.extractor
        sent_external = False
        if doc_type in LOCAL_ONLY_TYPES or not extractor.external:
            extractor = self.c.local_extractor  # type: ignore[assignment]
            llm_images, llm_text = images, ocr_text
        elif s.pii_before_llm:
            llm_images = [
                redact_image(img, [b for _, b in redaction_boxes(p, sp)])
                for img, p, sp in zip(images, pages, spans, strict=True)
            ]
            llm_text = "\n\n".join(
                f"--- page {i} ---\n" + "\n".join(mask_lines(p, sp))
                for i, (p, sp) in enumerate(zip(pages, spans, strict=True), 1)
            )
            sent_external = True
        else:
            llm_images, llm_text = images, ocr_text
            sent_external = True

        calls_before = extractor.usage.calls
        if has_text and doc_type is not DocType.other:
            result = await extract_structured(extractor, doc_type, llm_images, llm_text)
        else:
            from .extraction import ExtractionResult
            from .schemas import empty_extraction

            result = ExtractionResult(
                data=empty_extraction(
                    doc_type if doc_type is not DocType.other else DocType.invoice
                )
            )
        sent_external = sent_external and extractor.usage.calls > calls_before

        # ---- second PII pass: names the extractor found, searched on every page
        names = [
            str(result.data["fields"][f]["value"])
            for f in NAME_FIELDS
            if f in result.data["fields"] and result.data["fields"][f]["value"]
        ]
        spans = [detect_pii(p, wanted, known_names=names) for p in pages]
        pii_summary: dict[str, Any] = {"spans": [], "counts": {}}
        masked_pages: list[list[str]] = []
        for n, (img, p, sp) in enumerate(zip(images, pages, spans, strict=True), 1):
            boxed = redaction_boxes(p, sp)
            store.write_image(
                doc_id, n, "redacted", to_png(redact_image(img, [b for _, b in boxed]))
            )
            masked = mask_lines(p, sp)
            masked_pages.append(masked)
            store.save_page(doc_id, n, p.width, p.height, _page_dict(p, masked))
            for span, box in boxed:
                pii_summary["spans"].append({**span.to_dict(), "page": n, "box": list(box)})
                pii_summary["counts"][span.type] = pii_summary["counts"].get(span.type, 0) + 1

        # ---- score, validate, route
        scores = score_fields(result.data, pages)
        issues = (
            validate(doc_type, result.data, s.totals_tolerance)
            if doc_type is not DocType.other
            else []
        )
        li_conf = line_item_confidence(result.data, pages)
        ocr_mean = sum(p.mean_conf for p in pages if p.lines) / max(
            1, sum(1 for p in pages if p.lines)
        )
        route = decide(
            doc_id,
            doc_type,
            scores,
            issues,
            ocr_mean,
            has_text,
            _thresholds(s),
            li_conf,
            type_conf,
            result.fell_back,
        )

        # ---- retrieval index over redacted text
        rows = []
        for n, (p, masked) in enumerate(zip(pages, masked_pages, strict=True), 1):
            regions = page_regions(p, masked)
            vecs = await self.c.embedder.embed([r.text for r in regions])
            rows += [(n, i, r.text, r.box, vecs[i]) for i, r in enumerate(regions)]
        store.replace_regions(doc_id, rows)

        store.update_document(
            doc_id,
            status=route.decision,
            doc_type=doc_type.value,
            type_confidence=round(type_conf, 3),
            page_count=len(pages),
            ocr_mean=round(ocr_mean, 3),
            route_reasons=route.reasons,
            extraction={
                **result.data,
                "attempts": result.attempts,
                "repairs": result.repairs,
                "fell_back": result.fell_back,
            },
            scores=[sc.to_dict() for sc in scores]
            + ([{"name": "line_items", "confidence": li_conf}] if li_conf is not None else []),
            issues=[i.to_dict() for i in issues],
            pii=pii_summary,
            usage={
                "calls": extractor.usage.calls - calls_before,
                "extractor": extractor.name,
                "embedder": self.c.embedder.name,
            },
            models={
                "ocr": self.c.ocr.name,
                "extractor": extractor.name,
                "embedder": self.c.embedder.name,
            },
            sent_external=int(sent_external),
            elapsed_s=round(time.time() - t0, 2),
            error=None,
        )
        store.audit(
            "system",
            f"processed:{route.decision}",
            doc_id,
            f"type={doc_type.value} external={sent_external} pii={sum(pii_summary['counts'].values())}",
        )

    # ---- presentation helper
    @staticmethod
    def masked_value(value: str | None, pii: dict[str, Any] | None) -> str | None:
        spans = [
            PiiSpan(x["type"], x["line"], x["start"], x["end"], x["text"], x["confidence"])
            for x in (pii or {}).get("spans", [])
        ]
        return mask_value(value, spans)


__all__ = ["Components", "DocumentProcessor", "FIELD_KINDS", "LOCAL_ONLY_TYPES"]
