from __future__ import annotations

import asyncio
import io
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from ..config import Settings, get_settings
from ..factory import build_components
from ..pipeline import Components, DocumentProcessor
from ..render import UnsupportedFile, sniff
from ..retrieval import maxsim, query_tokens
from ..samples import SAMPLE_KINDS, make_sample
from ..schemas import FIELD_KINDS, REQUIRED_FIELDS, DocType

INDEXED = ("auto_approved", "needs_review", "approved")


class ReviewIn(BaseModel):
    action: Literal["approve", "reject"]
    corrections: dict[str, str | None] = Field(default_factory=dict)
    note: str | None = Field(default=None, max_length=500)


class ReprocessIn(BaseModel):
    doc_type: DocType


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=20)


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or get_settings()
    comp = components or build_components(settings)
    store = comp.store
    processor = DocumentProcessor(comp)

    async def purge_loop() -> None:
        while True:
            await asyncio.sleep(3600)
            purge_expired()

    def purge_expired() -> int:
        ids = store.expired()
        for i in ids:
            store.delete_document(i)
            store.audit(
                "system", "retention_purge", i, f"older than {settings.retention_days} days"
            )
        return len(ids)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        purge_expired()
        task = asyncio.create_task(purge_loop())
        yield
        task.cancel()

    app = FastAPI(title="Multimodal Document Intelligence", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.origins, allow_methods=["*"], allow_headers=["*"]
    )

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(401, "invalid or missing API key")

    def actor(x_reviewer: str | None = Header(default=None)) -> str:
        return (x_reviewer or "reviewer")[:60]

    # ------------------------------------------------------------ presentation
    def view(doc: dict[str, Any], full: bool = True) -> dict[str, Any]:
        out = {
            k: doc.get(k)
            for k in (
                "id",
                "filename",
                "status",
                "doc_type",
                "type_confidence",
                "created_at",
                "expires_at",
                "page_count",
                "ocr_mean",
                "route_reasons",
                "sent_external",
                "elapsed_s",
                "error",
                "reviewer",
                "reviewed_at",
            )
        }
        issues = doc.get("issues") or []
        out["issue_count"] = len(issues)
        if not full:
            return out
        pii = doc.get("pii") or {}
        mask = not settings.serve_originals
        scores = {s["name"]: s for s in (doc.get("scores") or [])}
        extraction = doc.get("extraction") or {"fields": {}, "line_items": []}
        required = (
            REQUIRED_FIELDS.get(DocType(doc["doc_type"]), [])
            if doc.get("doc_type") in DocType._value2member_map_
            else []
        )
        final = doc.get("final_fields") or {}
        fields = []
        for name, raw in extraction["fields"].items():
            sc = scores.get(name, {})
            value = final.get(name, raw["value"]) if name in final else raw["value"]
            shown = processor.masked_value(value, pii) if mask else value
            fields.append(
                {
                    "name": name,
                    "value": shown,
                    "kind": FIELD_KINDS.get(name),
                    "required": name in required,
                    "confidence": sc.get("confidence", 0.0),
                    "model_confidence": sc.get("model_conf"),
                    "grounding": sc.get("grounding"),
                    "ocr_confidence": sc.get("ocr_conf"),
                    "redacted": sc.get("redacted", False),
                    "issues": sc.get("issues", []),
                    "corrected": name in final and final[name] != raw["value"],
                }
            )
        spans = [
            {**{k: v for k, v in sp.items() if k != "text" or not mask}, "page": sp["page"]}
            for sp in pii.get("spans", [])
        ]
        out.update(
            {
                "fields": fields,
                "line_items": extraction.get("line_items", []),
                "line_item_confidence": (scores.get("line_items") or {}).get("confidence"),
                "issues": issues,
                "pii": {"counts": pii.get("counts", {}), "spans": spans},
                "extraction_meta": {
                    k: extraction.get(k) for k in ("attempts", "repairs", "fell_back")
                },
                "models": doc.get("models"),
                "reviews": store.list_reviews(doc["id"]),
            }
        )
        return out

    def must_get(doc_id: str) -> dict[str, Any]:
        doc = store.get_document(doc_id)
        if not doc:
            raise HTTPException(404, "document not found")
        return doc

    # ------------------------------------------------------------ routes
    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config", dependencies=[Depends(auth)])
    def config():
        return {
            "real_models": settings.use_real_models,
            "vlm": comp.extractor.name,
            "ocr": comp.ocr.name,
            "embedder": comp.embedder.name,
            "thresholds": {
                "auto_approve_min": settings.auto_approve_min,
                "unreadable_ocr_min": settings.unreadable_ocr_min,
                "audit_sample_rate": settings.audit_sample_rate,
                "totals_tolerance": settings.totals_tolerance,
            },
            "privacy": {
                "pii_types": sorted(settings.pii_type_set),
                "pii_before_llm": settings.pii_before_llm,
                "serve_originals": settings.serve_originals,
                "retention_days": settings.retention_days,
                "local_only_types": ["id_card"],
            },
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_pages": settings.max_pages},
            "samples": SAMPLE_KINDS,
        }

    async def _ingest(
        data: bytes, filename: str, bg: BackgroundTasks, who: str, forced: DocType | None = None
    ) -> dict[str, Any]:
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"file is larger than {settings.max_upload_mb} MB")
        try:
            sniff(data)
        except UnsupportedFile as e:
            raise HTTPException(415, str(e)) from e
        doc_id = uuid.uuid4().hex[:12]
        store.create_document(doc_id, filename[:200], settings.retention_days)
        store.audit(who, "upload", doc_id, f"{filename[:80]} ({len(data)} bytes)")
        bg.add_task(processor.process, doc_id, data, forced)
        return {"id": doc_id, "status": "processing"}

    @app.post("/api/documents", status_code=202, dependencies=[Depends(auth)])
    async def upload(bg: BackgroundTasks, file: UploadFile = File(...), who: str = Depends(actor)):
        return await _ingest(await file.read(), file.filename or "upload", bg, who)

    @app.get("/api/samples", dependencies=[Depends(auth)])
    def samples():
        return SAMPLE_KINDS

    @app.post("/api/samples/{kind}", status_code=202, dependencies=[Depends(auth)])
    async def sample(kind: str, bg: BackgroundTasks, who: str = Depends(actor)):
        if kind not in SAMPLE_KINDS:
            raise HTTPException(404, f"unknown sample; choose from {SAMPLE_KINDS}")
        from ..render import to_png

        sm = await asyncio.to_thread(make_sample, kind)
        return await _ingest(to_png(sm.image), f"sample-{kind}.png", bg, who)

    @app.get("/api/documents", dependencies=[Depends(auth)])
    def documents(status: str | None = None, limit: int = Query(100, le=500)):
        return [view(d, full=False) for d in store.list_documents(status, limit)]

    @app.get("/api/documents/{doc_id}", dependencies=[Depends(auth)])
    def document(doc_id: str):
        return view(must_get(doc_id))

    @app.delete("/api/documents/{doc_id}", dependencies=[Depends(auth)])
    def delete(doc_id: str, who: str = Depends(actor)):
        if not store.delete_document(doc_id):
            raise HTTPException(404, "document not found")
        store.audit(who, "delete", doc_id, "erasure request")
        return {"deleted": doc_id}

    @app.get("/api/documents/{doc_id}/pages", dependencies=[Depends(auth)])
    def pages(doc_id: str):
        must_get(doc_id)
        return [
            {"n": p["n"], "width": p["width"], "height": p["height"], "lines": p["lines"]}
            for p in store.get_pages(doc_id)
        ]

    @app.get("/api/documents/{doc_id}/pages/{n}/image", dependencies=[Depends(auth)])
    def page_image(
        doc_id: str,
        n: int,
        variant: Literal["redacted", "original"] = "redacted",
        who: str = Depends(actor),
    ):
        must_get(doc_id)
        if variant == "original":
            if not settings.serve_originals:
                raise HTTPException(
                    403, "original page images are disabled (SERVE_ORIGINALS=false)"
                )
            store.audit(who, "view_original", doc_id, f"page {n}")
        png = store.read_image(doc_id, n, variant)
        if png is None:
            raise HTTPException(404, "page image not found")
        return Response(
            png, media_type="image/png", headers={"Cache-Control": "private, max-age=60"}
        )

    @app.post("/api/documents/{doc_id}/reprocess", status_code=202, dependencies=[Depends(auth)])
    async def reprocess(
        doc_id: str, body: ReprocessIn, bg: BackgroundTasks, who: str = Depends(actor)
    ):
        doc = must_get(doc_id)
        n = doc.get("page_count") or 0
        imgs = []
        for i in range(1, n + 1):
            png = store.read_image(doc_id, i, "original")
            if png:
                imgs.append(Image.open(io.BytesIO(png)).convert("RGB"))
        if not imgs:
            raise HTTPException(409, "the original pages are not available")
        store.update_document(doc_id, status="processing")
        store.audit(who, "reprocess", doc_id, f"as {body.doc_type.value}")
        bg.add_task(processor.process, doc_id, None, body.doc_type, imgs)
        return {"id": doc_id, "status": "processing"}

    @app.get("/api/review/queue", dependencies=[Depends(auth)])
    def queue():
        docs = store.list_documents("needs_review", 200)
        docs.sort(key=lambda d: (-len(d.get("route_reasons") or []), d["created_at"]))
        return [view(d, full=False) | {"route_reasons": d.get("route_reasons")} for d in docs]

    @app.post("/api/documents/{doc_id}/review", dependencies=[Depends(auth)])
    def review(doc_id: str, body: ReviewIn, who: str = Depends(actor)):
        doc = must_get(doc_id)
        if doc["status"] not in ("needs_review", "rejected"):
            raise HTTPException(409, f"document is '{doc['status']}', not awaiting review")
        known = set((doc.get("extraction") or {"fields": {}})["fields"])
        bad = set(body.corrections) - known
        if bad:
            raise HTTPException(422, f"unknown fields: {sorted(bad)}")
        final = {
            n: v["value"] for n, v in (doc.get("extraction") or {"fields": {}})["fields"].items()
        }
        final.update(body.corrections)
        status = "approved" if body.action == "approve" else "rejected"
        store.add_review(doc_id, who, body.action, body.corrections, body.note)
        store.update_document(
            doc_id, status=status, final_fields=final, reviewer=who, reviewed_at=time.time()
        )
        store.audit(who, f"review:{body.action}", doc_id, f"{len(body.corrections)} corrections")
        return view(must_get(doc_id))

    @app.post("/api/search", dependencies=[Depends(auth)])
    async def search(body: SearchIn):
        toks = query_tokens(body.query)
        qv = await comp.embedder.embed(toks)
        rows = store.load_regions(INDEXED)
        groups: dict[tuple[str, int], list] = {}
        for r in rows:
            groups.setdefault((r["doc_id"], r["page"]), []).append(r)
        hits = []
        for (doc_id, page), regs in groups.items():
            vecs = np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in regs])
            hit = maxsim(qv, vecs, toks)
            hits.append(
                {
                    "doc_id": doc_id,
                    "page": page,
                    "filename": regs[0]["filename"],
                    "doc_type": regs[0]["doc_type"],
                    "score": round(hit.score, 4),
                    "matches": [
                        {
                            "token": t,
                            "text": regs[i]["text"],
                            "similarity": round(sim, 3),
                            "box": [regs[i]["x0"], regs[i]["y0"], regs[i]["x1"], regs[i]["y1"]],
                        }
                        for t, i, sim in hit.matches
                    ],
                }
            )
        hits.sort(key=lambda h: -h["score"])
        return {
            "query": body.query,
            "tokens": toks,
            "embedder": comp.embedder.name,
            "results": hits[: body.top_k],
        }

    @app.get("/api/stats", dependencies=[Depends(auth)])
    def stats():
        s = store.stats()
        by = s["by_status"]
        decided = sum(
            by.get(k, 0) for k in ("auto_approved", "needs_review", "approved", "rejected")
        )
        s["auto_rate"] = round((by.get("auto_approved", 0) / decided), 3) if decided else None
        s["pending_review"] = by.get("needs_review", 0)
        return s

    @app.get("/api/audit", dependencies=[Depends(auth)])
    def audit(limit: int = Query(100, le=500)):
        return store.list_audit(limit)

    @app.post("/api/admin/purge", dependencies=[Depends(auth)])
    def purge(who: str = Depends(actor)):
        n = purge_expired()
        store.audit(who, "purge", None, f"{n} documents")
        return {"purged": n}

    app.state.components = comp
    return app
