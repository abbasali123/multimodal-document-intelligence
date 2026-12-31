# Multimodal Document Intelligence

Documents as images: **OCR → PII redaction → vision-language extraction with constrained output → confidence scoring → routing to a human review queue**, plus **ColPali-style page retrieval**. FastAPI backend, React + Vite + TypeScript frontend.

| | |
|---|---|
| ![Documents](docs/screenshots/01-documents.png) | ![Invoice](docs/screenshots/02-invoice-redacted.png) |
| ![Review](docs/screenshots/03-mismatch-review.png) | ![Search](docs/screenshots/05-page-search.png) |

More: [review queue](docs/screenshots/04-review-queue.png) · [approved with a correction](docs/screenshots/06-approved-with-correction.png) · [ID card, processed locally](docs/screenshots/07-id-card-local.png) · [controls & audit log](docs/screenshots/08-controls-audit.png)

## How it works

```mermaid
flowchart LR
  U[Upload PNG / JPEG / PDF] --> R[Render pages]
  R --> O[Local OCR<br/>RapidOCR]
  O --> C[Classify type<br/>local keyword vote]
  O --> P[PII detection]
  P --> X[Redact image + mask text]
  X -->|id_card: never| V
  X --> V[Vision-language model<br/>strict JSON schema]
  V --> A[Validate + repair loop]
  A --> S[Field confidence<br/>+ cross-field checks]
  S --> T{Routing}
  T -->|confident, checks pass| OK[auto_approved]
  T -->|doubt| Q[needs_review]
  T -->|unreadable| RJ[rejected]
  X --> I[Masked-text region index]
  I --> SR[MaxSim page search]
```

1. **Render** – PDFs via pypdfium2, images via Pillow.
2. **OCR** – RapidOCR (PP-OCRv4 ONNX, models ship inside the wheel; no downloads). Word spacing is rebuilt from pixel projections and per-character boxes, which also give exact boxes for redaction.
3. **PII** – email, IBAN (mod-97), card (Luhn), SSN, phone, and label-driven name / date of birth / ID number. Spans are mapped to boxes and blacked out.
4. **Extraction** – `gpt-4o-mini` sees only the **redacted** image and masked OCR text. Output is decoded against a **strict JSON schema** (`response_format: json_schema`), then validated with pydantic; on failure the errors are fed back for a bounded repair loop, and on exhaustion a local rule-based parser takes over.
5. **Confidence** – per field: `0.45·model + 0.35·grounding (is the value actually in the OCR text?) + 0.20·OCR confidence`. Ungrounded values are capped at 0.5, unparseable typed values at 0.4.
6. **Checks** – required fields, money/date/currency formats, IBAN/Luhn/email, subtotal + tax = total, line items = subtotal, qty × unit = amount, due ≥ invoice date, ID expiry.
7. **Routing** – `rejected` if OCR is unreadable; `needs_review` on unsure type, fallback extraction, a missing or low-confidence required field, any failed error-level check or weak line items; otherwise `auto_approved`, with a deterministic audit sample (default 5 %) sent to review anyway. Every decision lists its reasons in the UI.
8. **Retrieval** – ColPali-style late interaction: each page is a set of region vectors, each query token takes its best-matching region, scores are averaged (MaxSim) and the winning regions are highlighted on the page.

### Two honest notes
- **Retrieval encoder.** Real ColPali needs a GPU and Hugging Face weights. The encoder here is an interface: regions come from OCR text and are embedded with `text-embedding-3-small` (or an offline hashed n-gram embedder). The MaxSim mechanics and highlighting are the same; swapping in a vision encoder only changes the `Embedder`.
- **Constrained decoding.** This is provider-side schema enforcement plus a validator/repair loop, not token-level grammar masking of a local model.

## Compliance notes

This project provides controls that *support* a compliance programme (GDPR-style minimisation, retention and erasure). **It is not a certification and makes no such claim.**

| Topic | What the code does |
|---|---|
| Data flow | Upload → local OCR → PII redaction → *redacted* image and masked text to the model → store. The model provider never receives the original image or unmasked PII (`PII_BEFORE_LLM`). |
| Local-only types | `id_card` is never sent to an external model; the local parser is used. |
| Search index | Built from masked text only. |
| Original images | Stored on disk, **not served** unless `SERVE_ORIGINALS=true`; each original view is audited. Unmasked values are gated the same way. |
| Retention | Each document has `expires_at` (`RETENTION_DAYS`, default 30). An hourly loop, `docintel purge` and `POST /api/admin/purge` delete expired data. |
| Erasure | `DELETE /api/documents/{id}` removes the record, regions, reviews and page images. |
| Audit | Uploads, processing outcomes, reviews, original views, purges and deletions are logged with actor and time (`GET /api/audit`). |
| Access | Optional `X-API-Key`; reviewer identity via `X-Reviewer`. Put real SSO in front for production. |
| Left to the operator | Encryption at rest (use an encrypted volume), TLS, network policy, a DPA with the model provider, and retention of the audit log itself. |

## Run it

```bash
cp .env.example .env        # set OPENAI_API_KEY
make up                     # API :8000, UI http://localhost:3000
```

Local development:

```bash
make install
make dev                                   # API on :8000
npm --prefix frontend run dev              # UI on :5173
```

The UI has synthetic sample documents (invoice, receipt, ID card, a totals mismatch and a blurry scan) so you can try every route without your own files. `make test` runs backend and frontend tests; they use fake models and never call a paid API.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | – | Vision model and embeddings |
| `VLM_MODEL` / `EMBEDDING_MODEL` | `gpt-4o-mini` / `text-embedding-3-small` | |
| `DEMO_MODE` | `false` | Force the fully offline path (rule extractor + hashed embedder) |
| `AUTO_APPROVE_MIN` | `0.90` | Every required field must reach this to skip review |
| `UNREADABLE_OCR_MIN` | `0.45` | Mean OCR confidence below this → rejected |
| `AUDIT_SAMPLE_RATE` | `0.05` | Share of confident documents reviewed anyway |
| `TOTALS_TOLERANCE` | `0.02` | Rounding allowance for totals checks |
| `PII_TYPES` | all | Which detectors run |
| `PII_BEFORE_LLM` | `true` | Redact before any model call |
| `SERVE_ORIGINALS` | `false` | Serve un-redacted pages and values |
| `RETENTION_DAYS` | `30` | Purge age |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | `15` / `10` | Limits |
| `API_KEY` | – | Require `X-API-Key` |

## API

`GET /api/health|config|stats|audit` · `POST /api/documents` (multipart) · `GET /api/documents[?status=]` · `GET|DELETE /api/documents/{id}` · `GET /api/documents/{id}/pages` · `GET /api/documents/{id}/pages/{n}/image?variant=redacted|original` · `POST /api/documents/{id}/reprocess` · `GET /api/review/queue` · `POST /api/documents/{id}/review` · `POST /api/search` · `GET|POST /api/samples[/{kind}]` · `POST /api/admin/purge`

## Tests

98 backend tests (schema validation, redaction geometry, PII detectors, repair loop, confidence, routing thresholds with fake models, audit sampling, retrieval, pipeline with real OCR, HTTP API including masking, retention and erasure) and 9 frontend tests (vitest). CI (`.github/workflows/ci.yml`) runs ruff, pytest, frontend typecheck/test/build and a Docker build.

## Layout

```
src/docintel/   config, schemas, render, ocr, pii, vlm, extraction, confidence,
                routing, retrieval, store, pipeline, samples, api/, cli
tests/          backend tests
frontend/       React + Vite + TypeScript UI (nginx in Docker)
docs/screenshots/
```

Real-model measurements from a run through Docker with `gpt-4o-mini`: samples processed in 18–36 s each (OCR ≈ 1.5 s of that); the invoice, receipt and the ID card routed straight through, the totals mismatch and the blurry scan went to review.
