import json

from PIL import Image

from docintel.config import Settings
from docintel.ocr import FakeOcrEngine
from docintel.pipeline import DocumentProcessor
from docintel.render import to_pdf, to_png
from docintel.schemas import DocType
from docintel.vlm import ModelUsage, RuleExtractor

from .helpers import blank, make_components, png_bytes


class ExternalRecorder:
    """Stands in for a hosted model: records exactly what would leave the process."""

    name, external = "recorder", True

    def __init__(self, outputs=None):
        self.usage, self.images, self.texts, self.outputs = (
            ModelUsage(),
            [],
            [],
            list(outputs or []),
        )
        self.inner = RuleExtractor()

    async def extract(self, doc_type, images, ocr_text, previous_errors=None):
        self.usage.calls += 1
        self.images.append(images)
        self.texts.append(ocr_text)
        if self.outputs:
            return self.outputs.pop(0)
        return await self.inner.extract(doc_type, images, ocr_text, previous_errors)


async def run(comp, kind_png: bytes, doc_id="d1", **kw):
    comp.store.create_document(doc_id, "x.png", 30)
    await DocumentProcessor(comp).process(doc_id, kind_png, **kw)
    return comp.store.get_document(doc_id)


async def test_each_sample_takes_the_expected_route(comp, sample_png):
    expect = {
        "invoice": "auto_approved",
        "receipt": "auto_approved",
        "id_card": "auto_approved",
        "invoice_mismatch": "needs_review",
        "invoice_blurry": "needs_review",
    }
    for kind, status in expect.items():
        doc = await run(comp, sample_png(kind), f"doc-{kind}")
        assert doc["status"] == status, (kind, doc["route_reasons"])
    mismatch = comp.store.get_document("doc-invoice_mismatch")
    assert any("1528.00" in r for r in mismatch["route_reasons"])
    blurry = comp.store.get_document("doc-invoice_blurry")
    assert blurry["ocr_mean"] < 0.9 and blurry["doc_type"] == "invoice"


async def test_stored_artifacts_are_redacted(comp, sample_png, ocr):
    doc = await run(comp, sample_png("invoice"))
    pages = comp.store.get_pages("d1")
    stored = " ".join(ln["text"] for ln in pages[0]["lines"])
    for pii in ("jane.roe@example.com", "Jane Roe", "5550 1234", "DE89"):
        assert pii not in stored
    assert "[EMAIL]" in stored and "[NAME]" in stored and "[IBAN]" in stored
    red = Image.open(__import__("io").BytesIO(comp.store.read_image("d1", 1, "redacted")))
    assert "jane.roe@example.com" not in "\n".join(ocr.read(red).rows())
    assert comp.store.read_image("d1", 1, "original") is not None
    assert doc["pii"]["counts"]["email"] == 2


async def test_external_model_only_ever_sees_the_redacted_page(settings, ocr, sample_png):
    rec = ExternalRecorder()
    comp = make_components(settings, ocr, extractor=rec)
    doc = await run(comp, sample_png("invoice"))
    assert doc["sent_external"] == 1 and rec.usage.calls == 1
    sent_text = rec.texts[0]
    for pii in ("jane.roe@example.com", "Jane Roe", "+49", "DE89", "billing@"):
        assert pii not in sent_text
    assert "[EMAIL]" in sent_text and "INV-2043" in sent_text
    sent_img = rec.images[0][0]
    sent_ocr = "\n".join(ocr.read(sent_img).rows())
    assert "jane.roe@example.com" not in sent_ocr and "Jane Roe" not in sent_ocr
    assert "INV-2043" in sent_ocr, "the model still has what it needs to extract"
    assert doc["status"] == "auto_approved", "redaction must not cost the required fields"


async def test_redaction_before_the_model_can_be_switched_off(tmp_path, ocr, sample_png):
    s = Settings(_env_file=None, data_dir=str(tmp_path), audit_sample_rate=0, pii_before_llm=False)
    rec = ExternalRecorder()
    await run(make_components(s, ocr, extractor=rec), sample_png("invoice"))
    assert "jane.roe@example.com" in rec.texts[0]


async def test_id_cards_never_leave_the_process(settings, ocr, sample_png):
    rec = ExternalRecorder()
    comp = make_components(settings, ocr, extractor=rec)
    doc = await run(comp, sample_png("id_card"))
    assert rec.usage.calls == 0 and doc["sent_external"] == 0
    assert doc["models"]["extractor"] == "rule-based"
    assert doc["extraction"]["fields"]["full_name"]["value"] == "Maria Santos"


async def test_model_output_is_repaired_inside_the_pipeline(settings, ocr, sample_png):
    rec = ExternalRecorder(outputs=["{ definitely not json"])
    doc = await run(make_components(settings, ocr, extractor=rec), sample_png("receipt"))
    assert doc["extraction"]["repairs"] == 1 and doc["extraction"]["attempts"] == 2
    assert doc["status"] == "auto_approved"


async def test_a_model_that_never_produces_valid_output_routes_to_review(settings, ocr, sample_png):
    rec = ExternalRecorder(outputs=["x", "y", "z"])
    doc = await run(make_components(settings, ocr, extractor=rec), sample_png("receipt"))
    assert doc["status"] == "needs_review" and doc["extraction"]["fell_back"]
    assert any("valid structured output" in r for r in doc["route_reasons"])


async def test_unreadable_page_is_rejected(settings):
    ocr = FakeOcrEngine([[("smudge", (10, 10, 100, 30), 0.2)]])
    doc = await run(make_components(settings, ocr), png_bytes(blank()))
    assert doc["status"] == "rejected" and "unreadable" in doc["route_reasons"][0]


async def test_blank_page_is_rejected_for_having_no_text(settings):
    doc = await run(make_components(settings, FakeOcrEngine([[]])), png_bytes(blank()))
    assert doc["status"] == "rejected" and "no text" in doc["route_reasons"][0]


async def test_corrupt_upload_marks_the_document_failed_without_raising(comp):
    doc = await run(comp, b"\x89PNG not really an image")
    assert doc["status"] == "failed" and "could not read" in doc["error"]
    assert comp.store.list_audit()[0]["action"] == "process_failed"


async def test_multi_page_pdf(comp, samples):
    pdf = to_pdf([samples("invoice").image, samples("receipt").image])
    doc = await run(comp, pdf)
    assert doc["page_count"] == 2
    assert len(comp.store.get_pages("d1")) == 2
    pages = {r["page"] for r in comp.store.load_regions(("auto_approved", "needs_review"))}
    assert pages == {1, 2}


async def test_reprocess_with_a_forced_type(comp, samples):
    img = samples("receipt").image
    doc = await run(comp, to_png(img), forced_type=DocType.invoice)
    assert doc["doc_type"] == "invoice" and doc["status"] == "needs_review"


async def test_index_contains_only_masked_text(comp, sample_png):
    await run(comp, sample_png("invoice"))
    texts = " ".join(r["text"] for r in comp.store.load_regions(("auto_approved",)))
    assert "jane.roe@example.com" not in texts and "[EMAIL]" in texts
    assert json.dumps(comp.store.get_document("d1")["pii"]["counts"])
