import json

from PIL import Image

from docintel.confidence import line_item_confidence, normalize_value, score_fields, validate
from docintel.extraction import extract_structured
from docintel.ocr import FakeOcrEngine
from docintel.routing import Thresholds, audit_sampled, decide
from docintel.schemas import DocType, empty_extraction
from docintel.vlm import ModelUsage, RuleExtractor, classify


class ScriptedExtractor:
    """Returns canned raw outputs in order, and records what it was asked."""

    name, external = "scripted", False

    def __init__(self, outputs):
        self.outputs, self.calls, self.usage = list(outputs), [], ModelUsage()

    async def extract(self, doc_type, images, ocr_text, previous_errors=None):
        self.calls.append(previous_errors)
        self.usage.calls += 1
        return self.outputs.pop(0)


def valid(doc_type=DocType.receipt, **values):
    e = empty_extraction(doc_type)
    for k, v in values.items():
        e["fields"][k] = {"value": v, "confidence": 0.9}
    return json.dumps(e)


# ---------------------------------------------------------------- constrained output + repair


async def test_valid_output_passes_first_time():
    ex = ScriptedExtractor([valid(total="9.99")])
    r = await extract_structured(ex, DocType.receipt, [], "")
    assert (r.attempts, r.repairs, r.fell_back) == (1, 0, False)
    assert r.data["fields"]["total"]["value"] == "9.99"


async def test_invalid_json_is_repaired_with_the_errors_fed_back():
    ex = ScriptedExtractor(["not json at all", valid(total="5.00")])
    r = await extract_structured(ex, DocType.receipt, [], "")
    assert (r.attempts, r.repairs, r.fell_back) == (2, 1, False)
    assert ex.calls[0] is None
    assert "not valid JSON" in ex.calls[1][0]


async def test_schema_violation_is_repaired():
    bad = json.loads(valid(total="5.00"))
    bad["fields"]["total"]["confidence"] = 4  # outside 0..1
    del bad["fields"]["tax"]
    ex = ScriptedExtractor([json.dumps(bad), valid(total="5.00")])
    r = await extract_structured(ex, DocType.receipt, [], "")
    assert r.repairs == 1
    assert any("confidence" in e or "tax" in e for e in ex.calls[1])


async def test_gives_up_after_max_repairs_with_an_all_null_extraction():
    ex = ScriptedExtractor(["{}", "[]", "oops"])
    r = await extract_structured(ex, DocType.receipt, [], "", max_repairs=2)
    assert (r.attempts, r.fell_back) == (3, True)
    assert all(f["value"] is None for f in r.data["fields"].values())


# ---------------------------------------------------------------- rule extractor + classifier


INVOICE_TEXT = """Northwind Analytics GmbH  INVOICE
Invoice No: INV-2043
Invoice date: 14 Mar 2026
Due date: 13 Apr 2026
Name: Jane Roe
Email: jane.roe@example.com
Description  Qty  Unit price  Amount
Data pipeline audit  2  450.00  900.00
Dashboard setup  1  300.00  300.00
Subtotal: EUR 1,200.00
Tax (19%): EUR 228.00
Total: EUR 1,428.00
Payment by transfer to IBAN DE89 3704 0044 0532 0130 00"""


async def test_rule_extractor_parses_an_invoice():
    r = await extract_structured(RuleExtractor(), DocType.invoice, [], INVOICE_TEXT)
    f = {k: v["value"] for k, v in r.data["fields"].items()}
    assert f["invoice_number"] == "INV-2043" and f["total"] == "1,428.00" and f["currency"] == "EUR"
    assert f["vendor_name"] == "Northwind Analytics GmbH"
    assert [i["description"] for i in r.data["line_items"]] == [
        "Data pipeline audit",
        "Dashboard setup",
    ]


async def test_rule_extractor_returns_null_for_redacted_placeholders_and_page_markers():
    text = "--- page 1 ---\n" + INVOICE_TEXT.replace("Jane Roe", "[NAME]").replace(
        "jane.roe@example.com", "[EMAIL]"
    )
    r = await extract_structured(RuleExtractor(), DocType.invoice, [], text)
    f = r.data["fields"]
    assert f["bill_to_name"]["value"] is None and f["bill_to_email"]["value"] is None
    assert f["vendor_name"]["value"] == "Northwind Analytics GmbH"


def test_classifier():
    assert classify(INVOICE_TEXT)[0] is DocType.invoice
    assert classify("Blue Market\nThank you!\nCard: 4242\nTotal: 5.00")[0] is DocType.receipt
    assert (
        classify("IDENTITY CARD\nDate of birth: x\nDocument No: y\nNationality: z")[0]
        is DocType.id_card
    )
    assert classify("What is the meaning of life")[0] is DocType.other
    weak_type, weak_conf = classify("INVOICE only")
    assert weak_type is DocType.invoice and weak_conf < 0.6


# ---------------------------------------------------------------- confidence and validation


def page(*lines, conf=0.98):
    eng = FakeOcrEngine(
        [[(t, (10, 10 + 30 * i, 400, 36 + 30 * i), conf) for i, t in enumerate(lines)]]
    )
    return eng.read(Image.new("RGB", (500, 300)))


def extraction(**values):
    e = empty_extraction(DocType.invoice)
    for k, v in values.items():
        value, conf = v if isinstance(v, tuple) else (v, 0.95)
        e["fields"][k] = {"value": value, "confidence": conf}
    return e


def test_grounded_values_score_high_and_hallucinations_are_capped():
    pg = page("Invoice No: INV-2043", "Total: EUR 1,428.00")
    scores = {
        s.name: s
        for s in score_fields(
            extraction(invoice_number="INV-2043", total="1,428.00", vendor_name="Acme Corp"), [pg]
        )
    }
    assert scores["invoice_number"].confidence > 0.9 and scores["invoice_number"].grounded
    assert scores["total"].confidence > 0.9
    ghost = scores["vendor_name"]
    assert not ghost.grounded and ghost.confidence <= 0.5
    assert "possible hallucination" in ghost.issues[0]


def test_confidence_falls_with_ocr_confidence_and_model_confidence():
    sure = score_fields(
        extraction(invoice_number=("INV-2043", 0.99)), [page("Invoice No: INV-2043", conf=0.99)]
    )[1]
    shaky_ocr = score_fields(
        extraction(invoice_number=("INV-2043", 0.99)), [page("Invoice No: INV-2043", conf=0.55)]
    )[1]
    shaky_model = score_fields(
        extraction(invoice_number=("INV-2043", 0.4)), [page("Invoice No: INV-2043", conf=0.99)]
    )[1]
    assert sure.confidence > shaky_ocr.confidence and sure.confidence > shaky_model.confidence


def test_numbers_and_dates_are_grounded_by_value_not_by_format():
    pg = page("Total: 1.428,00", "Date: 14.03.2026")
    s = {
        x.name: x
        for x in score_fields(extraction(total="1,428.00", invoice_date="14 Mar 2026"), [pg])
    }
    assert s["total"].grounding == 1.0 and s["invoice_date"].grounding == 1.0
    assert normalize_value("money", "1.428,00") == "1428.00"


def test_near_miss_text_gets_partial_grounding():
    s = score_fields(extraction(vendor_name="Northwind Analytics"), [page("Northwlnd Analytics")])[
        0
    ]
    assert 0.5 < s.grounding < 1.0


def test_redacted_placeholders_are_not_penalised():
    s = score_fields(extraction(bill_to_name="[NAME]"), [page("Name: [NAME]")])
    assert next(x for x in s if x.name == "bill_to_name").redacted


def test_unreadable_values_are_flagged():
    s = score_fields(extraction(total=("twelve", 0.99)), [page("Total: twelve")])
    total = next(x for x in s if x.name == "total")
    assert total.confidence <= 0.4 and "could not read" in total.issues[-1]


def codes(issues):
    return {i.code for i in issues}


def test_invoice_arithmetic_checks():
    ok = extraction(
        vendor_name="A",
        invoice_number="1",
        invoice_date="2026-03-14",
        currency="EUR",
        subtotal="100",
        tax="19",
        total="119",
    )
    assert validate(DocType.invoice, ok) == []
    bad = extraction(
        vendor_name="A",
        invoice_number="1",
        invoice_date="2026-03-14",
        currency="EUR",
        subtotal="100",
        tax="19",
        total="150",
    )
    assert "totals_mismatch" in codes(validate(DocType.invoice, bad))
    # rounding inside the tolerance is fine
    near = extraction(
        vendor_name="A",
        invoice_number="1",
        invoice_date="2026-03-14",
        currency="EUR",
        subtotal="100",
        tax="19",
        total="119.01",
    )
    assert validate(DocType.invoice, near, tolerance=0.02) == []


def test_line_items_must_add_up_to_the_subtotal():
    e = extraction(
        vendor_name="A",
        invoice_number="1",
        invoice_date="2026-03-14",
        currency="EUR",
        subtotal="100",
        total="100",
    )
    e["line_items"] = [
        {
            "description": "x",
            "quantity": "2",
            "unit_price": "30",
            "amount": "60",
            "confidence": 0.9,
        },
        {
            "description": "y",
            "quantity": "1",
            "unit_price": "30",
            "amount": "30",
            "confidence": 0.9,
        },
    ]
    assert "lines_mismatch" in codes(validate(DocType.invoice, e))


def test_required_fields_and_format_checks():
    e = extraction(
        iban="DE00 0000 0000 0000 0000 00",
        due_date="2026-01-01",
        invoice_date="2026-02-01",
        currency="ZZZ",
    )
    c = codes(validate(DocType.invoice, e))
    assert {"missing_required", "iban_checksum", "due_before_invoice", "bad_currency"} <= c


def test_id_checks():
    e = empty_extraction(DocType.id_card)
    for k, v in {
        "full_name": "A B",
        "document_number": "X1",
        "date_of_birth": "2000-01-01",
        "expiry_date": "1999-01-01",
    }.items():
        e["fields"][k] = {"value": v, "confidence": 0.9}
    assert {"expiry_before_birth", "expired"} <= codes(validate(DocType.id_card, e))


def test_line_item_confidence_uses_grounding():
    e = extraction()
    e["line_items"] = [
        {
            "description": "Data pipeline audit",
            "quantity": "1",
            "unit_price": "1",
            "amount": "1",
            "confidence": 0.9,
        }
    ]
    assert line_item_confidence(e, [page("Data pipeline audit")]) > 0.9
    assert line_item_confidence(e, [page("something else")]) < 0.7
    assert line_item_confidence(extraction(), [page("x")]) is None


# ---------------------------------------------------------------- routing thresholds


def route(fields, issues=(), ocr=0.98, doc_type=DocType.invoice, th=None, **kw):
    pg = page(*[f"{k}: {v[0]}" for k, v in fields.items()], conf=ocr)
    e = extraction(**fields)
    scores = score_fields(e, [pg])
    return decide(
        "doc-1",
        doc_type,
        scores,
        list(issues),
        ocr,
        True,
        th or Thresholds(audit_sample_rate=0),
        **kw,
    )


GOOD = {
    "vendor_name": ("Acme", 0.97),
    "invoice_number": ("INV-1", 0.97),
    "invoice_date": ("2026-03-14", 0.97),
    "currency": ("EUR", 0.97),
    "total": ("119.00", 0.97),
}


def test_all_confident_and_checks_pass_is_auto_approved():
    r = route(GOOD)
    assert r.decision == "auto_approved"


def test_one_weak_required_field_sends_it_to_review_and_names_it():
    weak = {**GOOD, "total": ("119.00", 0.2)}
    r = route(weak, th=Thresholds(auto_approve_min=0.95, audit_sample_rate=0))
    assert r.decision == "needs_review" and any(
        x.startswith("total: confidence") for x in r.reasons
    )


def test_threshold_is_the_dial():
    fields = {**GOOD, "total": ("119.00", 0.7)}
    strict = route(fields, th=Thresholds(auto_approve_min=0.95, audit_sample_rate=0))
    loose = route(fields, th=Thresholds(auto_approve_min=0.5, audit_sample_rate=0))
    assert (strict.decision, loose.decision) == ("needs_review", "auto_approved")


def test_missing_required_field_and_failed_checks_go_to_review():
    partial = {k: v for k, v in GOOD.items() if k != "total"}
    assert any("total: missing" in x for x in route(partial).reasons)
    from docintel.confidence import Issue

    r = route(GOOD, issues=[Issue("error", "total", "totals_mismatch", "totals disagree")])
    assert r.decision == "needs_review" and "check failed: totals disagree" in r.reasons
    assert (
        route(GOOD, issues=[Issue("warning", "iban", "iban_checksum", "x")]).decision
        == "auto_approved"
    )


def test_unreadable_pages_are_rejected_not_reviewed():
    r = route(GOOD, ocr=0.3)
    assert r.decision == "rejected" and "unreadable" in r.reasons[0]
    no_text = decide("d", DocType.invoice, [], [], 0.0, False, Thresholds())
    assert no_text.decision == "rejected"


def test_unknown_type_failed_extraction_and_uncertain_type_go_to_review():
    assert "document type not recognised" in route(GOOD, doc_type=DocType.other).reasons
    assert any("valid structured output" in x for x in route(GOOD, extraction_failed=True).reasons)
    assert any("uncertain" in x for x in route(GOOD, type_confidence=0.4).reasons)


def test_audit_sampling_is_deterministic_and_roughly_the_requested_rate():
    assert not audit_sampled("x", 0) and audit_sampled("x", 1.0)
    hits = sum(audit_sampled(f"doc-{i}", 0.1) for i in range(5000))
    assert 380 < hits < 620
    assert audit_sampled("doc-7", 0.5) == audit_sampled("doc-7", 0.5)
    sampled = next(f"d{i}" for i in range(500) if audit_sampled(f"d{i}", 0.3))
    pg = page("x")
    r = decide(
        sampled,
        DocType.invoice,
        score_fields(extraction(**GOOD), [page(*[f"{k}: {v[0]}" for k, v in GOOD.items()])]),
        [],
        0.98,
        True,
        Thresholds(audit_sample_rate=0.3),
    )
    assert r.decision == "needs_review" and "audit sample" in r.reasons[0]
    _ = pg
