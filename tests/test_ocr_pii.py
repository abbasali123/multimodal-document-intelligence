import numpy as np
from PIL import Image, ImageDraw, ImageFont

from docintel.ocr import FakeOcrEngine, OcrChar, OcrLine, OcrPage, rebuild_spaces, word_segments
from docintel.pii import (
    ALL_TYPES,
    detect_line,
    detect_pii,
    mask_lines,
    mask_text,
    mask_value,
    redact_image,
    redaction_boxes,
)


def page_of(*texts: str) -> OcrPage:
    eng = FakeOcrEngine(
        [[(t, (10, 10 + 40 * i, 10 + 14 * len(t), 40 + 40 * i), 0.99) for i, t in enumerate(texts)]]
    )
    return eng.read(Image.new("RGB", (900, 400), "white"))


# ---------------------------------------------------------------- OCR geometry


def test_word_segments_split_on_blank_columns():
    img = Image.new("L", (400, 40), 255)
    d = ImageDraw.Draw(img)
    f = ImageFont.load_default(size=24)
    d.text((10, 5), "Hello", font=f, fill=0)
    d.text((140, 5), "World", font=f, fill=0)
    segs = word_segments(np.array(img), (0, 0, 400, 40))
    assert len(segs) == 2
    assert segs[0][1] < 140 <= segs[1][0] + 2


def test_rebuild_spaces_uses_segments_and_trusts_recogniser_spaces():
    segs = [(0, 40), (60, 100)]
    chars = [("a", 5, 15), ("b", 20, 30), ("c", 65, 75), ("d", 80, 90)]
    assert "".join(c.ch for c in rebuild_spaces(chars, segs, 20)) == "ab cd"
    # a space the recogniser emitted inside one segment is kept as a single space
    chars = [("a", 5, 15), (" ", 15, 16), ("b", 20, 30)]
    assert "".join(c.ch for c in rebuild_spaces(chars, [(0, 40)], 20)) == "a b"


def test_rebuild_spaces_keeps_digit_groups_together_and_marks_columns():
    segs = [(0, 30), (36, 66)]
    chars = [("1", 5, 12), ("2", 40, 47)]
    assert "".join(c.ch for c in rebuild_spaces(chars, segs, 20)) == "12"
    wide = [(0, 30), (200, 230)]
    chars = [("a", 5, 12), ("b", 205, 212)]
    assert "".join(c.ch for c in rebuild_spaces(chars, wide, 20)) == "a  b"


def test_span_box_uses_character_geometry():
    line = OcrLine(
        "ab cd",
        (0, 0, 50, 10),
        0.9,
        [OcrChar(c, i * 10, i * 10 + 10) for i, c in enumerate("ab cd")],
    )
    assert line.span_box(3, 5) == (30, 0, 50, 10)
    est = OcrLine("abcd", (0, 0, 40, 10), 0.9, [])
    assert est.span_box(2, 4) == (20, 0, 40, 10)


def test_rows_join_boxes_on_the_same_baseline():
    eng = FakeOcrEngine(
        [
            [
                ("Qty", (300, 100, 340, 120), 0.9),
                ("Description", (10, 100, 150, 122), 0.9),
                ("Total", (10, 160, 80, 180), 0.9),
            ]
        ]
    )
    assert eng.read(Image.new("RGB", (400, 300))).rows() == ["Description  Qty", "Total"]


def test_real_ocr_reads_text_with_spaces(ocr, samples):
    page = ocr.read(samples("invoice").image)
    rows = "\n".join(page.rows())
    assert "Invoice No: INV-2043" in rows
    assert "Invoice date: 14 Mar 2026" in rows
    assert "Data pipeline audit  2  450.00  900.00" in rows
    assert page.mean_conf > 0.9


# ---------------------------------------------------------------- PII detection


def kinds(text, wanted=ALL_TYPES):
    return {(s.type, s.text) for s in detect_line(text, 0, wanted)}


def test_detects_checksummed_types_only_when_valid():
    assert ("iban", "DE89 3704 0044 0532 0130 00") in kinds(
        "Pay to DE89 3704 0044 0532 0130 00 today"
    )
    assert not [k for k in kinds("Ref DE89 3704 0044 0532 0130 01") if k[0] == "iban"]
    assert ("credit_card", "4242 4242 4242 4242") in kinds("Card: 4242 4242 4242 4242")
    assert not [k for k in kinds("Order 4242 4242 4242 4241") if k[0] == "credit_card"]


def test_invoice_numbers_and_amounts_are_not_pii():
    assert kinds("Invoice No: INV-2043  Total: EUR 1,428.00  Qty 2  450.00 900.00") == set()


def test_phone_needs_a_prefix_or_a_label():
    assert ("phone", "+49 30 5550 1234") in kinds("Phone: +49 30 5550 1234")
    assert any(k[0] == "phone" for k in kinds("Tel: 030 5550 1234"))
    assert not any(k[0] == "phone" for k in kinds("Reference 030 5550 1234 987"))


def test_label_driven_types():
    assert ("person_name", "Jane Roe") in kinds("Name: Jane Roe")
    assert ("person_name", "Jane Roe") in kinds("Bill to: Jane Roe")
    assert ("date_of_birth", "03 Aug 1991") in kinds("Date of birth: 03 Aug 1991")
    assert ("id_number", "X1234567") in kinds("Document No: X1234567")
    assert not any(k[0] == "date_of_birth" for k in kinds("Invoice date: 14 Mar 2026"))
    assert ("ssn", "123-45-6789") in kinds("SSN 123-45-6789")


def test_wanted_types_filter():
    assert kinds("jane@example.com +49 30 5550 1234", {"email"}) == {("email", "jane@example.com")}


def test_known_names_are_found_on_any_line():
    page = page_of("Payment received from Jane Roe", "Thank you")
    assert not detect_pii(page, {"person_name"})
    spans = detect_pii(page, {"person_name"}, known_names=["jane roe"])
    assert [(s.line, s.text) for s in spans] == [(0, "Jane Roe")]


def test_overlapping_detectors_do_not_double_count():
    spans = detect_line("Email: a.b@example.com", 0, ALL_TYPES)
    assert len(spans) == 1 and spans[0].type == "email"


# ---------------------------------------------------------------- redaction


def test_mask_text_and_values():
    page = page_of("Name: Jane Roe", "Email: jane.roe@example.com", "Total: 10.00")
    spans = detect_pii(page, ALL_TYPES)
    assert mask_text(page, spans).splitlines() == ["Name: [NAME]", "Email: [EMAIL]", "Total: 10.00"]
    assert mask_lines(page, spans)[2] == "Total: 10.00"
    assert mask_value("Jane Roe", spans) == "[NAME]"
    assert mask_value("EUR 10.00", spans) == "EUR 10.00"
    assert mask_value(None, spans) is None


def test_redaction_blacks_out_only_the_sensitive_span():
    img = Image.new("RGB", (900, 120), "white")
    ImageDraw.Draw(img).rectangle((0, 0, 899, 119), fill=(250, 250, 250))
    page = page_of("Email: jane@example.com")
    spans = detect_pii(page, ALL_TYPES)
    boxes = [b for _, b in redaction_boxes(page, spans)]
    out = redact_image(img, boxes)
    x0, y0, x1, y1 = boxes[0]
    assert out.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) == (0, 0, 0)
    label_x = 10 + 14 * 2  # inside "Email:", which is not PII
    assert out.getpixel((label_x, 20)) == (250, 250, 250)
    assert img.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) == (250, 250, 250), (
        "the original must not be modified"
    )


def test_real_ocr_redaction_removes_pii_from_the_pixels(ocr, samples):
    sm = samples("invoice")
    page = ocr.read(sm.image)
    spans = detect_pii(page, ALL_TYPES)
    assert {s.type for s in spans} >= {"email", "phone", "iban", "person_name"}
    redacted = redact_image(sm.image, [b for _, b in redaction_boxes(page, spans)])
    again = "\n".join(ocr.read(redacted).rows())
    for leaked in ("jane.roe@example.com", "Jane Roe", "5550", "3704"):
        assert leaked not in again, f"{leaked!r} survived redaction"
    assert "INV-2043" in again and "1,428.00" in again, "non-PII content must stay readable"
