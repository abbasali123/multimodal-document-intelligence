"""Synthetic documents with known ground truth.

All people, companies, account numbers and cards are invented. The IBAN and card number are the
public checksum-valid test values, so the PII detectors can be exercised without real data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SAMPLE_KINDS = ["invoice", "receipt", "id_card", "invoice_mismatch", "invoice_blurry"]


@dataclass
class SampleDoc:
    kind: str
    doc_type: str
    image: Image.Image
    truth: dict[str, str | None]
    description: str
    lines: list[tuple[str, tuple[int, int, int, int]]] = field(default_factory=list)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


class _Page:
    def __init__(self, w: int, h: int, bg: str = "white"):
        self.img = Image.new("RGB", (w, h), bg)
        self.d = ImageDraw.Draw(self.img)
        self.lines: list[tuple[str, tuple[int, int, int, int]]] = []

    def text(self, xy: tuple[int, int], s: str, size: int = 28, fill: str = "#111") -> None:
        f = _font(size)
        self.d.text(xy, s, font=f, fill=fill)
        x0, y0, x1, y1 = self.d.textbbox(xy, s, font=f)
        self.lines.append((s, (x0, y0, x1, y1)))

    def rule(self, y: int, x0: int = 60, x1: int | None = None) -> None:
        self.d.line([(x0, y), ((x1 or self.img.width - 60), y)], fill="#999", width=2)


def _invoice(total_override: str | None = None, kind: str = "invoice") -> SampleDoc:
    p = _Page(1240, 1500)
    p.text((60, 60), "Northwind Analytics GmbH", 44)
    p.text((60, 120), "Friedrichstrasse 112, 10117 Berlin", 26, "#444")
    p.text((60, 155), "billing@northwind-analytics.example", 26, "#444")
    p.text((820, 70), "INVOICE", 52)
    p.text((820, 150), "Invoice No: INV-2043", 28)
    p.text((820, 190), "Invoice date: 14 Mar 2026", 28)
    p.text((820, 230), "Due date: 13 Apr 2026", 28)
    p.rule(300)
    p.text((60, 330), "Bill to:", 28, "#444")
    p.text((60, 370), "Name: Jane Roe", 30)
    p.text((60, 410), "Email: jane.roe@example.com", 28)
    p.text((60, 450), "Phone: +49 30 5550 1234", 28)
    p.rule(530)
    p.text((60, 560), "Description", 28, "#444")
    p.text((640, 560), "Qty", 28, "#444")
    p.text((780, 560), "Unit price", 28, "#444")
    p.text((1000, 560), "Amount", 28, "#444")
    items = [
        ("Data pipeline audit", "2", "450.00", "900.00"),
        ("Dashboard setup", "1", "300.00", "300.00"),
    ]
    y = 620
    for desc, qty, unit, amt in items:
        p.text((60, y), desc, 28)
        p.text((650, y), qty, 28)
        p.text((780, y), unit, 28)
        p.text((1000, y), amt, 28)
        y += 50
    p.rule(y + 20)
    total = total_override or "1,428.00"
    p.text((700, y + 50), "Subtotal: EUR 1,200.00", 28)
    p.text((700, y + 95), "Tax (19%): EUR 228.00", 28)
    p.text((700, y + 145), f"Total: EUR {total}", 34)
    p.text((60, y + 260), "Payment by transfer to IBAN DE89 3704 0044 0532 0130 00", 26, "#444")
    p.text((60, y + 300), "Thank you for your business.", 26, "#444")
    truth = {
        "vendor_name": "Northwind Analytics GmbH",
        "invoice_number": "INV-2043",
        "invoice_date": "2026-03-14",
        "due_date": "2026-04-13",
        "currency": "EUR",
        "subtotal": "1200.00",
        "tax": "228.00",
        "total": total.replace(",", ""),
        "bill_to_name": "Jane Roe",
        "bill_to_email": "jane.roe@example.com",
        "iban": "DE89370400440532013000",
    }
    desc = {
        "invoice": "A clean invoice with a bill-to person, e-mail, phone and IBAN.",
        "invoice_mismatch": "The printed total does not equal subtotal plus tax, so it must go to review.",
    }[kind]
    return SampleDoc(kind, "invoice", p.img, truth, desc, p.lines)


def _receipt() -> SampleDoc:
    p = _Page(800, 1100, "#fdfdfb")
    p.text((200, 50), "Blue Bottle Market", 42)
    p.text((200, 105), "27 Harbour Road", 24, "#555")
    p.text((60, 170), "Date: 2026-03-02   Time: 18:41", 26)
    p.rule(220, 60, 740)
    rows = [
        ("Oat milk 1L", "2.40"),
        ("Sourdough loaf", "4.10"),
        ("Olive oil 500ml", "9.80"),
        ("Coffee beans 250g", "7.50"),
    ]
    y = 250
    for name, price in rows:
        p.text((60, y), name, 26)
        p.text((600, y), price, 26)
        y += 44
    p.rule(y + 10, 60, 740)
    p.text((60, y + 30), "Tax (7%): GBP 1.67", 26)
    p.text((60, y + 80), "Total: GBP 25.47", 34)
    p.text((60, y + 160), "Card: 4242 4242 4242 4242", 26)
    p.text((60, y + 205), "Thank you!", 26, "#555")
    truth = {
        "merchant": "Blue Bottle Market",
        "date": "2026-03-02",
        "currency": "GBP",
        "total": "25.47",
        "tax": "1.67",
        "card_number": "4242424242424242",
    }
    return SampleDoc(
        "receipt",
        "receipt",
        p.img,
        truth,
        "A till receipt that prints a full card number.",
        p.lines,
    )


def _id_card() -> SampleDoc:
    p = _Page(1000, 640, "#eef3fb")
    p.text((50, 40), "IDENTITY CARD", 44, "#1d3a7a")
    p.text((50, 130), "Full name: Maria Santos", 34)
    p.text((50, 190), "Document No: X1234567", 32)
    p.text((50, 250), "Date of birth: 03 Aug 1991", 32)
    p.text((50, 310), "Expiry date: 12 Jun 2030", 32)
    p.text((50, 370), "Nationality: Portuguese", 32)
    p.text((50, 480), "Issued by the Municipality of Porto", 24, "#555")
    truth = {
        "full_name": "Maria Santos",
        "document_number": "X1234567",
        "date_of_birth": "1991-08-03",
        "expiry_date": "2030-06-12",
        "nationality": "Portuguese",
    }
    return SampleDoc(
        "id_card",
        "id_card",
        p.img,
        truth,
        "An identity card: every key field is personal data.",
        p.lines,
    )


def _degrade(doc: SampleDoc, seed: int = 7) -> SampleDoc:
    """A photo-like scan: slightly rotated, blurred, noisy and low contrast."""
    rnd = random.Random(seed)
    img = doc.image.rotate(1.6, resample=Image.BICUBIC, fillcolor="white").filter(
        ImageFilter.GaussianBlur(2.4)
    )
    px = img.load()
    assert px is not None
    for _ in range(img.width * img.height // 18):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        v = rnd.randrange(90, 200)
        px[x, y] = (v, v, v)
    img = Image.blend(img, Image.new("RGB", img.size, (170, 170, 170)), 0.35)
    return SampleDoc(
        "invoice_blurry",
        doc.doc_type,
        img,
        doc.truth,
        "A blurry, noisy phone photo of an invoice.",
        [],
    )


def make_sample(kind: str) -> SampleDoc:
    if kind == "invoice":
        return _invoice()
    if kind == "invoice_mismatch":
        return _invoice(total_override="1,528.00", kind="invoice_mismatch")
    if kind == "invoice_blurry":
        return _degrade(_invoice())
    if kind == "receipt":
        return _receipt()
    if kind == "id_card":
        return _id_card()
    raise KeyError(f"unknown sample kind {kind!r}; choose from {SAMPLE_KINDS}")
