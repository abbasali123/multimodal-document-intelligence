"""Turn an upload (PDF or image) into page images."""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageOps

MAX_SIDE = 2200


class UnsupportedFile(ValueError):
    pass


def sniff(data: bytes) -> str:
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpeg"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    raise UnsupportedFile("unsupported file type: expected a PDF, PNG, JPEG or TIFF")


def _fit(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def load_pages(data: bytes, max_pages: int = 10, pdf_scale: float = 2.0) -> list[Image.Image]:
    kind = sniff(data)
    if kind == "pdf":
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(data)
        except Exception as e:  # corrupt or encrypted
            raise UnsupportedFile(f"could not open the PDF: {e}") from e
        try:
            if len(pdf) > max_pages:
                raise UnsupportedFile(f"too many pages: {len(pdf)} (limit {max_pages})")
            return [_fit(pdf[i].render(scale=pdf_scale).to_pil()) for i in range(len(pdf))]
        finally:
            pdf.close()
    try:
        img = Image.open(io.BytesIO(data))
        frames = getattr(img, "n_frames", 1)
        if frames > max_pages:
            raise UnsupportedFile(f"too many pages: {frames} (limit {max_pages})")
        pages = []
        for i in range(frames):
            img.seek(i)
            pages.append(_fit(img.copy()))
        return pages
    except UnsupportedFile:
        raise
    except Exception as e:
        raise UnsupportedFile(f"could not read the image: {e}") from e


def to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def to_pdf(images: Sequence[Image.Image]) -> bytes:
    buf = io.BytesIO()
    images[0].save(buf, format="PDF", save_all=True, append_images=list(images[1:]))
    return buf.getvalue()
