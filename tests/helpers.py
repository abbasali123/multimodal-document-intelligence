import io

from PIL import Image

from docintel.pipeline import Components
from docintel.retrieval import HashEmbedder
from docintel.store import Store
from docintel.vlm import RuleExtractor


def make_components(settings, ocr, extractor=None, embedder=None):
    return Components(
        settings=settings,
        store=Store(settings.data_dir),
        ocr=ocr,
        extractor=extractor or RuleExtractor(),
        embedder=embedder or HashEmbedder(),
    )


def blank(w=400, h=200):
    return Image.new("RGB", (w, h), "white")


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
