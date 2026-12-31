from __future__ import annotations

from .config import Settings
from .ocr import RapidOcrEngine
from .pipeline import Components
from .retrieval import HashEmbedder, OpenAIEmbedder
from .store import Store
from .vlm import OpenAIExtractor, RuleExtractor


def build_components(settings: Settings) -> Components:
    store = Store(settings.data_dir)
    if settings.use_real_models:
        key = settings.openai_api_key.get_secret_value()
        extractor = OpenAIExtractor(key, settings.vlm_model)
        embedder = OpenAIEmbedder(key, settings.embedding_model)
    else:
        extractor, embedder = RuleExtractor(), HashEmbedder()
    return Components(
        settings=settings, store=store, ocr=RapidOcrEngine(), extractor=extractor, embedder=embedder
    )
