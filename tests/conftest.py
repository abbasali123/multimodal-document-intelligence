import hashlib

import pytest

from docintel.config import Settings
from docintel.ocr import RapidOcrEngine
from docintel.pipeline import DocumentProcessor
from docintel.render import to_png
from docintel.samples import make_sample

from .helpers import make_components


class CachingOcr:
    """Real OCR, memoised by pixel content so the suite OCRs each distinct image once."""

    name = "rapidocr"

    def __init__(self):
        self.engine = RapidOcrEngine()
        self.cache = {}

    def read(self, image):
        key = hashlib.sha1(image.tobytes() + str(image.size).encode()).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.engine.read(image)
        return self.cache[key]


@pytest.fixture(scope="session")
def ocr():
    return CachingOcr()


@pytest.fixture(scope="session")
def samples():
    cache = {}

    def get(kind: str):
        if kind not in cache:
            cache[kind] = make_sample(kind)
        return cache[kind]

    return get


@pytest.fixture(scope="session")
def sample_png(samples):
    return lambda kind: to_png(samples(kind).image)


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=str(tmp_path), audit_sample_rate=0.0)


@pytest.fixture
def comp(settings, ocr):
    return make_components(settings, ocr)


@pytest.fixture
def processor(comp):
    return DocumentProcessor(comp)
