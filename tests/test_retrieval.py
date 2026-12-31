import numpy as np
from PIL import Image

from docintel.ocr import FakeOcrEngine
from docintel.retrieval import HashEmbedder, OpenAIEmbedder, maxsim, page_regions, query_tokens


def test_query_tokens_drop_stop_words():
    assert query_tokens("what is the total of the invoice") == ["total", "invoice"]
    assert query_tokens("the of") == ["the", "of"]  # never empty


async def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder()
    a, b = await e.embed(["Invoice total"]), await e.embed(["Invoice total"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-5
    sims = await e.embed(["invoice", "invoices", "banana"])
    assert sims[0] @ sims[1] > sims[0] @ sims[2]


def test_long_lines_are_cut_into_regions_with_proportional_boxes():
    eng = FakeOcrEngine(
        [
            [
                ("one two three four five six seven eight nine ten", (0, 0, 500, 20), 0.9),
                ("short line", (0, 30, 100, 50), 0.9),
            ]
        ]
    )
    regions = page_regions(eng.read(Image.new("RGB", (600, 100))), max_words=6)
    assert [r.text for r in regions] == [
        "one two three four five six",
        "seven eight nine ten",
        "short line",
    ]
    assert (
        regions[0].box[0] == 0
        and regions[1].box[0] > regions[0].box[2] - 5
        and regions[1].box[2] == 500
    )


def test_regions_use_the_masked_text_when_given():
    eng = FakeOcrEngine([[("Email: jane@example.com", (0, 0, 300, 20), 0.9)]])
    regions = page_regions(eng.read(Image.new("RGB", (400, 50))), ["Email: [EMAIL]"])
    assert regions[0].text == "Email: [EMAIL]"


async def test_maxsim_ranks_the_relevant_page_first_and_explains_the_match():
    e = HashEmbedder()
    pages = {
        "invoice": ["Northwind Analytics GmbH", "Invoice No: INV-2043", "Total: EUR 1,428.00"],
        "receipt": ["Blue Bottle Market", "Oat milk 1L 2.40", "Card: [CARD]"],
        "id": ["IDENTITY CARD", "Nationality: Portuguese"],
    }
    toks = query_tokens("invoice total")
    q = await e.embed(toks)
    scored = {}
    for name, texts in pages.items():
        hit = maxsim(q, await e.embed(texts), toks)
        scored[name] = hit
    assert max(scored, key=lambda k: scored[k].score) == "invoice"
    tok, region, sim = scored["invoice"].matches[0]
    assert tok == "invoice" and pages["invoice"][region] == "Invoice No: INV-2043" and sim > 0.3


def test_maxsim_handles_empty_pages():
    assert (
        maxsim(np.ones((1, 4), dtype=np.float32), np.zeros((0, 4), dtype=np.float32), ["x"]).score
        == 0.0
    )


async def test_openai_embedder_batches_and_normalises():
    calls = []

    class Resp:
        def __init__(self, n):
            self.data = [type("D", (), {"embedding": [3.0, 4.0] + [0.0] * 2})() for _ in range(n)]
            self.usage = type("U", (), {"total_tokens": n})()

    class Client:
        class embeddings:  # noqa: N801
            @staticmethod
            async def create(model, input):
                calls.append(len(input))
                return Resp(len(input))

    emb = OpenAIEmbedder("k", client=Client(), dim=4)
    out = await emb.embed([f"t{i}" for i in range(300)])
    assert calls == [256, 44] and out.shape == (300, 4)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0) and emb.tokens == 300
