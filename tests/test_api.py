import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from docintel.api.app import create_app
from docintel.config import Settings
from docintel.render import to_pdf

from .helpers import make_components


@pytest.fixture
def client(settings, ocr):
    comp = make_components(settings, ocr)
    return TestClient(create_app(settings, comp)), comp


def upload(c, png: bytes, name="x.png", **kw):
    r = c.post("/api/documents", files={"file": (name, png, "image/png")}, **kw)
    assert r.status_code == 202, r.text
    return r.json()["id"]


def test_health_config_and_samples(client):
    c, _ = client
    assert c.get("/api/health").json() == {"status": "ok"}
    cfg = c.get("/api/config").json()
    assert (
        cfg["privacy"]["pii_before_llm"] is True and "id_card" in cfg["privacy"]["local_only_types"]
    )
    assert cfg["thresholds"]["auto_approve_min"] == 0.9
    assert "invoice" in c.get("/api/samples").json()


def test_upload_processes_and_masks_pii_in_the_detail_view(client, sample_png):
    c, _ = client
    doc_id = upload(c, sample_png("invoice"))
    d = c.get(f"/api/documents/{doc_id}").json()
    assert d["status"] == "auto_approved" and d["doc_type"] == "invoice"
    f = {x["name"]: x for x in d["fields"]}
    assert f["invoice_number"]["value"] == "INV-2043" and f["invoice_number"]["required"]
    assert f["total"]["confidence"] > 0.9
    assert f["bill_to_name"]["value"] == "[NAME]" and f["bill_to_email"]["value"] == "[EMAIL]"
    assert "DE89" not in (f["iban"]["value"] or "")
    assert d["pii"]["counts"]["email"] == 2
    assert all("text" not in s for s in d["pii"]["spans"]), (
        "span text must not be exposed while originals are disabled"
    )
    assert [i["description"] for i in d["line_items"]] == ["Data pipeline audit", "Dashboard setup"]
    assert d["sent_external"] == 0


def test_serving_originals_is_opt_in_and_audited(tmp_path, ocr, sample_png):
    s = Settings(_env_file=None, data_dir=str(tmp_path), audit_sample_rate=0, serve_originals=True)
    c = TestClient(create_app(s, make_components(s, ocr)))
    doc_id = upload(c, sample_png("invoice"))
    f = {x["name"]: x for x in c.get(f"/api/documents/{doc_id}").json()["fields"]}
    assert f["bill_to_name"]["value"] == "Jane Roe"
    assert c.get(f"/api/documents/{doc_id}/pages/1/image?variant=original").status_code == 200
    assert any(a["action"] == "view_original" for a in c.get("/api/audit").json())


def test_page_images_default_to_redacted_and_originals_are_forbidden(client, sample_png):
    c, _ = client
    doc_id = upload(c, sample_png("invoice"))
    red = c.get(f"/api/documents/{doc_id}/pages/1/image")
    assert red.status_code == 200 and red.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(red.content)).size[0] > 500
    assert c.get(f"/api/documents/{doc_id}/pages/1/image?variant=original").status_code == 403
    assert c.get(f"/api/documents/{doc_id}/pages/9/image").status_code == 404
    pages = c.get(f"/api/documents/{doc_id}/pages").json()
    assert "jane.roe@example.com" not in str(pages)


def test_upload_validation(client):
    c, _ = client
    assert (
        c.post("/api/documents", files={"file": ("a.txt", b"hello", "text/plain")}).status_code
        == 415
    )
    c.app.state.components.settings.max_upload_mb = 0
    big = c.post("/api/documents", files={"file": ("a.png", b"\x89PNG" + b"0" * 10, "image/png")})
    assert big.status_code == 413


def test_review_queue_and_approve_with_corrections(client, sample_png):
    c, comp = client
    doc_id = upload(c, sample_png("invoice_mismatch"))
    queue = c.get("/api/review/queue").json()
    assert [q["id"] for q in queue] == [doc_id] and queue[0]["route_reasons"]
    r = c.post(
        f"/api/documents/{doc_id}/review",
        headers={"X-Reviewer": "ana"},
        json={"action": "approve", "corrections": {"total": "1428.00"}, "note": "typo on the scan"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "approved" and d["reviewer"] == "ana"
    total = next(f for f in d["fields"] if f["name"] == "total")
    assert total["value"] == "1428.00" and total["corrected"]
    assert d["reviews"][0]["corrections"] == {"total": "1428.00"}
    assert c.get("/api/review/queue").json() == []
    assert comp.store.list_audit()[0]["action"] == "review:approve"
    assert c.post(f"/api/documents/{doc_id}/review", json={"action": "approve"}).status_code == 409


def test_review_rejects_unknown_fields_and_can_reject(client, sample_png):
    c, _ = client
    doc_id = upload(c, sample_png("invoice_mismatch"))
    assert (
        c.post(
            f"/api/documents/{doc_id}/review",
            json={"action": "approve", "corrections": {"nope": "1"}},
        ).status_code
        == 422
    )
    assert (
        c.post(f"/api/documents/{doc_id}/review", json={"action": "reject"}).json()["status"]
        == "rejected"
    )
    assert c.post("/api/documents/missing/review", json={"action": "reject"}).status_code == 404


def test_reprocess_changes_the_type(client, sample_png):
    c, _ = client
    doc_id = upload(c, sample_png("receipt"))
    assert c.get(f"/api/documents/{doc_id}").json()["doc_type"] == "receipt"
    assert (
        c.post(f"/api/documents/{doc_id}/reprocess", json={"doc_type": "invoice"}).status_code
        == 202
    )
    d = c.get(f"/api/documents/{doc_id}").json()
    assert d["doc_type"] == "invoice" and d["status"] == "needs_review"


def test_search_ranks_pages_and_explains_matches(client, sample_png):
    c, _ = client
    inv = upload(c, sample_png("invoice"))
    rec = upload(c, sample_png("receipt"))
    r = c.post("/api/search", json={"query": "invoice total", "top_k": 2}).json()
    assert r["results"][0]["doc_id"] == inv and r["results"][0]["score"] > r["results"][1]["score"]
    assert {m["token"] for m in r["results"][0]["matches"]} == {"invoice", "total"}
    assert len(r["results"][0]["matches"][0]["box"]) == 4
    r2 = c.post("/api/search", json={"query": "oat milk groceries"}).json()
    assert r2["results"][0]["doc_id"] == rec
    assert "jane.roe@example.com" not in str(r)
    assert c.post("/api/search", json={"query": "x"}).status_code == 422


def test_search_skips_rejected_documents(client, sample_png):
    c, _ = client
    doc_id = upload(c, sample_png("invoice_mismatch"))
    c.post(f"/api/documents/{doc_id}/review", json={"action": "reject"})
    assert c.post("/api/search", json={"query": "invoice total"}).json()["results"] == []


def test_delete_erases_everything(client, sample_png):
    c, comp = client
    doc_id = upload(c, sample_png("invoice"))
    assert c.delete(f"/api/documents/{doc_id}").json() == {"deleted": doc_id}
    assert c.get(f"/api/documents/{doc_id}").status_code == 404
    assert comp.store.read_image(doc_id, 1, "original") is None
    assert comp.store.load_regions(("auto_approved",)) == []
    assert c.delete(f"/api/documents/{doc_id}").status_code == 404
    assert any(a["action"] == "delete" for a in c.get("/api/audit").json())


def test_retention_purge(client, sample_png):
    c, comp = client
    old, fresh = upload(c, sample_png("invoice")), upload(c, sample_png("receipt"))
    comp.store.update_document(old, expires_at=time.time() - 10)
    assert c.post("/api/admin/purge").json() == {"purged": 1}
    assert c.get(f"/api/documents/{old}").status_code == 404
    assert c.get(f"/api/documents/{fresh}").status_code == 200
    assert any(a["action"] == "retention_purge" for a in c.get("/api/audit").json())


def test_stats(client, sample_png):
    c, _ = client
    upload(c, sample_png("invoice"))
    upload(c, sample_png("invoice_mismatch"))
    s = c.get("/api/stats").json()
    assert s["total"] == 2 and s["by_status"] == {"auto_approved": 1, "needs_review": 1}
    assert s["auto_rate"] == 0.5 and s["pending_review"] == 1


def test_api_key_protects_everything_but_health(tmp_path, ocr, sample_png):
    s = Settings(_env_file=None, data_dir=str(tmp_path), api_key="secret", audit_sample_rate=0)
    c = TestClient(create_app(s, make_components(s, ocr)))
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/documents").status_code == 401
    assert c.get("/api/documents", headers={"X-API-Key": "secret"}).status_code == 200


def test_sample_endpoint_and_pdf_upload(client, samples):
    c, _ = client
    assert c.post("/api/samples/nope").status_code == 404
    r = c.post("/api/samples/receipt")
    assert r.status_code == 202
    assert c.get(f"/api/documents/{r.json()['id']}").json()["status"] == "auto_approved"
    pdf = to_pdf([samples("invoice").image])
    r = c.post("/api/documents", files={"file": ("inv.pdf", pdf, "application/pdf")})
    assert c.get(f"/api/documents/{r.json()['id']}").json()["page_count"] == 1
