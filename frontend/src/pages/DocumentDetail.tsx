import { useEffect, useState } from "react";
import { api } from "../api";
import { ConfBar, StatusBadge } from "../components/Bits";
import PageViewer from "../components/PageViewer";
import { usePolling } from "../hooks/usePolling";
import type { DocDetail, FieldRow } from "../types";
import { PII_COLORS, daysLeft, label, pct } from "../utils";

export default function DocumentDetail({ id }: { id: string }) {
  const doc = usePolling(() => api.document(id), 2000, [id], true);
  const pages = usePolling(() => api.pages(id), 5000, [id], doc.data?.status !== "processing");
  const [pageNo, setPageNo] = useState(1);
  const [variant, setVariant] = useState<"redacted" | "original">("redacted");
  const [showOcr, setShowOcr] = useState(false);
  const [showPii, setShowPii] = useState(true);

  const d = doc.data;
  if (doc.error && !d) return <p className="error">{doc.error}</p>;
  if (!d) return <p className="muted">Loading…</p>;
  const page = pages.data?.find((p) => p.n === pageNo);
  const awaiting = d.status === "needs_review" || d.status === "rejected";

  return (
    <div className="stack">
      <div className="row between wrap">
        <div>
          <a href="#/" className="small">← Documents</a>
          <h1>{d.filename}</h1>
          <div className="row wrap tight">
            <StatusBadge status={d.status} />
            <span className="badge muted">{label(d.doc_type)} · {pct(d.type_confidence)}</span>
            <span className="muted small">OCR {pct(d.ocr_mean)} · {d.elapsed_s ?? "–"}s · deleted in {daysLeft(d.expires_at)} days</span>
          </div>
        </div>
        <div className="row">
          <select aria-label="Reprocess as" value="" onChange={(e) => e.target.value && void api.reprocess(id, e.target.value).then(doc.refresh)}>
            <option value="">Reprocess as…</option>
            {["invoice", "receipt", "id_card", "other"].map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
          <button className="btn danger" onClick={() => { if (confirm("Erase this document and everything derived from it?")) void api.remove(id).then(() => { window.location.hash = "#/"; }); }}>Erase</button>
        </div>
      </div>

      {d.error && <p className="error">{d.error}</p>}
      {d.status === "processing" && <p className="muted">Processing… this page refreshes itself.</p>}

      {d.route_reasons.length > 0 && (
        <div className={`card routing ${d.status === "needs_review" || d.status === "rejected" ? "" : "ok"}`}>
          <h3>Why this routing</h3>
          <ul className={d.status === "needs_review" || d.status === "rejected" ? "reasons" : "plain"}>{d.route_reasons.map((r) => <li key={r}>{r}</li>)}</ul>
        </div>
      )}

      <div className="grid2">
        <div className="card stack">
          <div className="row between wrap">
            <h3>Page {pageNo}{pages.data ? ` of ${pages.data.length}` : ""}</h3>
            <div className="row wrap tight">
              {pages.data && pages.data.length > 1 && pages.data.map((p) => (
                <button key={p.n} className={`chip ${pageNo === p.n ? "on" : ""}`} onClick={() => setPageNo(p.n)}>{p.n}</button>
              ))}
              <label className="row tight small"><input type="checkbox" checked={showPii} onChange={(e) => setShowPii(e.target.checked)} /> PII</label>
              <label className="row tight small"><input type="checkbox" checked={showOcr} onChange={(e) => setShowOcr(e.target.checked)} /> OCR boxes</label>
              <select aria-label="Image variant" value={variant} onChange={(e) => setVariant(e.target.value as "redacted" | "original")}>
                <option value="redacted">Redacted</option>
                <option value="original">Original</option>
              </select>
            </div>
          </div>
          {page ? <PageViewer docId={id} page={page} variant={variant} showOcr={showOcr} pii={showPii ? d.pii.spans : []} /> : <p className="muted">No page yet.</p>}
          <div className="row wrap tight">
            {Object.entries(d.pii.counts).map(([t, n]) => (
              <span key={t} className="badge" style={{ background: `${PII_COLORS[t] ?? "#b91c1c"}1f`, color: PII_COLORS[t] ?? "#b91c1c" }}>{label(t)} × {n}</span>
            ))}
            {Object.keys(d.pii.counts).length === 0 && <span className="muted small">No PII detected.</span>}
          </div>
        </div>

        <div className="stack">
          <FieldsCard doc={d} />
          {d.line_items.length > 0 && (
            <div className="card scroll">
              <div className="row between"><h3>Line items</h3><span className="muted small">confidence {pct(d.line_item_confidence)}</span></div>
              <table className="table">
                <thead><tr><th>Description</th><th className="num">Qty</th><th className="num">Unit</th><th className="num">Amount</th></tr></thead>
                <tbody>
                  {d.line_items.map((li, i) => (
                    <tr key={i}><td>{li.description}</td><td className="num">{li.quantity ?? "–"}</td><td className="num">{li.unit_price ?? "–"}</td><td className="num">{li.amount ?? "–"}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {d.issues.length > 0 && (
            <div className="card">
              <h3>Validation issues</h3>
              <ul className="plain">
                {d.issues.map((x, i) => (
                  <li key={i}><span className={`badge ${x.severity === "error" ? "bad" : "warn"}`}>{x.severity}</span> {x.message}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="card small">
            <h3>Pipeline</h3>
            <p className="muted">OCR {d.models.ocr} · extractor {d.models.extractor} · embedder {d.models.embedder}</p>
            <p className="muted">
              {d.sent_external ? "Only the redacted image and masked OCR text were sent to the model." : "Processed entirely locally; nothing left this server."}
              {" "}Extraction attempts {d.extraction_meta.attempts ?? 1}, repairs {d.extraction_meta.repairs ?? 0}{d.extraction_meta.fell_back ? ", fell back to the local parser" : ""}.
            </p>
          </div>
          {d.reviews.length > 0 && (
            <div className="card small">
              <h3>Review history</h3>
              <ul className="plain">
                {d.reviews.map((r, i) => (
                  <li key={i}><strong>{r.actor}</strong> {r.action}d{Object.keys(r.corrections).length ? ` with ${Object.keys(r.corrections).length} correction(s)` : ""}{r.note ? ` — “${r.note}”` : ""}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
      {awaiting && <ReviewForm doc={d} onDone={doc.refresh} />}
    </div>
  );
}

function FieldsCard({ doc }: { doc: DocDetail }) {
  return (
    <div className="card scroll">
      <h3>Extracted fields</h3>
      <table className="table">
        <thead><tr><th>Field</th><th>Value</th><th>Confidence</th></tr></thead>
        <tbody>
          {doc.fields.map((f) => (
            <tr key={f.name} className={f.value !== null && (f.issues.length || f.confidence < 0.9) ? "flag" : ""}>
              <td>{label(f.name)}{f.required && <span className="req">*</span>}</td>
              <td>
                {f.value ?? <span className="muted">not found{f.required ? "" : " (optional)"}</span>}
                {f.redacted && <span className="badge muted tagsp">redacted</span>}
                {f.corrected && <span className="badge info tagsp">corrected</span>}
                {f.issues.map((i) => <div key={i} className="warnline small">{i}</div>)}
              </td>
              <td title={`model ${pct(f.model_confidence)} · grounding ${pct(f.grounding)} · OCR ${pct(f.ocr_confidence)}`}>{f.value === null && !f.required ? <span className="muted small">n/a</span> : <ConfBar value={f.confidence} />}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Hover a confidence bar for the model, grounding and OCR components. * required</p>
    </div>
  );
}

export function ReviewForm({ doc, onDone }: { doc: DocDetail; onDone: () => Promise<void> }) {
  const editable = doc.fields.filter((f) => !f.redacted);
  const [values, setValues] = useState<Record<string, string>>({});
  const [note, setNote] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { setValues({}); }, [doc.id]);

  const current = (f: FieldRow) => values[f.name] ?? f.value ?? "";
  const corrections = Object.fromEntries(
    editable.filter((f) => f.name in values && values[f.name] !== (f.value ?? "")).map((f) => [f.name, values[f.name] === "" ? null : values[f.name]]),
  );

  async function submit(action: "approve" | "reject") {
    setBusy(true);
    setErr(null);
    try { await api.review(doc.id, action, corrections, note); await onDone(); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  return (
    <div className="card stack review">
      <h3>Human review</h3>
      <p className="muted small">Fix any value the model got wrong, then approve. Redacted fields cannot be edited here.</p>
      <div className="formgrid">
        {editable.map((f) => (
          <label key={f.name} className="field">
            {label(f.name)}{f.confidence < 0.9 && <span className="badge warn tagsp">{pct(f.confidence)}</span>}
            <input value={current(f)} onChange={(e) => setValues({ ...values, [f.name]: e.target.value })} />
          </label>
        ))}
      </div>
      <label className="field">Note<textarea rows={2} value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} placeholder="optional" /></label>
      {err && <p className="error">{err}</p>}
      <div className="row">
        <button className="btn primary" disabled={busy} onClick={() => void submit("approve")}>
          Approve{Object.keys(corrections).length ? ` with ${Object.keys(corrections).length} correction(s)` : ""}
        </button>
        <button className="btn danger" disabled={busy} onClick={() => void submit("reject")}>Reject</button>
      </div>
    </div>
  );
}
