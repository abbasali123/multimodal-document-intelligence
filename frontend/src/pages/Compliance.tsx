import { useState } from "react";
import { api } from "../api";
import { usePolling } from "../hooks/usePolling";
import { label, pct, when } from "../utils";

export default function Compliance() {
  const cfg = usePolling(api.config, 60000, []);
  const stats = usePolling(api.stats, 4000, []);
  const audit = usePolling(api.audit, 4000, []);
  const [msg, setMsg] = useState<string | null>(null);
  const c = cfg.data;
  const s = stats.data;

  return (
    <div className="stack">
      <div>
        <h1>Controls &amp; audit</h1>
        <p className="muted">What leaves the server, how long data is kept, and who did what. These controls support a compliance programme; they are not a certification.</p>
      </div>

      {s && (
        <div className="kpis">
          <div className="kpi"><span className="muted">Documents</span><strong>{s.total}</strong></div>
          <div className="kpi"><span className="muted">Straight-through</span><strong>{pct(s.auto_rate)}</strong></div>
          <div className="kpi"><span className="muted">Awaiting review</span><strong>{s.pending_review}</strong></div>
          <div className="kpi"><span className="muted">Sent to a model</span><strong>{s.sent_external}</strong></div>
          <div className="kpi"><span className="muted">Mean seconds</span><strong>{s.mean_seconds?.toFixed(1) ?? "–"}</strong></div>
        </div>
      )}

      {c && (
        <div className="grid2">
          <div className="card">
            <h3>Privacy controls</h3>
            <table className="table"><tbody>
              <tr><td>Redact PII before any model call</td><td>{c.privacy.pii_before_llm ? <span className="badge good">on</span> : <span className="badge bad">off</span>}</td></tr>
              <tr><td>Never sent to an external model</td><td>{c.privacy.local_only_types.map(label).join(", ") || "none"}</td></tr>
              <tr><td>Serve original images</td><td>{c.privacy.serve_originals ? <span className="badge warn">enabled (audited)</span> : <span className="badge good">disabled</span>}</td></tr>
              <tr><td>Retention</td><td>{c.privacy.retention_days} days, then purged</td></tr>
              <tr><td>PII types</td><td className="small">{c.privacy.pii_types.map(label).join(", ")}</td></tr>
            </tbody></table>
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" onClick={() => void api.purge().then((r) => setMsg(`Purged ${r.purged} expired document(s)`)).catch((e: Error) => setMsg(e.message))}>Run retention purge</button>
              {msg && <span className="muted small">{msg}</span>}
            </div>
          </div>
          <div className="card">
            <h3>Routing thresholds</h3>
            <table className="table"><tbody>
              <tr><td>Auto-approve a field at</td><td>≥ {pct(c.thresholds.auto_approve_min)}</td></tr>
              <tr><td>Reject as unreadable below OCR</td><td>{pct(c.thresholds.unreadable_ocr_min)}</td></tr>
              <tr><td>Random audit sample of approvals</td><td>{pct(c.thresholds.audit_sample_rate)}</td></tr>
              <tr><td>Totals tolerance</td><td>{c.thresholds.totals_tolerance.toFixed(2)}</td></tr>
              <tr><td>Models</td><td className="small">{c.vlm} · {c.ocr} · {c.embedder}</td></tr>
            </tbody></table>
          </div>
        </div>
      )}

      <div className="card scroll">
        <h3>Audit log</h3>
        <table className="table">
          <thead><tr><th>When</th><th>Actor</th><th>Action</th><th>Document</th><th>Detail</th></tr></thead>
          <tbody>
            {(audit.data ?? []).slice(0, 50).map((a) => (
              <tr key={a.id}>
                <td className="muted small">{when(a.ts)}</td><td>{a.actor}</td><td>{a.action}</td>
                <td>{a.doc_id ? <a href={`#/documents/${a.doc_id}`}>{a.doc_id}</a> : "–"}</td><td className="muted small">{a.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
