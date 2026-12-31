import { useRef, useState } from "react";
import { api } from "../api";
import { Empty, StatusBadge } from "../components/Bits";
import { usePolling } from "../hooks/usePolling";
import type { DocSummary } from "../types";
import { label, pct, when } from "../utils";

const FILTERS = ["all", "needs_review", "auto_approved", "approved", "rejected"] as const;

export default function Documents() {
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("all");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const cfg = usePolling(api.config, 60000, []);
  const docs = usePolling(() => api.documents(filter === "all" ? undefined : filter), 2500, [filter]);

  async function run(fn: () => Promise<unknown>) {
    setBusy(true);
    setErr(null);
    try { await fn(); await docs.refresh(); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  return (
    <div className="stack">
      <div className="row between wrap">
        <div>
          <h1>Documents</h1>
          <p className="muted">Upload a scan, photo or PDF. It is OCR’d, redacted, extracted, scored and routed.</p>
        </div>
      </div>

      <div className="card stack">
        <div className="row wrap">
          <input ref={fileRef} type="file" aria-label="Choose file" accept="image/png,image/jpeg,image/webp,application/pdf" />
          <button className="btn primary" disabled={busy} onClick={() => {
            const f = fileRef.current?.files?.[0];
            if (!f) { setErr("Choose a file first"); return; }
            void run(() => api.upload(f));
          }}>Upload</button>
          <span className="muted small">PNG, JPEG, WebP or PDF, up to {cfg.data?.limits.max_upload_mb ?? 15} MB</span>
        </div>
        <div className="row wrap tight">
          <span className="muted small">Or try a synthetic sample:</span>
          {(cfg.data?.samples ?? []).map((k) => (
            <button key={k} className="chip" disabled={busy} onClick={() => void run(() => api.sample(k))}>{label(k)}</button>
          ))}
        </div>
        {err && <p className="error">{err}</p>}
      </div>

      <div className="row wrap tight">
        {FILTERS.map((f) => (
          <button key={f} className={`chip ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>{label(f)}</button>
        ))}
      </div>

      {docs.error && <p className="error">{docs.error}</p>}
      {docs.data && docs.data.length === 0 && <Empty title="No documents yet">Upload one or pick a sample above.</Empty>}
      {docs.data && docs.data.length > 0 && <DocTable docs={docs.data} />}
    </div>
  );
}

export function DocTable({ docs }: { docs: DocSummary[] }) {
  return (
    <div className="card scroll">
      <table className="table">
        <thead>
          <tr><th>Document</th><th>Type</th><th>Status</th><th className="num">OCR</th><th className="num">Issues</th><th>Sent to model</th><th>Received</th></tr>
        </thead>
        <tbody>
          {docs.map((d) => (
            <tr key={d.id}>
              <td><a href={`#/documents/${d.id}`}>{d.filename}</a></td>
              <td>{label(d.doc_type)} <span className="muted small">{pct(d.type_confidence)}</span></td>
              <td><StatusBadge status={d.status} />{d.route_reasons?.[0] && <div className="muted small">{d.route_reasons[0]}</div>}</td>
              <td className="num">{pct(d.ocr_mean)}</td>
              <td className="num">{d.issue_count}</td>
              <td>{d.sent_external ? <span className="badge info">redacted copy</span> : <span className="badge muted">local only</span>}</td>
              <td className="muted small">{when(d.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
