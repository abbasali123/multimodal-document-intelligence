import { api } from "../api";
import { Empty, StatusBadge } from "../components/Bits";
import { usePolling } from "../hooks/usePolling";
import { label, pct, when } from "../utils";

export default function Review() {
  const q = usePolling(api.queue, 3000, []);
  return (
    <div className="stack">
      <div>
        <h1>Review queue</h1>
        <p className="muted">Documents the pipeline was not confident enough to approve on its own, most reasons first.</p>
      </div>
      {q.error && <p className="error">{q.error}</p>}
      {q.data && q.data.length === 0 && <Empty title="Queue is empty">Nothing is waiting for a human.</Empty>}
      <ul className="plain">
        {(q.data ?? []).map((d) => (
          <li key={d.id} className="card queue-item">
            <div className="row between wrap">
              <div>
                <a href={`#/documents/${d.id}`}><strong>{d.filename}</strong></a>{" "}
                <span className="muted small">{label(d.doc_type)} · OCR {pct(d.ocr_mean)} · {when(d.created_at)}</span>
              </div>
              <div className="row"><StatusBadge status={d.status} /><a className="btn small primary" href={`#/documents/${d.id}`}>Review</a></div>
            </div>
            <ul className="reasons">{d.route_reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          </li>
        ))}
      </ul>
    </div>
  );
}
