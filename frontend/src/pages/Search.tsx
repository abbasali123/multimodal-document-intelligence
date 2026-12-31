import { useState } from "react";
import { api } from "../api";
import { Empty } from "../components/Bits";
import PageViewer from "../components/PageViewer";
import { usePolling } from "../hooks/usePolling";
import type { PageInfo, SearchResponse, SearchResult } from "../types";
import { label } from "../utils";

const EXAMPLES = ["total amount due", "bank transfer details", "invoice date", "card payment"];

export default function Search() {
  const [q, setQ] = useState("");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function go(query: string) {
    if (query.trim().length < 2) return;
    setBusy(true);
    setErr(null);
    try { setRes(await api.search(query.trim())); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }

  return (
    <div className="stack">
      <div>
        <h1>Page search</h1>
        <p className="muted">
          Late-interaction retrieval: every query token is matched to its best region on a page and the scores are averaged (MaxSim).
          Only masked text is indexed.
        </p>
      </div>
      <form className="row wrap" onSubmit={(e) => { e.preventDefault(); void go(q); }}>
        <input className="grow" aria-label="Search query" placeholder="e.g. total amount due" value={q} onChange={(e) => setQ(e.target.value)} />
        <button className="btn primary" disabled={busy}>Search</button>
      </form>
      <div className="row wrap tight">
        {EXAMPLES.map((x) => <button key={x} className="chip" onClick={() => { setQ(x); void go(x); }}>{x}</button>)}
      </div>
      {err && <p className="error">{err}</p>}
      {res && res.results.length === 0 && <Empty title="No pages match">Process a document first.</Empty>}
      {res && res.results.length > 0 && (
        <>
          <p className="muted small">Embedder {res.embedder} · tokens: {res.tokens.join(", ")}</p>
          <div className="grid2">{res.results.map((r) => <Hit key={`${r.doc_id}-${r.page}`} r={r} />)}</div>
        </>
      )}
    </div>
  );
}

function Hit({ r }: { r: SearchResult }) {
  const pages = usePolling(() => api.pages(r.doc_id), 60000, [r.doc_id], false);
  const page: PageInfo | undefined = pages.data?.find((p) => p.n === r.page);
  return (
    <div className="card stack">
      <div className="row between wrap">
        <div><a href={`#/documents/${r.doc_id}`}><strong>{r.filename}</strong></a> <span className="muted small">page {r.page} · {label(r.doc_type)}</span></div>
        <span className="badge info">score {r.score.toFixed(3)}</span>
      </div>
      {page && <PageViewer docId={r.doc_id} page={page} variant="redacted" matches={r.matches} />}
      <ul className="plain small">
        {r.matches.map((m) => (
          <li key={m.token}><span className="tag">{m.token}</span> → “{m.text}” <span className="muted">{m.similarity.toFixed(2)}</span></li>
        ))}
      </ul>
    </div>
  );
}
