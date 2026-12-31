import { useEffect, useState } from "react";
import { getKey, getReviewer, setKey, setReviewer } from "./api";
import Compliance from "./pages/Compliance";
import DocumentDetail from "./pages/DocumentDetail";
import Documents from "./pages/Documents";
import Review from "./pages/Review";
import Search from "./pages/Search";

function useHash() {
  const [h, setH] = useState(window.location.hash || "#/");
  useEffect(() => {
    const on = () => setH(window.location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return h.replace(/^#/, "") || "/";
}

export default function App() {
  const path = useHash();
  const [key, setKeyState] = useState(getKey());
  const [who, setWho] = useState(getReviewer());
  const nav = [
    { to: "/", label: "Documents", active: path === "/" || path.startsWith("/documents") },
    { to: "/review", label: "Review queue", active: path === "/review" },
    { to: "/search", label: "Page search", active: path === "/search" },
    { to: "/controls", label: "Controls & audit", active: path === "/controls" },
  ];
  const detail = /^\/documents\/(.+)$/.exec(path);

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/">
          <span className="logo">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M6 3h8l4 4v14H6z" /><path d="M9 12h6M9 16h6" /></svg>
          </span>
          DocIntel
        </a>
        <nav>
          {nav.map((n) => <a key={n.to} className={`nav ${n.active ? "active" : ""}`} href={`#${n.to}`}>{n.label}</a>)}
        </nav>
        <details className="settings">
          <summary>Settings</summary>
          <label className="field">Reviewer name
            <input value={who} onChange={(e) => { setWho(e.target.value); setReviewer(e.target.value); }} />
          </label>
          <label className="field">API key
            <input type="password" value={key} onChange={(e) => { setKeyState(e.target.value); setKey(e.target.value); }} placeholder="only if the server sets one" />
          </label>
        </details>
      </aside>
      <main className="main">
        {detail ? <DocumentDetail id={detail[1]} /> : path === "/review" ? <Review /> : path === "/search" ? <Search /> : path === "/controls" ? <Compliance /> : <Documents />}
      </main>
    </div>
  );
}
