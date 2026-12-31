import type { AuditRow, Config, DocDetail, DocSummary, PageInfo, SearchResponse, Stats } from "./types";

export const getKey = () => localStorage.getItem("api_key") ?? "";
export const setKey = (k: string) => localStorage.setItem("api_key", k);
export const getReviewer = () => localStorage.getItem("reviewer") ?? "reviewer";
export const setReviewer = (k: string) => localStorage.setItem("reviewer", k);

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const key = getKey();
  return { ...(key ? { "x-api-key": key } : {}), "x-reviewer": getReviewer(), ...extra };
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, { ...init, headers: headers((init.headers as Record<string, string>) ?? {}) });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const j = (await res.json()) as { detail?: unknown };
      if (typeof j.detail === "string") detail = j.detail;
    } catch { /* not json */ }
    throw new Error(res.status === 401 ? "API key required (see Settings)" : detail);
  }
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  config: () => call<Config>("/api/config"),
  documents: (status?: string) => call<DocSummary[]>(`/api/documents${status ? `?status=${status}` : ""}`),
  document: (id: string) => call<DocDetail>(`/api/documents/${id}`),
  pages: (id: string) => call<PageInfo[]>(`/api/documents/${id}/pages`),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<{ id: string; status: string }>("/api/documents", { method: "POST", body: fd });
  },
  sample: (kind: string) => call<{ id: string; status: string }>(`/api/samples/${kind}`, { method: "POST" }),
  remove: (id: string) => call<{ deleted: string }>(`/api/documents/${id}`, { method: "DELETE" }),
  reprocess: (id: string, doc_type: string) => call<{ id: string }>(`/api/documents/${id}/reprocess`, json({ doc_type })),
  queue: () => call<DocSummary[]>("/api/review/queue"),
  review: (id: string, action: "approve" | "reject", corrections: Record<string, string | null>, note: string) =>
    call<DocDetail>(`/api/documents/${id}/review`, json({ action, corrections, note: note || null })),
  search: (query: string, top_k = 5) => call<SearchResponse>("/api/search", json({ query, top_k })),
  stats: () => call<Stats>("/api/stats"),
  audit: () => call<AuditRow[]>("/api/audit"),
  purge: () => call<{ purged: number }>("/api/admin/purge", { method: "POST" }),
};

/** Images are fetched with auth headers and shown through a blob URL (an <img src> cannot send headers). */
export async function fetchPageImage(id: string, n: number, variant: "redacted" | "original" = "redacted"): Promise<string> {
  const res = await fetch(`/api/documents/${id}/pages/${n}/image?variant=${variant}`, { headers: headers() });
  if (!res.ok) throw new Error(res.status === 403 ? "Original images are disabled on this server" : `${res.status} ${res.statusText}`);
  return URL.createObjectURL(await res.blob());
}
