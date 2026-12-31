export type Status = "processing" | "auto_approved" | "needs_review" | "approved" | "rejected" | "failed";

export interface DocSummary {
  id: string; filename: string; status: Status; doc_type: string; type_confidence: number;
  created_at: number; expires_at: number; page_count: number; ocr_mean: number;
  route_reasons: string[]; sent_external: number; elapsed_s: number | null; error: string | null;
  reviewer: string | null; reviewed_at: number | null; issue_count: number;
}
export interface FieldRow {
  name: string; value: string | null; kind: string | null; required: boolean; confidence: number;
  model_confidence: number; grounding: number; ocr_confidence: number; redacted: boolean;
  issues: string[]; corrected: boolean;
}
export interface LineItem { description: string; quantity: string | null; unit_price: string | null; amount: string | null; confidence: number }
export interface Issue { severity: "error" | "warning"; field: string | null; code: string; message: string }
export interface PiiSpan { type: string; line: number; start: number; end: number; confidence: number; page: number; box: number[] | null }
export interface Review { actor: string; action: string; corrections: Record<string, string | null>; note: string | null; ts: number }
export interface DocDetail extends DocSummary {
  fields: FieldRow[]; line_items: LineItem[]; line_item_confidence: number | null; issues: Issue[];
  pii: { counts: Record<string, number>; spans: PiiSpan[] };
  extraction_meta: { attempts?: number; repairs?: number; fell_back?: boolean };
  models: { ocr: string; extractor: string; embedder: string };
  reviews: Review[];
}
export interface OcrLine { text: string; box: number[]; conf: number }
export interface PageInfo { n: number; width: number; height: number; lines: OcrLine[] }
export interface SearchMatch { token: string; text: string; similarity: number; box: number[] }
export interface SearchResult { doc_id: string; page: number; filename: string; doc_type: string; score: number; matches: SearchMatch[] }
export interface SearchResponse { query: string; tokens: string[]; embedder: string; results: SearchResult[] }
export interface Stats {
  by_status: Record<string, number>; total: number; mean_ocr: number | null; mean_seconds: number | null;
  sent_external: number; auto_rate: number | null; pending_review: number;
}
export interface AuditRow { id: number; ts: number; actor: string; action: string; doc_id: string | null; detail: string | null }
export interface Config {
  real_models: boolean; vlm: string; ocr: string; embedder: string;
  thresholds: { auto_approve_min: number; unreadable_ocr_min: number; audit_sample_rate: number; totals_tolerance: number };
  privacy: { pii_types: string[]; pii_before_llm: boolean; serve_originals: boolean; retention_days: number; local_only_types: string[] };
  limits: { max_upload_mb: number; max_pages: number };
  samples: string[];
}
