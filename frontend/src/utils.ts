import type { Status } from "./types";

export const pct = (x: number | null | undefined) => (x == null ? "–" : `${Math.round(x * 100)}%`);
export const when = (ts: number) => new Date(ts * 1000).toLocaleString();
export const daysLeft = (ts: number, now = Date.now() / 1000) => Math.max(0, Math.ceil((ts - now) / 86400));
export const label = (s: string) => s.replace(/_/g, " ");

export const STATUS_TONE: Record<Status, string> = {
  processing: "info", auto_approved: "good", approved: "good", needs_review: "warn", rejected: "bad", failed: "bad",
};
export const confTone = (c: number) => (c >= 0.9 ? "good" : c >= 0.7 ? "warn" : "bad");

export const PII_COLORS: Record<string, string> = {
  email: "#2563eb", phone: "#7c3aed", iban: "#b45309", credit_card: "#b91c1c", ssn: "#b91c1c",
  person_name: "#0f766e", date_of_birth: "#be185d", id_number: "#4338ca",
};
