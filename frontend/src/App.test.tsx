import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, vi } from "vitest";
import DocumentDetail from "./pages/DocumentDetail";
import Documents from "./pages/Documents";
import Review from "./pages/Review";
import Search from "./pages/Search";
import type { DocDetail, DocSummary } from "./types";

const summary = (over: Partial<DocSummary> = {}): DocSummary => ({
  id: "d1", filename: "inv.png", status: "needs_review", doc_type: "invoice", type_confidence: 0.99,
  created_at: 1, expires_at: 99999999, page_count: 1, ocr_mean: 0.97, route_reasons: ["check failed: totals"],
  sent_external: 1, elapsed_s: 3, error: null, reviewer: null, reviewed_at: null, issue_count: 1, ...over,
});
const detail: DocDetail = {
  ...summary(),
  fields: [
    { name: "vendor_name", value: "Acme", kind: null, required: true, confidence: 0.99, model_confidence: 1, grounding: 1, ocr_confidence: 0.97, redacted: false, issues: [], corrected: false },
    { name: "total", value: "1,528.00", kind: "money", required: true, confidence: 0.7, model_confidence: 0.9, grounding: 0.5, ocr_confidence: 0.9, redacted: false, issues: ["total does not add up"], corrected: false },
    { name: "bill_to_email", value: "[EMAIL]", kind: "email", required: false, confidence: 1, model_confidence: 1, grounding: 1, ocr_confidence: 1, redacted: true, issues: [], corrected: false },
  ],
  line_items: [], line_item_confidence: null, issues: [{ severity: "error", field: "total", code: "totals_mismatch", message: "subtotal + tax != total" }],
  pii: { counts: { email: 1 }, spans: [] }, extraction_meta: { attempts: 1, repairs: 0, fell_back: false },
  models: { ocr: "rapidocr", extractor: "openai:gpt-4o-mini", embedder: "hash" }, reviews: [],
};

const calls: { url: string; init?: RequestInit }[] = [];
function mockFetch(routes: Record<string, unknown>) {
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const key = Object.keys(routes).find((k) => url.startsWith(k) && (!init?.method || k.startsWith(init.method + " ") || !k.includes(" ")));
    const hit = Object.keys(routes).find((k) => (k.includes(" ") ? k === `${init?.method ?? "GET"} ${url.split("?")[0]}` : false)) ?? key;
    if (!hit) return new Response("{}", { status: 404 });
    return new Response(JSON.stringify(routes[hit]), { status: 200 });
  }));
}

beforeEach(() => {
  calls.length = 0;
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:x", revokeObjectURL: () => {} }));
});
afterEach(() => vi.unstubAllGlobals());

test("documents page lists documents with routing reason and samples", async () => {
  mockFetch({
    "/api/config": { samples: ["invoice", "receipt"], limits: { max_upload_mb: 15 } },
    "/api/documents": [summary()],
  });
  render(<Documents />);
  expect(await screen.findByText("inv.png")).toBeInTheDocument();
  expect(screen.getByText("check failed: totals")).toBeInTheDocument();
  expect(screen.getByText("redacted copy")).toBeInTheDocument();
  expect(await screen.findByRole("button", { name: "receipt" })).toBeInTheDocument();
});

test("upload without a file shows a message instead of calling the API", async () => {
  mockFetch({ "/api/config": { samples: [], limits: { max_upload_mb: 15 } }, "/api/documents": [] });
  render(<Documents />);
  await userEvent.click(await screen.findByRole("button", { name: "Upload" }));
  expect(screen.getByText("Choose a file first")).toBeInTheDocument();
  expect(calls.some((c) => c.init?.method === "POST")).toBe(false);
});

test("review queue shows reasons and links to the document", async () => {
  mockFetch({ "/api/review/queue": [summary()] });
  render(<Review />);
  expect(await screen.findByText("check failed: totals")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Review" })).toHaveAttribute("href", "#/documents/d1");
});

test("review form sends only the changed fields and never offers redacted ones", async () => {
  mockFetch({
    "/api/documents/d1/pages": [{ n: 1, width: 100, height: 100, lines: [] }],
    "/api/documents/d1": detail,
    "POST /api/documents/d1/review": { ...detail, status: "approved" },
  });
  render(<DocumentDetail id="d1" />);
  const total = await screen.findByLabelText(/^total/);
  expect(screen.queryByLabelText(/bill to email/)).toBeNull();
  fireEvent.change(total, { target: { value: "1,428.00" } });
  await userEvent.click(screen.getByRole("button", { name: /Approve with 1 correction/ }));
  await waitFor(() => expect(calls.some((c) => c.init?.method === "POST")).toBe(true));
  const post = calls.find((c) => c.init?.method === "POST")!;
  expect(JSON.parse(post.init!.body as string)).toEqual({ action: "approve", corrections: { total: "1,428.00" }, note: null });
});

test("document page explains the routing and validation issues", async () => {
  mockFetch({ "/api/documents/d1/pages": [], "/api/documents/d1": detail });
  render(<DocumentDetail id="d1" />);
  expect(await screen.findByText("Why this routing")).toBeInTheDocument();
  expect(screen.getByText("subtotal + tax != total")).toBeInTheDocument();
  expect(screen.getByText(/Only the redacted image and masked OCR text/)).toBeInTheDocument();
});

test("search shows ranked pages and the token to region matches", async () => {
  mockFetch({
    "/api/documents/d1/pages": [{ n: 1, width: 100, height: 100, lines: [] }],
    "POST /api/search": {
      query: "total", tokens: ["total"], embedder: "hash",
      results: [{ doc_id: "d1", page: 1, filename: "inv.png", doc_type: "invoice", score: 0.61, matches: [{ token: "total", text: "Amount", similarity: 0.8, box: [1, 1, 5, 5] }] }],
    },
  });
  render(<Search />);
  await userEvent.type(screen.getByLabelText("Search query"), "total");
  await userEvent.click(screen.getByRole("button", { name: "Search" }));
  expect(await screen.findByText("score 0.610")).toBeInTheDocument();
  expect(screen.getByText(/“Amount”/)).toBeInTheDocument();
});
