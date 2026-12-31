import { useEffect, useState } from "react";
import { fetchPageImage } from "../api";
import type { OcrLine, PageInfo, PiiSpan, SearchMatch } from "../types";
import { PII_COLORS } from "../utils";

export interface Overlay { box: number[]; color: string; title: string }

interface Props {
  docId: string;
  page: PageInfo;
  variant: "redacted" | "original";
  showOcr?: boolean;
  pii?: PiiSpan[];
  matches?: SearchMatch[];
}

/** Page image with boxes drawn in image-pixel space, scaled by the SVG viewBox. */
export default function PageViewer({ docId, page, variant, showOcr, pii = [], matches = [] }: Props) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let url: string | null = null;
    let live = true;
    setError(null);
    fetchPageImage(docId, page.n, variant)
      .then((u) => { if (live) { url = u; setSrc(u); } else URL.revokeObjectURL(u); })
      .catch((e: Error) => live && setError(e.message));
    return () => { live = false; if (url) URL.revokeObjectURL(url); };
  }, [docId, page.n, variant]);

  const overlays: Overlay[] = [
    ...(showOcr ? page.lines.map((l: OcrLine) => ({ box: l.box, color: "#4f46e5", title: `${l.text} (${Math.round(l.conf * 100)}%)` })) : []),
    ...pii.filter((s) => s.page === page.n && s.box).map((s) => ({ box: s.box as number[], color: PII_COLORS[s.type] ?? "#b91c1c", title: s.type })),
    ...matches.map((m) => ({ box: m.box, color: "#f59e0b", title: `“${m.token}” → ${m.text} (${m.similarity.toFixed(2)})` })),
  ];

  if (error) return <div className="viewer-error muted">{error}</div>;
  return (
    <div className="viewer" style={{ aspectRatio: `${page.width} / ${page.height}` }}>
      {src ? <img src={src} alt={`Page ${page.n}`} /> : <div className="viewer-loading muted">Loading page…</div>}
      <svg viewBox={`0 0 ${page.width} ${page.height}`} preserveAspectRatio="none">
        {overlays.map((o, i) => (
          <rect key={i} x={o.box[0]} y={o.box[1]} width={o.box[2] - o.box[0]} height={o.box[3] - o.box[1]}
            fill={o.color} fillOpacity={0.14} stroke={o.color} strokeWidth={3} rx={4}>
            <title>{o.title}</title>
          </rect>
        ))}
      </svg>
    </div>
  );
}
