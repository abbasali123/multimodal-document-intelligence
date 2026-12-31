import type { Status } from "../types";
import { STATUS_TONE, confTone, label, pct } from "../utils";

export function StatusBadge({ status }: { status: Status }) {
  return <span className={`badge ${STATUS_TONE[status]}`}>{label(status)}</span>;
}

export function ConfBar({ value }: { value: number }) {
  return (
    <span className="conf" title={`confidence ${value.toFixed(3)}`}>
      <span className="conf-track"><span className={`conf-fill ${confTone(value)}`} style={{ width: `${Math.round(value * 100)}%` }} /></span>
      <span className="conf-num">{pct(value)}</span>
    </span>
  );
}

export function Empty({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="card empty">
      <h3>{title}</h3>
      <p className="muted">{children}</p>
    </div>
  );
}
