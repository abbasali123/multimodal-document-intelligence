import { useCallback, useEffect, useRef, useState } from "react";

/** Call `fn` now and then every `intervalMs` while `enabled`; exposes the latest result. */
export function usePolling<T>(fn: () => Promise<T>, intervalMs: number, deps: unknown[], enabled = true) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  const refresh = useCallback(async () => {
    try {
      setData(await fnRef.current());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    setData(null);
    void refresh();
    if (!enabled) return;
    const t = setInterval(() => void refresh(), intervalMs);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, intervalMs, refresh]);

  return { data, error, refresh, setData };
}
