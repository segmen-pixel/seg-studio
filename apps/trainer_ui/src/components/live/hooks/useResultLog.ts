// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useState } from "react";
import type { InferenceResult, InferenceStats } from "../types";

const EMPTY_STATS: InferenceStats = { total: 0, ok: 0, ng: 0, avgMs: 0 };

/** The last 200 results and the running counts, as Live Inspect and File Inspect keep them. */
export function useResultLog() {
  const [results, setResults] = useState<InferenceResult[]>([]);
  const [stats, setStats] = useState<InferenceStats>(EMPTY_STATS);

  const addResult = useCallback((result: InferenceResult) => {
    setResults((prev) => {
      const dropped = prev.length >= 199 ? prev.slice(0, prev.length - 199) : [];
      for (const old of dropped) { if (old.imageUrl) URL.revokeObjectURL(old.imageUrl); }
      return [...prev.slice(-199), result];
    });
    setStats((prev) => {
      const total = prev.total + 1;
      const ok = prev.ok + (result.judgement === "OK" ? 1 : 0);
      const ng = prev.ng + (result.judgement === "NG" ? 1 : 0);
      const avgMs = (prev.avgMs * prev.total + (result.latency_ms.total || 0)) / total;
      return { total, ok, ng, avgMs };
    });
  }, []);

  const clearResults = useCallback(() => {
    for (const r of results) { if (r.imageUrl) URL.revokeObjectURL(r.imageUrl); }
    setResults([]);
    setStats(EMPTY_STATS);
  }, [results]);

  return { results, stats, addResult, clearResults };
}
