// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useMemo, useState } from "react";
import type { AreaUnit, InferenceResult } from "../types";

/** The confidence and size sliders, and the OK/NG they re-judge each result with. */
export function useRegionFilters(results: InferenceResult[]) {
  const [minConfidence, setMinConfidence] = useState(0); // 0–100
  const [minSize, setMinSize] = useState(0);
  const [maxSize, setMaxSize] = useState(0); // 0 = no limit

  // Calibration (px -> real unit)
  const [calPxDist] = useState(1);
  const [calRealDist] = useState(1);
  const [calUnit] = useState<AreaUnit>("px");
  const pxToArea = useCallback((px: number) => {
    if (calUnit === "px" || calPxDist <= 0) return `${px.toLocaleString()} px`;
    const scale = calRealDist / calPxDist;
    const area = px * scale * scale;
    return `${area.toFixed(2)} ${calUnit}²`;
  }, [calUnit, calPxDist, calRealDist]);

  // Filter regions by confidence and size
  const filterRegions = useCallback((r: InferenceResult): InferenceResult => {
    if (minConfidence === 0 && minSize === 0 && maxSize === 0) return r;
    const minConf = minConfidence / 100;
    const filtered = r.regions.filter((reg) => {
      if (reg.confidence < minConf) return false;
      if (minSize > 0 && reg.area_px < minSize) return false;
      if (maxSize > 0 && reg.area_px > maxSize) return false;
      return true;
    });
    if (filtered.length === r.regions.length) return r;
    return {
      ...r,
      regions: filtered,
      judgement: filtered.length > 0 ? "NG" : "OK",
      defect_found: filtered.length > 0,
      summary: { ...r.summary, num_defects: filtered.length },
    };
  }, [minConfidence, minSize, maxSize]);

  const filteredResults = useMemo(() => results.map(filterRegions), [results, filterRegions]);

  return {
    minConfidence, setMinConfidence,
    minSize, setMinSize,
    maxSize, setMaxSize,
    pxToArea,
    filteredResults,
  };
}
