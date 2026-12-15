// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React from "react";
import { useI18n } from "../../i18n";
import type { ClassItem, MetricsPayload, PredictionScore } from "../types";
import type { ImageItem } from "../ImageListPanel";

type Props = {
  metrics: MetricsPayload | null;
  /** Instance run (v0.9.8): render the segm-mAP/count subset instead of F1/mIoU. */
  isInstance?: boolean;
  activeRunId: string | null;
  predictBackend: "onnx" | "coreml";
  scoreCacheRef: React.RefObject<Map<string, PredictionScore>> | React.MutableRefObject<Map<string, PredictionScore>>;
  images: ImageItem[];
  confidenceThreshold: number;
  effectiveClasses: ClassItem[];
  pixelHist: { bins: number[]; counts: number[]; total_pixels: number } | null;
  cacheVersion: number;
};

export default React.memo(function MetricsSection({
  metrics,
  isInstance = false,
  activeRunId,
  predictBackend,
  scoreCacheRef,
  images,
  confidenceThreshold,
  effectiveClasses,
  pixelHist,
  cacheVersion: _cacheVersion,
}: Props) {
  const { t } = useI18n();
  // ── Segmentation inference chart data ──
  const chartScores: { id: string; name: string; fgConf: number }[] = [];
  if (activeRunId && scoreCacheRef.current) {
    const prefix = `${predictBackend}:${activeRunId}:`;
    for (const [key, score] of scoreCacheRef.current.entries()) {
      if (!key.startsWith(prefix)) continue;
      const imgId = key.slice(prefix.length).replace(/:tta$/, "");
      // Skip presence-only stubs: they carry class chips, not measurements,
      // and averaging their zeros dragged the reported mean toward 0.
      if (score.presence_only) continue;
      const img = images.find((item) => item.id === imgId);
      chartScores.push({ id: imgId, name: img?.name ?? imgId.slice(0, 8), fgConf: score.foreground_mean_confidence });
    }
  }
  chartScores.sort((a, b) => a.fgConf - b.fgConf);
  const avgConf = chartScores.length > 0 ? chartScores.reduce((s, x) => s + x.fgConf, 0) / chartScores.length : 0;

  // Training metrics
  const m = metrics?.metrics;
  // F1 curve from val-set threshold sweep: look up live F1 for current slider position.
  // Fallback to best_F1_val when curve missing or slider at 0.
  const f1Curve = m?.["f1_curve"] as
    Array<{ threshold: number; f1: number; precision?: number; recall?: number }> | undefined;
  const proCurve = m?.["pro_curve"] as
    Array<{
      threshold: number; pro: number; fpr: number;
      instance_recall?: number; instances_found?: number; instances_total?: number;
    }> | undefined;
  // The operating point every number on this row is read at: the slider when
  // the user has moved it, otherwise the threshold the run actually ships.
  const shippedThreshold = m && typeof m["optimal_threshold"] === "number"
    ? (m["optimal_threshold"] as number) : null;
  const opThreshold: number | null = confidenceThreshold > 0
    ? confidenceThreshold / 100
    : shippedThreshold;
  function nearest<T extends { threshold: number }>(curve: T[] | undefined, target: number | null): T | null {
    if (!curve || curve.length === 0 || target == null) return null;
    let best = curve[0];
    let dist = Math.abs(best.threshold - target);
    for (const pt of curve) {
      const d = Math.abs(pt.threshold - target);
      if (d < dist) { dist = d; best = pt; }
    }
    return best;
  }
  // best_F1_val / best_mIoU_val are the MONITORING regime: a subset of val at
  // a coarser stride, measured the same way every epoch so epochs can be
  // ranked against each other. They are not what the run produced, and
  // showing them here read as a worse model than the one that shipped: the
  // subset can score well below the full set.
  // The report pass is what goes here; the monitoring pair moves to the
  // tooltip on the epoch it selected.
  const livePoint = nearest(f1Curve, opThreshold);
  const liveF1 = livePoint?.f1 ?? null;
  const reportF1 = m && typeof m["F1_val"] === "number" ? (m["F1_val"] as number) : null;
  const reportMIoU = m && typeof m["mIoU_val"] === "number" ? (m["mIoU_val"] as number) : null;
  const monitorF1 = m && typeof m["best_F1_val"] === "number" ? (m["best_F1_val"] as number) : null;
  const monitorMIoU = m && typeof m["best_mIoU_val"] === "number" ? (m["best_mIoU_val"] as number) : null;
  const proPoint = nearest(proCurve, opThreshold);
  const bestF1 = (liveF1 ?? reportF1 ?? monitorF1)?.toFixed(3) ?? null;
  const bestMIoU = (reportMIoU ?? monitorMIoU)?.toFixed(3) ?? null;
  const proVal = proPoint ? proPoint.pro.toFixed(3) : null;
  const fprVal = proPoint ? `${(proPoint.fpr * 100).toFixed(3)}%` : null;
  // Precision and recall AT the operating point. F1 alone cannot say which
  // side of the trade a threshold move spent: the same F1 is reachable by
  // missing defects or by calling background a defect, and only one of those
  // is acceptable on an inspection line. Runs trained before the sweep
  // recorded them have neither, and the cells are simply absent.
  const precVal = typeof livePoint?.precision === "number" ? livePoint.precision.toFixed(3) : null;
  const recVal = typeof livePoint?.recall === "number" ? livePoint.recall.toFixed(3) : null;
  // Defect-level recall: how many GT defects were found at all, not how many
  // of their pixels. A model can hold a high pixel recall while dropping small
  // defects whole, and this is the cell that shows it.
  const instRecVal = typeof proPoint?.instance_recall === "number"
    ? proPoint.instance_recall.toFixed(3) : null;
  const instFoundLabel = proPoint && typeof proPoint.instances_found === "number"
    ? `${proPoint.instances_found} / ${proPoint.instances_total ?? "?"}`
    : null;
  const bestEpoch = m && typeof m["best_epoch"] === "number" ? String(m["best_epoch"]) : null;
  const epochTitle = monitorF1 != null
    ? t("metric.epoch.tooltip")
        .replace("{f1}", monitorF1.toFixed(3))
        .replace("{miou}", monitorMIoU != null ? monitorMIoU.toFixed(3) : "\u2014")
    : t("metric.epoch.tooltip").replace("{f1}", "\u2014").replace("{miou}", "\u2014");
  const loss = m && typeof m["loss"] === "number" ? (m["loss"] as number).toFixed(4) : null;

  const perClassF1Val = m?.["per_class_f1_val"] as Record<string, number> | undefined;
  const perClassPrecVal = m?.["per_class_precision_val"] as Record<string, number> | undefined;
  const perClassRecVal = m?.["per_class_recall_val"] as Record<string, number> | undefined;
  const perClassIoUVal = m?.["per_class_iou_val"] as Record<string, number> | undefined;
  const classIdsInMetrics = new Set<string>();
  [perClassF1Val, perClassPrecVal, perClassRecVal, perClassIoUVal].forEach((obj) => {
    if (obj) Object.keys(obj).forEach((k) => classIdsInMetrics.add(k));
  });
  const sortedClassIds = Array.from(classIdsInMetrics).sort((a, b) => Number(a) - Number(b));

  // ── Instance runs: segm mAP / AR / exact-count subset + dataset stats ──
  if (isInstance) {
    const numOrNull = (key: string): number | null =>
      m && typeof m[key] === "number" ? (m[key] as number) : null;
    const segmMap = numOrNull("segm_mAP_50_95_val");
    const segmAp50 = numOrNull("segm_mAP_50_val");
    const arVal = numOrNull("AR_val");
    const countExact = numOrNull("count_exact_val");
    const countN = numOrNull("count_exact_val_n");
    const instEpoch = numOrNull("best_epoch");
    // The count sweep, under its own name: these are objects agreed on, not
    // defect regions half-covered, and metric.instanceRecall.tooltip promises
    // the latter. Reusing that key would have made the tooltip a lie.
    const countCurve = m?.["count_curve"] as
      Array<{
        threshold: number; f1: number; precision: number; recall: number;
        objects_found?: number; objects_total?: number;
        objects_matched?: number; objects_missed?: number; detections_unmatched?: number;
      }> | undefined;
    const countPoint = nearest(countCurve, opThreshold);
    const countPrec = countPoint ? countPoint.precision.toFixed(3) : null;
    const countRec = countPoint ? countPoint.recall.toFixed(3) : null;
    const objectsLabel = countPoint && typeof countPoint.objects_total === "number"
      ? `${countPoint.objects_found ?? 0} / ${countPoint.objects_total}`
      : null;
    // The same sweep, object for object: how many labelled objects have a
    // detection on them, and how many detections are on none. A run measured
    // before the sweep paired them has neither, and the cells are absent.
    const placedLabel = countPoint && typeof countPoint.objects_matched === "number"
      ? `${countPoint.objects_matched} / ${countPoint.objects_matched + (countPoint.objects_missed ?? 0)}`
      : null;
    const unmatchedLabel = countPoint && typeof countPoint.detections_unmatched === "number"
      ? String(countPoint.detections_unmatched)
      : null;
    const stats = (m?.["dataset_stats"] ?? null) as Record<string, unknown> | null;
    if (segmMap == null && countExact == null && !stats && !countCurve) return null;
    return (
      <div className="section" style={{ marginTop: 12 }} data-testid="instance-metrics">
        <div className="section-title">{t("results.metrics.instanceTitle")}</div>
        <div className="score-grid">
          <span className="score-label">mAP</span>
          <span className="score-val best">{segmMap != null ? segmMap.toFixed(3) : "—"}</span>
          <span className="score-label">AP50</span>
          <span className="score-val">{segmAp50 != null ? segmAp50.toFixed(3) : "—"}</span>
          <span className="score-label">AR</span>
          <span className="score-val">{arVal != null ? arVal.toFixed(3) : "—"}</span>
          {opThreshold != null && (
            <>
              <span className="score-label" title={t("metric.threshold.tooltip")}>thr</span>
              <span className="score-val">{opThreshold.toFixed(2)}</span>
            </>
          )}
          {countPrec && countRec && (
            <>
              <span className="score-label" title={t("metric.countPrecision.tooltip")}>P</span>
              <span className="score-val">{countPrec}</span>
              <span className="score-label" title={t("metric.countRecall.tooltip")}>R</span>
              <span className="score-val">{countRec}</span>
            </>
          )}
          {objectsLabel && (
            <>
              <span className="score-label" title={t("metric.objectsFound.tooltip")}>
                {t("results.metrics.objectsFound")}
              </span>
              <span className="score-val">{objectsLabel}</span>
            </>
          )}
          {placedLabel && (
            <>
              <span className="score-label" title={t("metric.objectsMatched.tooltip")}>
                {t("results.metrics.objectsMatched")}
              </span>
              <span className="score-val" data-testid="instance-objects-matched">{placedLabel}</span>
            </>
          )}
          {unmatchedLabel && (
            <>
              <span className="score-label" title={t("metric.detectionsUnmatched.tooltip")}>
                {t("results.metrics.detectionsUnmatched")}
              </span>
              <span className="score-val" data-testid="instance-detections-unmatched">{unmatchedLabel}</span>
            </>
          )}
          <span className="score-label">Ep</span>
          <span className="score-val">{instEpoch != null ? String(instEpoch) : "—"}</span>
        </div>
        {countExact != null && countN != null && countN > 0 && (
          <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
            {t("results.metrics.countExact")
              .replace("{ok}", String(countExact))
              .replace("{n}", String(countN))}
          </div>
        )}
        {stats && (
          <div className="muted" style={{ fontSize: 10, marginTop: 4 }}>
            {t("results.metrics.instanceDataset")
              .replace("{train}", String(stats["n_train_images"] ?? "—"))
              .replace("{val}", String(stats["n_val_images"] ?? "—"))
              .replace("{cutouts}", String(stats["n_cutouts"] ?? "—"))
              .replace("{real}", String(stats["n_real_full"] ?? "—"))}
          </div>
        )}
      </div>
    );
  }

  const hasSegData = bestF1 != null || chartScores.length > 0;
  if (!hasSegData) return null;

  return (
    <div className="section" style={{ marginTop: 12 }}>
      <div className="section-title">{t("results.metrics.allImageScores")}</div>
      {/* Every number below is read out of the run's training-time val sweep,
          indexed by threshold. The slider moves them because the sweep has a
          threshold axis; nothing else here can, and post-processing is not an
          axis of it. Without saying so, a min-area value that visibly changes
          the picture and leaves F1 untouched reads as a broken calculation. */}
      <div className="muted" style={{ fontSize: 10, marginTop: 2, marginBottom: 6, lineHeight: 1.35 }}>
        {t("results.metrics.allImageScores.note")}
      </div>

      {/* ── Segmentation: Training score grid ── */}
      {bestF1 && (
        <div className="score-grid">
          <span className="score-label" title={t("metric.f1.tooltip")}>F1</span>
          <span className="score-val best">{bestF1}</span>
          {opThreshold != null && (
            <>
              <span className="score-label" title={t("metric.threshold.tooltip")}>thr</span>
              <span className="score-val">{opThreshold.toFixed(2)}</span>
            </>
          )}
          {precVal && recVal && (
            <>
              <span className="score-label" title={t("metric.precision.tooltip")}>P</span>
              <span className="score-val">{precVal}</span>
              <span className="score-label" title={t("metric.recall.tooltip")}>R</span>
              <span className="score-val">{recVal}</span>
            </>
          )}
          {instRecVal && (
            <>
              <span className="score-label" title={t("metric.instanceRecall.tooltip")}>
                {t("results.metrics.defectRecall")}
              </span>
              <span className="score-val" title={instFoundLabel ?? undefined}>
                {instRecVal}
                {instFoundLabel && (
                  <span className="muted" style={{ fontSize: 10, marginLeft: 4 }}>
                    ({instFoundLabel})
                  </span>
                )}
              </span>
            </>
          )}
          <span className="score-label" title={t("metric.miou.tooltip")}>mIoU</span>
          <span className="score-val">{bestMIoU ?? "\u2014"}</span>
          {proVal && (
            <>
              <span className="score-label" title={t("metric.pro.tooltip")}>PRO</span>
              <span className="score-val">{proVal}</span>
              <span className="score-label" title={t("metric.fpr.tooltip")}>FPR</span>
              <span className="score-val">{fprVal}</span>
            </>
          )}
          <span className="score-label" title={epochTitle}>Ep</span>
          <span className="score-val">{bestEpoch ?? "\u2014"}</span>
          <span className="score-label">{t("results.loss")}</span>
          <span className="score-val">{loss ?? "\u2014"}</span>
        </div>
      )}
      {/* ── Segmentation: Confidence distribution histogram ── */}
      {chartScores.length > 0 && (() => {
        const BIN_COUNT = 10;
        const bins = new Array(BIN_COUNT).fill(0);
        for (const s of chartScores) {
          const idx = Math.min(BIN_COUNT - 1, Math.floor(s.fgConf * BIN_COUNT));
          bins[idx]++;
        }
        const maxBin = Math.max(1, ...bins);
        const threshBin = Math.floor(confidenceThreshold / 100 * BIN_COUNT);
        return (
          <>
            <div className="muted" style={{ fontSize: 10, marginTop: 8, marginBottom: 2 }}>
              {t("results.metrics.fgConfDist").replace("{n}", String(chartScores.length)).replace("{avg}", (avgConf * 100).toFixed(1))}
            </div>
            <div style={{ display: "flex", width: "100%", height: 80 }}>
              {/* Y-axis */}
              <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", fontSize: 8, color: "#888", width: 20, flexShrink: 0, textAlign: "right", paddingRight: 3 }}>
                <span>{maxBin}</span><span>{Math.ceil(maxBin / 2)}</span><span>0</span>
              </div>
              {/* Histogram */}
              <div style={{ position: "relative", flex: 1, minWidth: 0, height: "100%" }}>
                {[0, 0.5, 1].map((v) => (
                  <div key={v} style={{ position: "absolute", left: 0, right: 0, bottom: `${v * 100}%`, borderBottom: "1px solid rgba(255,255,255,0.06)", pointerEvents: "none" }} />
                ))}
                {/* Confidence threshold line */}
                {confidenceThreshold > 0 && (
                  <div style={{
                    position: "absolute", bottom: 0, top: 0,
                    left: `${confidenceThreshold}%`,
                    borderLeft: "2px dashed rgba(79,195,247,0.7)",
                    pointerEvents: "none", zIndex: 2,
                  }}>
                    <span style={{ position: "absolute", top: -1, left: 3, fontSize: 8, color: "#4fc3f7", whiteSpace: "nowrap" }}>{confidenceThreshold}%</span>
                  </div>
                )}
                <div style={{ display: "flex", alignItems: "flex-end", width: "100%", height: "100%" }}>
                  {bins.map((count, i) => {
                    const pct = (i + 0.5) * (100 / BIN_COUNT);
                    const h = count > 0 ? Math.max(2, (count / maxBin) * 76) : 0;
                    const color = pct >= 80 ? "#4caf50" : pct >= 50 ? "#ff9800" : "#f44336";
                    const belowThreshold = i < threshBin;
                    return (
                      <div
                        key={i}
                        style={{
                          flex: 1, minWidth: 0, height: h, background: color,
                          borderRadius: 1, marginRight: 1,
                          opacity: belowThreshold ? 0.25 : 0.8,
                        }}
                        title={t("results.metrics.binTooltip").replace("{range}", `${i * 10}%-${(i + 1) * 10}%`).replace("{count}", String(count))}
                      />
                    );
                  })}
                </div>
              </div>
            </div>
            {/* X-axis */}
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 8, color: "#888", marginTop: 1, marginLeft: 20 }}>
              <span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>
            </div>
            <div className="muted" style={{ fontSize: 9, display: "flex", gap: 8, marginTop: 2 }}>
              <span style={{ color: "#f44336" }}>● &lt;50%</span>
              <span style={{ color: "#ff9800" }}>● 50-80%</span>
              <span style={{ color: "#4caf50" }}>● &gt;80%</span>
              {confidenceThreshold > 0 && <span style={{ color: "#4fc3f7" }}>┆ threshold</span>}
            </div>
          </>
        );
      })()}
      {/* ── Segmentation: Pixel-level confidence histogram ── */}
      {pixelHist && pixelHist.total_pixels > 0 && (() => {
        const { bins: binEdges, counts } = pixelHist;
        const maxCount = Math.max(1, ...counts);
        const BIN_COUNT = counts.length;
        return (
          <>
            <div className="muted" style={{ fontSize: 10, marginTop: 10, marginBottom: 2 }}>
              {t("results.metrics.pixelConfDist").replace("{px}", (pixelHist.total_pixels / 1000000).toFixed(1))}
            </div>
            <div style={{ display: "flex", width: "100%", height: 80 }}>
              <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", fontSize: 8, color: "#888", width: 28, flexShrink: 0, textAlign: "right", paddingRight: 3 }}>
                <span>{maxCount > 1000000 ? `${(maxCount/1000000).toFixed(1)}M` : maxCount > 1000 ? `${(maxCount/1000).toFixed(0)}K` : maxCount}</span>
                <span>0</span>
              </div>
              <div style={{ position: "relative", flex: 1, minWidth: 0, height: "100%" }}>
                {confidenceThreshold > 0 && (
                  <div style={{
                    position: "absolute", bottom: 0, top: 0,
                    left: `${confidenceThreshold}%`,
                    borderLeft: "2px dashed rgba(79,195,247,0.7)",
                    pointerEvents: "none", zIndex: 2,
                  }} />
                )}
                <div style={{ display: "flex", alignItems: "flex-end", width: "100%", height: "100%" }}>
                  {counts.map((count, i) => {
                    const pct = ((binEdges[i] + binEdges[i + 1]) / 2) * 100;
                    const h = count > 0 ? Math.max(1, (count / maxCount) * 76) : 0;
                    const color = pct >= 80 ? "#66bb6a" : pct >= 50 ? "#ffb74d" : "#ef5350";
                    return (
                      <div
                        key={i}
                        style={{ flex: 1, minWidth: 0, height: h, background: color, opacity: 0.8, marginRight: BIN_COUNT > 30 ? 0 : 1 }}
                        title={`${(binEdges[i] * 100).toFixed(0)}-${(binEdges[i + 1] * 100).toFixed(0)}%: ${count.toLocaleString()} px`}
                      />
                    );
                  })}
                </div>
              </div>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 8, color: "#888", marginTop: 1, marginLeft: 28 }}>
              <span>0%</span><span>50%</span><span>100%</span>
            </div>
          </>
        );
      })()}
      {/* Per-class metrics table */}
      {sortedClassIds.length > 0 && (
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, marginTop: 8 }}>
          <thead>
            <tr>
              <th style={{ textAlign: "left", padding: "2px 4px" }}>{t("results.class")}</th>
              <th style={{ textAlign: "right", padding: "2px 4px" }}>F1</th>
              <th style={{ textAlign: "right", padding: "2px 4px" }}>Prec</th>
              <th style={{ textAlign: "right", padding: "2px 4px" }}>Rec</th>
              <th style={{ textAlign: "right", padding: "2px 4px" }}>IoU</th>
            </tr>
          </thead>
          <tbody>
            {sortedClassIds.map((id) => {
              const classId = Number(id);
              const cls = effectiveClasses.find((c) => c.id === classId);
              return (
                <tr key={`pcm-${id}`}>
                  <td style={{ padding: "2px 4px" }}>
                    <div className="row" style={{ gap: 4 }}>
                      <div style={{ width: 10, height: 10, borderRadius: 3, border: "1px solid var(--border)", background: cls ? `rgb(${cls.color[0]}, ${cls.color[1]}, ${cls.color[2]})` : "#888" }} />
                      {cls?.name ?? `class${id}`}
                    </div>
                  </td>
                  <td style={{ textAlign: "right", padding: "2px 4px" }}>{(perClassF1Val?.[id] ?? 0).toFixed(3)}</td>
                  <td style={{ textAlign: "right", padding: "2px 4px" }}>{(perClassPrecVal?.[id] ?? 0).toFixed(3)}</td>
                  <td style={{ textAlign: "right", padding: "2px 4px" }}>{(perClassRecVal?.[id] ?? 0).toFixed(3)}</td>
                  <td style={{ textAlign: "right", padding: "2px 4px" }}>{(perClassIoUVal?.[id] ?? 0).toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
});
