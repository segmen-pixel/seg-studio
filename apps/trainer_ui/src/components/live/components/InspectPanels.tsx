// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React from "react";
import { useI18n } from "../../../i18n";
import { formatThreshold } from "../regionDrawing";
import type { InferenceResult, InferenceStats, SessionConfig } from "../types";

/** The run's settings this tab runs it with: the camera's stride and threshold, or a still image's. */
export function TrainConfigSection({ config: cfg, mode }: { config: SessionConfig | null; mode: "camera" | "file" }) {
  const { t } = useI18n();
  const camera = mode === "camera";
  return (
    <div className="inspect-side-section">
      <div className="inspect-side-title">{t("live.trainConfig")}</div>
      {cfg ? (
        <>
          <div className="inspect-side-row"><span className="muted">{t("training.architecture")}</span><span>{cfg.arch}</span></div>
          <div className="inspect-side-row"><span className="muted">{t("training.patch")}</span><span>{cfg.patch_size}</span></div>
          <div className="inspect-side-row"><span className="muted">{t("training.outputStride")}</span><span>{cfg.output_stride}</span></div>
          <div className="inspect-side-row">
            <span className="muted">{t("live.row.stride")}</span>
            <span>{(camera ? cfg.sw_stride : cfg.sw_stride_still) || "—"}</span>
          </div>
          <div className="inspect-side-row">
            <span className="muted">{t("live.row.threshold")}</span>
            <span style={{ whiteSpace: "nowrap" }}>
              {formatThreshold(camera ? cfg.inference_threshold : cfg.inference_threshold_still)}
              {camera && !cfg.realtime_threshold_own ? " ※" : ""}
            </span>
          </div>
          {camera && !cfg.realtime_threshold_own && (
            <div className="muted" style={{ fontSize: 10, lineHeight: 1.4, marginTop: 2 }}>{t("live.thresholdNotOwn")}</div>
          )}
        </>
      ) : <div className="muted" style={{ fontSize: 11 }}>—</div>}
    </div>
  );
}

type InspectRightPanelProps = {
  /** Sections above the sliders: the training config the tab runs with, and the like. */
  header?: React.ReactNode;
  /** The result the panel describes: the newest frame, or the picture File Inspect shows. */
  result: InferenceResult | null;
  stats: InferenceStats;
  showRegionCount: boolean;
  showArea: boolean;
  pxToArea: (px: number) => string;
  minConfidence: number;
  setMinConfidence: (v: number) => void;
  minSize: number;
  setMinSize: (v: number) => void;
  maxSize: number;
  setMaxSize: (v: number) => void;
  sizeSliderMax: number;
};

/** Confidence slider, latency, running counts, size filter and the detected classes. */
export function InspectRightPanel({
  header,
  result,
  stats,
  showRegionCount,
  showArea,
  pxToArea,
  minConfidence,
  setMinConfidence,
  minSize,
  setMinSize,
  maxSize,
  setMaxSize,
  sizeSliderMax,
}: InspectRightPanelProps) {
  const { t } = useI18n();
  const ms = (v: number | undefined) => (v != null ? `${v.toFixed(0)}ms` : "—");
  return (
    <div className="inspect-side-panel inspect-side-right">
      {header}
      <div className="inspect-side-section">
        <div className="inspect-side-title">{t("live.detailConfidence")}</div>
        <div className="inspect-side-row">
          <span style={{ fontSize: 10, minWidth: 32 }}>{minConfidence}%</span>
          <input
            type="range" min={0} max={100} value={minConfidence}
            onChange={(e) => setMinConfidence(Number(e.target.value))}
            className="inspect-size-slider"
          />
        </div>
      </div>
      <div className="inspect-side-section">
        <div className="inspect-side-title">{t("live.latency")}</div>
        {result ? (
          <>
            <div className="inspect-side-row"><span className="muted">{t("live.latency.total")}</span><span>{ms(result.latency_ms.total)}</span></div>
            <div className="inspect-side-row"><span className="muted">{t("live.latency.infer")}</span><span>{ms(result.latency_ms.inference)}</span></div>
            <div className="inspect-side-row"><span className="muted">{t("live.latency.pre")}</span><span>{ms(result.latency_ms.preprocess)}</span></div>
            <div className="inspect-side-row"><span className="muted">{t("live.latency.post")}</span><span>{ms(result.latency_ms.postprocess)}</span></div>
          </>
        ) : <div className="muted" style={{ fontSize: 11 }}>—</div>}
      </div>
      <div className="inspect-side-section">
        <div className="inspect-side-title">{t("live.throughput")}</div>
        <div className="inspect-side-row"><span className="muted">{t("live.stats.total")}</span><span>{stats.total}</span></div>
        <div className="inspect-side-row"><span className="muted">{t("live.stats.ok")}</span><span className="inspect-ok">{stats.ok}</span></div>
        <div className="inspect-side-row"><span className="muted">{t("live.stats.ng")}</span><span className="inspect-ng">{stats.ng}</span></div>
        <div className="inspect-side-row"><span className="muted">{t("live.stats.avg")}</span><span>{stats.avgMs.toFixed(1)}ms</span></div>
      </div>
      <div className="inspect-side-section">
        <div className="inspect-side-title">{t("results.sizeFilter")}</div>
        <div className="inspect-side-row" style={{ gap: 8 }}>
          <span className="muted" style={{ minWidth: 28 }}>{t("live.sizeMin")}</span>
          <span style={{ fontSize: 10, minWidth: 32 }}>{minSize}</span>
          <input
            type="range" min={0} max={sizeSliderMax} value={minSize}
            onChange={(e) => setMinSize(Number(e.target.value))}
            className="inspect-size-slider"
          />
        </div>
        <div className="inspect-side-row" style={{ gap: 8 }}>
          <span className="muted" style={{ minWidth: 28 }}>{t("live.sizeMax")}</span>
          <span style={{ fontSize: 10, minWidth: 32 }}>{maxSize === 0 ? "∞" : maxSize}</span>
          <input
            type="range" min={0} max={sizeSliderMax} value={maxSize}
            onChange={(e) => setMaxSize(Number(e.target.value))}
            className="inspect-size-slider"
          />
        </div>
      </div>
      <div className="inspect-side-section">
        <div className="inspect-side-title">{t("live.detectedClasses")}</div>
        {result && result.regions.length > 0 ? (
          result.regions.map((r, i) => (
            <div key={i} className="inspect-side-row">
              <span>{r.class}</span>
              <span>
                <span className="muted">{(r.confidence * 100).toFixed(0)}%</span>
                {showArea && <span className="muted" style={{ marginLeft: 4 }}>{pxToArea(r.area_px)}</span>}
              </span>
            </div>
          ))
        ) : (
          <div className="muted" style={{ fontSize: 11 }}>—</div>
        )}
        {result && showRegionCount && (
          <div className="inspect-side-row" style={{ marginTop: 2, borderTop: "1px solid var(--border)", paddingTop: 2 }}>
            <span className="muted">{t("live.defects")}</span><span>{result.summary.num_defects}</span>
          </div>
        )}
        {result && showArea && (
          <div className="inspect-side-row">
            <span className="muted">{t("live.fgRatio")}</span><span>{(result.summary.fg_ratio * 100).toFixed(2)}%</span>
          </div>
        )}
      </div>
    </div>
  );
}
