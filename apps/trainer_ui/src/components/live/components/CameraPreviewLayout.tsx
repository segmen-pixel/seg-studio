// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useEffect, useRef } from "react";
import { useI18n } from "../../../i18n";
import { drawRegions } from "../regionDrawing";
import type { CameraConfig, CameraState, InferenceResult, InferenceStats, SessionInfo } from "../types";
import { InspectRightPanel, TrainConfigSection } from "./InspectPanels";

type CameraPreviewLayoutProps = {
  cameraState: CameraState;
  cameraConfig: CameraConfig;
  previewFps: number;
  previewCanvasRef: React.RefObject<HTMLCanvasElement>;
  session: SessionInfo | null;
  results: InferenceResult[];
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

export function CameraPreviewLayout({
  cameraState,
  cameraConfig,
  previewFps,
  previewCanvasRef,
  session,
  results,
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
}: CameraPreviewLayoutProps) {
  const { t } = useI18n();

  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);

  // Draw bbox + class labels on overlay canvas
  useEffect(() => {
    const overlay = overlayCanvasRef.current;
    const preview = previewCanvasRef.current;
    if (!overlay || !preview) return;
    const lastR = results.length > 0 ? results[results.length - 1]! : null;

    // Match overlay size to preview canvas internal size
    overlay.width = preview.width;
    overlay.height = preview.height;
    drawRegions(overlay, lastR ? lastR.regions : []);
  }, [results, previewCanvasRef]);

  // The view and its panels stay up while the camera is off, so the camera
  // has its place and the sliders can be set before it starts.
  const idle = cameraState === "IDLE";
  const lastResult = results.length > 0 ? results[results.length - 1]! : null;

  return (
    <div className="inspect-preview-layout">
      {/* Left: Camera info + Status */}
      <div className="inspect-side-panel inspect-side-left">
        <div className="inspect-side-section">
          <div className="inspect-side-title">{t("live.cameraInfo")}</div>
          <div className="inspect-side-row"><span className="muted">{t("live.row.device")}</span><span>{cameraConfig.device_id}</span></div>
          <div className="inspect-side-row"><span className="muted">{t("live.row.resolution")}</span><span>{cameraConfig.width}×{cameraConfig.height}</span></div>
          <div className="inspect-side-row"><span className="muted">{t("live.row.fps")}</span><span>{cameraConfig.fps}</span></div>
          <div className="inspect-side-row"><span className="muted">{t("live.row.preview")}</span><span>{idle ? "—" : `${previewFps} fps`}</span></div>
        </div>
        <div className="inspect-side-section">
          <div className="inspect-side-title">{t("live.status")}</div>
          <div className="inspect-side-row">
            <span className="muted">{t("live.row.state")}</span>
            <span className={`inspect-side-badge inspect-side-badge-${cameraState.toLowerCase()}`}>
              {cameraState === "INSPECT" ? t("live.state.inspect") : cameraState === "PREVIEW" ? t("live.state.preview") : t("live.state.idle")}
            </span>
          </div>
          <div className="inspect-side-row"><span className="muted">{t("live.row.session")}</span><span>{session ? t("live.sessionActive") : "—"}</span></div>
          {session && <div className="inspect-side-row"><span className="muted">{t("live.row.device")}</span><span>{session.device}</span></div>}
          {session && <div className="inspect-side-row"><span className="muted">{t("live.row.model")}</span><span style={{ fontSize: 10 }}>{runIdOf(session.model_id).slice(0, 8)}</span></div>}
        </div>
      </div>

      {/* Center: Camera preview */}
      <div className="inspect-preview">
        {/* Kept mounted while the camera is off, so the first frame has somewhere to go. */}
        <canvas
          ref={previewCanvasRef}
          style={{ display: idle ? "none" : undefined, width: "100%", maxHeight: "calc(70vh * var(--ui-unzoom))", objectFit: "contain", background: "#111" }}
        />
        {idle ? (
          <div className="inspect-preview-idle" style={{ aspectRatio: `${cameraConfig.width} / ${cameraConfig.height}` }}>
            {t("live.cameraIdleHint")}
          </div>
        ) : (
          <>
            {lastResult?.maskUrl && (
              <img
                src={lastResult.maskUrl}
                className="inspect-preview-mask"
                alt=""
              />
            )}
            <canvas
              ref={overlayCanvasRef}
              className="inspect-preview-mask"
              style={{ pointerEvents: "none" }}
            />
            <div className="inspect-preview-badge">
              <span className={`inspect-badge ${cameraState === "INSPECT" ? "inspect-badge-ng" : "inspect-badge-ok"}`}>
                {cameraState === "INSPECT" ? t("live.state.inspect") : t("live.state.preview")}
              </span>
            </div>
          </>
        )}
      </div>

      {/* Right: loaded config + Confidence bar + Latency + Stats + Size filter + Detected classes */}
      <InspectRightPanel
        header={<TrainConfigSection config={session?.config ?? null} mode="camera" />}
        result={lastResult}
        stats={stats}
        showRegionCount={showRegionCount}
        showArea={showArea}
        pxToArea={pxToArea}
        minConfidence={minConfidence}
        setMinConfidence={setMinConfidence}
        minSize={minSize}
        setMinSize={setMinSize}
        maxSize={maxSize}
        setMaxSize={setMaxSize}
        sizeSliderMax={sizeSliderMax}
      />
    </div>
  );
}

/** session.model_id is "<project>/<run>"; the Status row names the run. */
function runIdOf(modelId: string): string {
  return modelId.split("/").pop() ?? modelId;
}
