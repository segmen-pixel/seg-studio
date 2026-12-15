// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useEffect, useRef } from "react";
import { useI18n } from "../../../i18n";
import { drawRegions } from "../regionDrawing";
import type { InferenceResult } from "../types";

type FileViewerProps = {
  /** The picture shown, with the regions the sliders kept; null before any is loaded. */
  result: InferenceResult | null;
  index: number;
  total: number;
  /** What to do next, shown while there is no picture. */
  emptyHint: string;
  onImageSize: (w: number, h: number) => void;
};

/** File Inspect's centre: the chosen picture large, its mask and its boxes over it. */
export function FileViewer({ result, index, total, emptyHint, onImageSize }: FileViewerProps) {
  const { t } = useI18n();
  const imgRef = useRef<HTMLImageElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);

  // Redraw when the picture or the regions the sliders kept change.
  const redraw = () => {
    const img = imgRef.current;
    const overlay = overlayRef.current;
    if (!img || !overlay || !result || img.naturalWidth === 0) return;
    overlay.width = img.naturalWidth;
    overlay.height = img.naturalHeight;
    drawRegions(overlay, result.regions);
  };
  useEffect(redraw);

  if (!result?.imageUrl) {
    return (
      <div className="inspect-preview inspect-preview-file">
        <div className="inspect-preview-idle">{emptyHint}</div>
      </div>
    );
  }

  return (
    <div className="inspect-preview inspect-preview-file">
      <img
        ref={imgRef}
        src={result.imageUrl}
        alt={result.frame_id}
        className="inspect-file-image"
        onLoad={(e) => {
          onImageSize(e.currentTarget.naturalWidth, e.currentTarget.naturalHeight);
          redraw();
        }}
      />
      {result.maskUrl && <img src={result.maskUrl} className="inspect-preview-mask" alt="" />}
      <canvas ref={overlayRef} className="inspect-preview-mask" style={{ pointerEvents: "none" }} />
      <div className="inspect-preview-badge">
        <span className={`inspect-badge ${result.judgement === "NG" ? "inspect-badge-ng" : "inspect-badge-ok"}`}>
          {result.judgement}
        </span>
      </div>
      <div className="inspect-preview-caption">
        <span>{result.frame_id}</span>
        <span>{index + 1} / {total}</span>
        <span>{t("live.lightboxNavHint")}</span>
      </div>
    </div>
  );
}
