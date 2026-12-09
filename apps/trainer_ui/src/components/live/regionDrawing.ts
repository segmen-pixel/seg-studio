// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import type { Region } from "./types";

/** Match backend _PALETTE for consistent class colors */
const CLASS_COLORS = [
  "rgba(0,0,0,0)",        // 0: background
  "rgba(255,60,60,0.85)",  // 1: red
  "rgba(60,120,255,0.85)", // 2: blue
  "rgba(60,220,60,0.85)",  // 3: green
  "rgba(255,180,0,0.85)",  // 4: orange
  "rgba(213,94,0,0.85)",   // 5: vermilion
  "rgba(0,220,220,0.85)",  // 6: cyan
  "rgba(255,255,60,0.85)", // 7: yellow
  "rgba(255,100,180,0.85)",// 8: pink
];

/** Each region's box and "class NN%" label, on a canvas the size of the picture they were found in. */
export function drawRegions(canvas: HTMLCanvasElement, regions: Region[]): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const reg of regions) {
    const [bx, by, bw, bh] = reg.bbox;
    const color = CLASS_COLORS[reg.class_id % CLASS_COLORS.length] ?? "rgba(255,60,60,0.85)";

    // BBox
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, Math.round(canvas.width / 400));
    ctx.strokeRect(bx, by, bw, bh);

    // Label
    const fontSize = Math.max(11, Math.round(canvas.width / 60));
    ctx.font = `bold ${fontSize}px sans-serif`;
    const label = `${reg.class} ${(reg.confidence * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width;
    const labelY = by > fontSize + 6 ? by - 4 : by + bh + fontSize + 2;
    const bgY = labelY - fontSize;
    ctx.fillStyle = color;
    ctx.fillRect(bx, bgY - 2, tw + 8, fontSize + 6);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, bx + 4, labelY);
  }
}

/** A calibrated threshold as the training log writes it (0.885); "—" when the run has none. */
export function formatThreshold(v: number | null | undefined): string {
  return v == null ? "—" : String(Number(v.toFixed(3)));
}
