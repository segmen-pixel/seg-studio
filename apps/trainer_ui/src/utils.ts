// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * Shared types and utility functions used across tabs.
 */

export type TrainRunItem = {
  run_id: string;
  status: string;
  model_name?: string | null;
  has_model?: boolean;
  best_f1?: number | null;
  best_miou?: number | null;
  queue_position?: number | null;
  optimized_from?: string | null;
  fp16?: boolean;
  active_class_ids?: number[] | null;
  inference_threshold?: number | null;
  /** The rule inference_threshold decides under: "fg_prob" when a threshold
   *  below the run's own is another mask, absent or "argmax_cut" when it is not. */
  threshold_rule?: string | null;
  inference_min_area?: number | null;
  training_mode?: string | null;
  fold_index?: number | null;
  total_folds?: number | null;
  cv_group_id?: string | null;
  iter_index?: number | null;
  iter_max_iters?: number | null;
  iter_group_id?: string | null;
  created_at?: string;
  started_at?: string | null;
  updated_at?: string;
};

export const DEFAULT_OUTPUT_STRIDE = 2;
export const VALID_OUTPUT_STRIDES = [1, 2, 4] as const;

/** Snap a dimension value up to the nearest multiple of stride (min 64). */
export function snapToStride(value: number, stride: number): number {
  const base = Math.max(64, Math.round(value));
  const s = Math.max(1, stride);
  const rem = base % s;
  return rem === 0 ? base : base + (s - rem);
}

/** Pick the best default run ID: prefer running, then first in list. */
export function pickDefaultRunId(items: TrainRunItem[]): string | null {
  const running = items.find((item) => item.status === "running");
  if (running) return running.run_id;
  return items.length > 0 ? items[0]?.run_id ?? null : null;
}

/** The overlay opacities (0-255) that the results tab's opacity button and
 *  Shift+O on either image window step through: 140, 220, 80, then 140 again.
 *  80 itself goes to 140; at ">= 80" it went back to 220, and the button
 *  stepped between 220 and 80 for good after its first press. */
export function nextOverlayAlpha(alpha: number): number {
  return alpha >= 180 ? 80 : alpha > 80 ? 220 : 140;
}

/** What the brightness button and Shift+B raise the picture to. Pressed again,
 *  either puts it back to 100%. */
export const BRIGHTNESS_BOOST = 120;

/** Display size (Settings) as the zoom the app is drawn at. base.css holds the
 *  same numbers and their reciprocals. */
export const UI_SIZES = { small: 0.72, medium: 0.85, large: 1 } as const;
export type UiSize = keyof typeof UI_SIZES;
/** Where nobody has chosen. Large is the size the app had before there was a choice. */
export const DEFAULT_UI_SIZE: UiSize = "medium";

/** The zoom the app is drawn at. Whatever places itself by screen coordinates
 *  inside the app -- a menu at the pointer, a pane dragged to it, an overlay
 *  over a measured element -- divides them by this. Inside an image viewport,
 *  drawn back at 1, nothing needs it. */
export function uiZoom(): number {
  return UI_SIZES[document.documentElement.dataset.uiSize as UiSize] ?? UI_SIZES[DEFAULT_UI_SIZE];
}

// ── Trackpad ──
// A pinch reaches the page as a wheel event with ctrlKey set while the Control
// key is not down (Chrome, Edge and Firefox); Ctrl and the mouse wheel have the
// key down. Watching the key itself tells the two apart.
let controlDown = false;
let controlWatched = false;

/** Start watching the Control key, once; the viewports call it as they mount. */
export function watchControlKey(): void {
  if (controlWatched) return;
  controlWatched = true;
  const onKey = (event: KeyboardEvent) => {
    if (event.key === "Control") controlDown = event.type === "keydown";
  };
  window.addEventListener("keydown", onKey, true);
  window.addEventListener("keyup", onKey, true);
  window.addEventListener("blur", () => { controlDown = false; });
}

/** True for a trackpad pinch: ctrlKey in the event, the key itself not down. */
export function isPinch(event: WheelEvent): boolean {
  return event.ctrlKey && !controlDown;
}

/** The zoom of one pinch event. A pinch sends many small deltas, in pixels of
 *  finger travel, and 1% a pixel keeps the image under the fingers. */
export function pinchFactor(event: WheelEvent): number {
  return Math.exp(-event.deltaY * 0.01);
}

/** True for two fingers on a trackpad in Chrome and Edge. Their deltas are
 *  whole pixels and the old wheelDelta is -3 times them, give or take 1 from
 *  rounding. A mouse wheel's deltas are fractional (on macOS a notch is
 *  4.0002 px, then accelerated steps such as 51.68 and 230.3, with wheelDelta
 *  in 120s). Without wheelDelta (Firefox) the wheel keeps zooming. A pinch
 *  carries ctrlKey and is never this. */
export function isTrackpadScroll(event: WheelEvent): boolean {
  const legacy = event as WheelEvent & { wheelDeltaX?: unknown; wheelDeltaY?: unknown };
  const wx = legacy.wheelDeltaX;
  const wy = legacy.wheelDeltaY;
  if (event.ctrlKey || event.deltaMode !== 0 || typeof wx !== "number" || typeof wy !== "number") return false;
  const { deltaX: dx, deltaY: dy } = event;
  if (dx === 0 && dy === 0) return false;
  const whole = (v: number) => Math.abs(v - Math.round(v)) <= 1e-3;
  return whole(dx) && whole(dy) && Math.abs(wx + 3 * dx) <= 1 && Math.abs(wy + 3 * dy) <= 1;
}
