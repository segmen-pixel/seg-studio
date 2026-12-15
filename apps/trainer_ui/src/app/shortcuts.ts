// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import type { TranslationKey } from "../i18n";

/**
 * The label and results tabs' keys, as the list ? shows over the tab
 * (app/components/ShortcutList). Each row is what a handler does: the label tab's
 * in annotate/hooks/useKeyboard.ts, useViewport.ts and useDrawingEvents.ts, the
 * results tab's in results/Results.tsx, results/hooks/useInferenceEngine.ts and
 * useCanvasRendering.ts, and results/ImageListPanel.tsx. A key changed there is
 * changed here too, and in the user guide's tables.
 */
export type ShortcutScreen = "label" | "results";

export type Shortcut = {
  /**
   * The ways to do it, each keys joined by "+": "Mod" is Ctrl, or ⌘ on a Mac,
   * and a name in braces is a mouse or trackpad gesture (shortcuts.gesture.*).
   */
  keys: string[];
  action: TranslationKey;
};

export type ShortcutGroup = { title: TranslationKey; items: Shortcut[] };

const VIEW: Shortcut[] = [
  { keys: ["F"], action: "shortcuts.fit" },
  { keys: ["+", "-"], action: "shortcuts.zoom" },
  { keys: ["Shift+O"], action: "shortcuts.opacity" },
  { keys: ["Shift+B"], action: "shortcuts.brightness" },
];

const POINTER: Shortcut[] = [
  { keys: ["{wheel}"], action: "shortcuts.zoomWheel" },
  { keys: ["{pinch}"], action: "shortcuts.zoomPinch" },
  { keys: ["{twoFingers}"], action: "shortcuts.panFingers" },
];

export const SHORTCUTS: Record<ShortcutScreen, ShortcutGroup[]> = {
  label: [
    {
      title: "shortcuts.group.tools",
      items: [
        { keys: ["B"], action: "shortcuts.label.brush" },
        { keys: ["R"], action: "shortcuts.label.rect" },
        { keys: ["E"], action: "shortcuts.label.eraser" },
        { keys: ["G"], action: "shortcuts.label.bucket" },
        { keys: ["V"], action: "shortcuts.label.move" },
        { keys: ["S"], action: "shortcuts.label.sam" },
        { keys: ["X"], action: "shortcuts.label.samBox" },
        { keys: ["M"], action: "shortcuts.label.measure" },
        { keys: ["D"], action: "shortcuts.label.spot" },
        { keys: ["C"], action: "shortcuts.label.crack" },
        { keys: ["Enter"], action: "shortcuts.label.confirm" },
        { keys: ["Esc"], action: "shortcuts.label.cancel" },
        { keys: ["I"], action: "shortcuts.label.samInvert" },
      ],
    },
    {
      title: "shortcuts.group.paint",
      items: [
        { keys: ["[", "]"], action: "shortcuts.label.brushStep" },
        { keys: ["Ctrl+{wheel}"], action: "shortcuts.label.brushWheel" },
        { keys: ["1-9"], action: "shortcuts.label.class" },
      ],
    },
    {
      title: "shortcuts.group.edit",
      items: [
        { keys: ["Mod+Z"], action: "shortcuts.label.undo" },
        { keys: ["Mod+Y"], action: "shortcuts.label.redo" },
        { keys: ["Mod+S"], action: "shortcuts.label.save" },
        { keys: ["Delete", "Backspace"], action: "shortcuts.label.clear" },
        { keys: ["Shift+C"], action: "shortcuts.label.markClean" },
      ],
    },
    {
      title: "shortcuts.group.view",
      items: [
        ...VIEW,
        { keys: ["O"], action: "shortcuts.label.overlay" },
        { keys: ["L"], action: "shortcuts.label.labels" },
        { keys: ["I"], action: "shortcuts.label.picture" },
        { keys: ["Shift+A"], action: "shortcuts.label.assist" },
      ],
    },
    {
      title: "shortcuts.group.images",
      items: [
        { keys: ["↑", "↓"], action: "shortcuts.prevNext" },
        { keys: ["Shift+↑", "Shift+↓"], action: "shortcuts.label.extend" },
      ],
    },
    {
      title: "shortcuts.group.pointer",
      items: [...POINTER, { keys: ["{middleDrag}", "Space+{drag}", "Ctrl+{drag}"], action: "shortcuts.pan" }],
    },
  ],
  results: [
    {
      title: "shortcuts.group.overlays",
      items: [
        { keys: ["P"], action: "shortcuts.results.prediction" },
        { keys: ["T"], action: "shortcuts.results.pattern" },
        { keys: ["O"], action: "shortcuts.results.annotation" },
        { keys: ["L"], action: "shortcuts.results.labels" },
        { keys: ["C"], action: "shortcuts.results.confidence" },
        { keys: ["H"], action: "shortcuts.results.classHeatmap" },
        { keys: ["E"], action: "shortcuts.results.errorMap" },
        { keys: ["D"], action: "shortcuts.results.detection" },
        { keys: ["N"], action: "shortcuts.results.count" },
        { keys: ["A"], action: "shortcuts.results.area" },
        { keys: ["1-9"], action: "shortcuts.results.class" },
      ],
    },
    { title: "shortcuts.group.view", items: VIEW },
    {
      title: "shortcuts.group.images",
      items: [
        { keys: ["↑", "↓"], action: "shortcuts.prevNext" },
        { keys: ["Space"], action: "shortcuts.results.tick" },
      ],
    },
    {
      title: "shortcuts.group.pointer",
      items: [...POINTER, { keys: ["{drag}", "{middleDrag}"], action: "shortcuts.pan" }],
    },
  ],
};
