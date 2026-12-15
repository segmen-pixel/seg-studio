// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useEffect, useLayoutEffect, useMemo, useState } from "react";
import type { SettingsValues } from "../../components/SettingsDialog";
import { DEFAULT_UI_SIZE, type UiSize } from "../../utils";

/**
 * Manages all user settings (persisted to localStorage).
 */
export function useSettings() {
  const [valRatio, setValRatio] = useState<number>(() => {
    const saved = localStorage.getItem("seg-val-ratio");
    return saved ? Number(saved) : 0.15;
  });
  const [testRatio, setTestRatio] = useState<number>(() => {
    const saved = localStorage.getItem("seg-test-ratio");
    return saved ? Number(saved) : 0.10;
  });
  const [showInspectTab, setShowInspectTab] = useState<boolean>(() => {
    const saved = localStorage.getItem("seg-show-inspect-tab");
    return saved !== "false";
  });
  const [previewStyle, setPreviewStyle] = useState<number>(() => {
    const saved = localStorage.getItem("seg_preview_style");
    return saved != null ? Number(saved) : 0;
  });
  const [descMode, setDescMode] = useState(false);
  const [exportFormat, setExportFormat] = useState<"coreml" | "onnx">(() => {
    const saved = localStorage.getItem("seg_export_format");
    return saved === "onnx" ? "onnx" : "coreml";
  });
  const [uiSize, setUiSize] = useState<UiSize>(() => {
    const saved = localStorage.getItem("seg-ui-size");
    return saved === "small" || saved === "medium" || saved === "large" ? saved : DEFAULT_UI_SIZE;
  });
  // Kept when chosen, not on every load: a stored default would hold a browser
  // at it after the default moves.
  const chooseUiSize = useCallback((value: UiSize) => {
    setUiSize(value);
    localStorage.setItem("seg-ui-size", value);
  }, []);

  // Persist to localStorage
  useEffect(() => { localStorage.setItem("seg-val-ratio", String(valRatio)); }, [valRatio]);
  useEffect(() => { localStorage.setItem("seg-test-ratio", String(testRatio)); }, [testRatio]);
  useEffect(() => { localStorage.setItem("seg-show-inspect-tab", String(showInspectTab)); }, [showInspectTab]);
  useEffect(() => { localStorage.setItem("seg_preview_style", String(previewStyle)); }, [previewStyle]);
  useEffect(() => { localStorage.setItem("seg_export_format", exportFormat); }, [exportFormat]);
  // Before paint, so the app is not drawn once at the size it had.
  useLayoutEffect(() => { document.documentElement.dataset.uiSize = uiSize; }, [uiSize]);

  const settingsValues: SettingsValues = useMemo(() => ({
    valRatio, testRatio, exportFormat,
    showInspectTab, previewStyle, uiSize,
  }), [valRatio, testRatio, exportFormat, showInspectTab, previewStyle, uiSize]);

  const handleSettingsChange = useCallback(<K extends keyof SettingsValues>(key: K, value: SettingsValues[K]) => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- heterogeneous setState map; K narrows each call site
    const setters: Partial<Record<keyof SettingsValues, (v: any) => void>> = {
      valRatio: setValRatio, testRatio: setTestRatio, exportFormat: setExportFormat,
      showInspectTab: setShowInspectTab, previewStyle: setPreviewStyle, uiSize: chooseUiSize,
    };
    setters[key]?.(value);
  }, [chooseUiSize]);

  return {
    valRatio, testRatio, exportFormat, showInspectTab, previewStyle,
    descMode, setDescMode, setPreviewStyle,
    settingsValues, handleSettingsChange,
  } as const;
}
