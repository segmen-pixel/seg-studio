// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { API_ORIGIN, parseApiError } from "../api";
import { useI18n } from "../i18n";
import type { SessionConfig } from "./live/types";
import { useInferenceSocket, type FileInspectTarget } from "./live/hooks/useInferenceSocket";
import { useRegionFilters } from "./live/hooks/useRegionFilters";
import { useResultLog } from "./live/hooks/useResultLog";
import { useRunOptions } from "./live/hooks/useRunOptions";
import { FileList } from "./live/components/FileList";
import { FileViewer } from "./live/components/FileViewer";
import { InspectRightPanel, TrainConfigSection } from "./live/components/InspectPanels";

/** Saved pictures checked with a finished model: the list on the left, the chosen one large. */
export default function FileInspection({
  projectId: parentProjectId,
  projectName: parentProjectName,
  active,
  showToast,
}: {
  projectId: string;
  projectName?: string;
  active: boolean;
  showToast?: (msg: string) => void;
}) {
  const toast = showToast ?? (() => {});
  const { t } = useI18n();

  const picker = useRunOptions(parentProjectId, parentProjectName, active);
  const { effectiveProjectId, selectedRun } = picker;
  const log = useResultLog();
  const {
    minConfidence, setMinConfidence, minSize, setMinSize, maxSize, setMaxSize, pxToArea, filteredResults,
  } = useRegionFilters(log.results);

  // Display toggles, as in Live Inspect
  const [showDetail, setShowDetail] = useState(false);
  const [showRegionCount, setShowRegionCount] = useState(false);
  const [showArea, setShowArea] = useState(false);

  // The picture in the viewer: the one clicked, or the newest while none is.
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const shownIdx = selectedIdx ?? filteredResults.length - 1;
  const shown = filteredResults[shownIdx] ?? null;
  const [imageSize, setImageSize] = useState<[number, number] | null>(null);
  const sizeSliderMax = imageSize ? Math.ceil(Math.max(imageSize[0], imageSize[1]) / 100) : 10;

  // The settings the model runs a still image with, read without loading it.
  const [config, setConfig] = useState<SessionConfig | null>(null);
  useEffect(() => {
    setConfig(null);
    if (!active || !effectiveProjectId || !selectedRun) return;
    let cancelled = false;
    const qs = new URLSearchParams({ project_id: effectiveProjectId, run_id: selectedRun });
    fetch(`${API_ORIGIN}/v2/model/config?${qs}`)
      .then(async (r) => { if (!r.ok) throw await parseApiError(r); return r.json(); })
      .then((c: SessionConfig) => { if (!cancelled) setConfig(c); })
      .catch((err) => { console.warn("FileInspection: model config failed:", err); });
    return () => { cancelled = true; };
  }, [active, effectiveProjectId, selectedRun]);

  const target = useMemo<FileInspectTarget | null>(
    () => (effectiveProjectId && selectedRun ? { projectId: effectiveProjectId, runId: selectedRun } : null),
    [effectiveProjectId, selectedRun],
  );
  const followNewest = useCallback(() => setSelectedIdx(null), []);
  const files = useInferenceSocket(log.addResult, target, toast, followNewest);

  const clearResults = useCallback(() => {
    log.clearResults();
    setSelectedIdx(null);
    setImageSize(null);
  }, [log]);

  // ← → (and ↑ ↓) step through the pictures, as the lightbox does.
  useEffect(() => {
    if (!active || filteredResults.length === 0) return;
    const handler = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const last = filteredResults.length - 1;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIdx(Math.min(last, shownIdx + 1));
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIdx(Math.max(0, shownIdx - 1));
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [active, filteredResults.length, shownIdx]);

  const emptyHint = target
    ? t("file.viewerHint")
    : effectiveProjectId && picker.runs.length === 0 ? t("live.noCompletedModel") : t("file.chooseModelHint");

  return (
    <div
      className={`inspect-container inspect-container-scroll${files.dragOver ? " inspect-dragover" : ""}`}
      onDragOver={files.handleDragOver}
      onDragLeave={files.handleDragLeave}
      onDrop={files.handleDrop}
    >
      {/* Top bar: selectors | image load + display toggles, as Live Inspect's */}
      <div className="inspect-topbar">
        <div className="inspect-topbar-left">
          <select
            value={effectiveProjectId}
            onChange={(e) => picker.handleProjectChange(e.target.value)}
            disabled={files.fileInferring}
            style={{ flex: 1, minWidth: 0 }}
          >
            <option value="">{t("live.projectPlaceholder")}</option>
            {picker.allProjects.map((p) => (
              <option key={p.id} value={p.id}>{p.name}</option>
            ))}
          </select>
          <select
            value={selectedRun}
            onChange={(e) => picker.setSelectedRun(e.target.value)}
            disabled={files.fileInferring || !effectiveProjectId}
            style={{ flex: 1, minWidth: 0 }}
          >
            <option value="">{t("live.modelPlaceholder")}</option>
            {picker.runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>{r.label}</option>
            ))}
          </select>
        </div>

        <div className="inspect-topbar-center">
          <button
            className="inspect-mode-btn"
            onClick={() => files.fileInputRef.current?.click()}
            disabled={!target || files.fileInferring}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 19V5a2 2 0 00-2-2H5a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2zM8.5 13.5l2.5 3 3.5-4.5 4.5 6H5l3.5-5z"/></svg>
            {files.fileInferring ? t("live.inferring") : t("live.loadImages")}
          </button>
          <input
            ref={files.fileInputRef}
            type="file"
            accept="image/*"
            multiple
            style={{ display: "none" }}
            onChange={files.handleFileInfer}
          />

          <span className="bottom-separator" />

          <button
            className={`bottom-icon ${showDetail ? "active" : ""}`}
            onClick={() => setShowDetail((v) => !v)}
            title={t("live.detailToggle.title")}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8z"/><circle cx="12" cy="12" r="5"/></svg>
          </button>
          <button
            className={`bottom-icon ${showRegionCount ? "active" : ""}`}
            onClick={() => setShowRegionCount((v) => !v)}
            title={t("live.regionCount.title")}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 3h2v18H5zm6 6h2v12h-2zm6-3h2v15h-2z" fill="currentColor"/></svg>
          </button>
          <button
            className={`bottom-icon ${showArea ? "active" : ""}`}
            onClick={() => setShowArea((v) => !v)}
            title={t("live.detailAreaPx")}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3v18h18V3H3zm16 16H5V5h14v14z" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M8 8h8v8H8z" fill="currentColor" opacity=".3"/></svg>
          </button>
        </div>
      </div>

      <div className="inspect-preview-layout inspect-preview-layout-fill">
        <FileList
          results={filteredResults}
          selectedIdx={shown ? shownIdx : -1}
          onSelect={setSelectedIdx}
          onClear={clearResults}
        />

        <div className="inspect-file-center">
          <FileViewer
            result={shown}
            index={shownIdx}
            total={filteredResults.length}
            emptyHint={emptyHint}
            onImageSize={(w, h) => setImageSize([w, h])}
          />
          {showDetail && shown && (
            <div className="inspect-side-panel inspect-file-detail">
              <table className="inspect-detail-table">
                <thead>
                  <tr>
                    <th>{t("live.class")}</th>
                    <th>{t("live.detailAreaPx")}</th>
                    <th>{t("live.detailConfidence")}</th>
                    <th>BBox</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.regions.length > 0 ? shown.regions.map((reg, ri) => (
                    <tr key={ri}>
                      <td>{reg.class}</td>
                      <td>{reg.area_px.toLocaleString()}</td>
                      <td>{(reg.confidence * 100).toFixed(1)}%</td>
                      <td className="muted" style={{ fontSize: 11 }}>{reg.bbox.join(", ")}</td>
                    </tr>
                  )) : (
                    <tr><td colSpan={4} className="muted">{t("live.noDetection")}</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <InspectRightPanel
          header={
            <>
              <TrainConfigSection config={config} mode="file" />
              <div className="inspect-side-section">
                <div className="inspect-side-title">{t("file.imageInfo")}</div>
                <div className="inspect-side-row">
                  <span className="muted">{t("file.row.name")}</span>
                  <span className="inspect-side-value-clip" title={shown?.frame_id}>{shown?.frame_id ?? "—"}</span>
                </div>
                <div className="inspect-side-row">
                  <span className="muted">{t("live.row.resolution")}</span>
                  <span>{shown && imageSize ? `${imageSize[0]}×${imageSize[1]}` : "—"}</span>
                </div>
              </div>
            </>
          }
          result={shown}
          stats={log.stats}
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
    </div>
  );
}
