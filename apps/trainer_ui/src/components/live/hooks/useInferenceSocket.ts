// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useRef, useState } from "react";
import { API_BASE, API_ORIGIN, parseApiError } from "../../../api";
import type { InferenceResult } from "../types";
import { formatError, useI18n } from "../../../i18n";

/** The run each picture is inspected with. File Inspect names it on every
 *  request instead of holding a session, so it never takes Live Inspect's. */
export type FileInspectTarget = { projectId: string; runId: string };

export function useInferenceSocket(
  addResult: (result: InferenceResult) => void,
  target: FileInspectTarget | null,
  toast: (msg: string) => void,
  onBatchStart?: () => void,
) {
  const { t, lang } = useI18n();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [fileInferring, setFileInferring] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  // File inference (single or multiple) — shared by file input and drag-and-drop
  const inferFiles = useCallback(async (files: FileList | File[]) => {
    if (!files || files.length === 0 || !target) return;
    // Training holds the GPU; say so rather than queue behind it.
    try {
      const statusRes = await fetch(`${API_BASE}/train/global-status`);
      if (statusRes.ok && (await statusRes.json()).gpu_busy) {
        toast(t("live.toast.gpuBusy"));
        return;
      }
    } catch (err) { console.warn("FileInspection: GPU status check failed:", err); }
    setFileInferring(true);
    onBatchStart?.();
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      if (!file.type.startsWith("image/")) continue;
      const formData = new FormData();
      formData.append("file", file);
      formData.append("frame_id", file.name);
      formData.append("project_id", target.projectId);
      formData.append("run_id", target.runId);
      try {
        const imageUrl = URL.createObjectURL(file);
        const res = await fetch(`${API_ORIGIN}/v2/infer`, { method: "POST", body: formData });
        if (!res.ok) { URL.revokeObjectURL(imageUrl); throw await parseApiError(res); }
        const result: InferenceResult = await res.json();
        result.imageUrl = imageUrl;
        if (result.mask_png_b64) {
          const bin = atob(result.mask_png_b64);
          const buf = new Uint8Array(bin.length);
          for (let j = 0; j < bin.length; j++) buf[j] = bin.charCodeAt(j);
          result.maskUrl = URL.createObjectURL(new Blob([buf], { type: "image/png" }));
          delete result.mask_png_b64;
        }
        addResult(result);
      } catch (err) {
        console.error("Inference error:", err);
        toast(t("live.inferenceError").replace("{msg}", formatError(err, lang)));
      }
    }
    setFileInferring(false);
  }, [addResult, target, toast, t, lang, onBatchStart]);

  const handleFileInfer = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) inferFiles(Array.from(e.target.files));
    e.target.value = "";
  }, [inferFiles]);

  // Drag-and-drop support
  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (target && !fileInferring) setDragOver(true);
  }, [target, fileInferring]);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    if (!target || fileInferring) return;
    const files = e.dataTransfer.files;
    if (files.length > 0) inferFiles(files);
  }, [target, fileInferring, inferFiles]);

  return {
    fileInputRef,
    fileInferring,
    dragOver,
    inferFiles,
    handleFileInfer,
    handleDragOver,
    handleDragLeave,
    handleDrop,
  };
}
