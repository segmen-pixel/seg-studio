// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, API_ORIGIN, parseApiError } from "../../../api";
import { formatError, useI18n } from "../../../i18n";
import type { SessionInfo, CameraState } from "../types";
import { useResultLog } from "./useResultLog";
import { useRunOptions } from "./useRunOptions";

export function useLiveState(
  parentProjectId: string,
  parentProjectName: string | undefined,
  active: boolean,
  targetRunId: string | undefined,
  toast: (msg: string) => void,
) {
  const { t, lang } = useI18n();
  const {
    allProjects, effectiveProjectId, runs, selectedRun, setSelectedRun, handleProjectChange, selectedProjectName,
  } = useRunOptions(parentProjectId, parentProjectName, active);
  const { results, stats, addResult, clearResults } = useResultLog();
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [connecting, setConnecting] = useState(false);
  const [switchHint, setSwitchHint] = useState<string | null>(null);

  // On mount: clean up orphan backend camera/session (e.g. after page reload)
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch(`${API_ORIGIN}/v2/camera/status`);
        if (res.ok) {
          const { state } = await res.json();
          if (state !== "IDLE") {
            console.warn("LiveInspection: cleaning up orphan camera (state=%s)", state);
            await fetch(`${API_ORIGIN}/v2/camera/stop`, { method: "POST" });
          }
        }
      } catch { /* ignore */ }
      try {
        const res = await fetch(`${API_ORIGIN}/v2/session/status`);
        if (res.ok) {
          const data = await res.json();
          if (data.active_session || data.loaded) {
            console.warn("LiveInspection: cleaning up orphan session");
            await fetch(`${API_ORIGIN}/v2/session/stop`, { method: "POST" });
          }
        }
      } catch { /* ignore */ }
    })();
  }, []);

  // Auto-select run when navigating from Results tab
  const appliedTargetRef = useRef<string>("");
  useEffect(() => {
    if (!targetRunId || targetRunId === appliedTargetRef.current || runs.length === 0) return;
    const match = runs.find((r) => r.run_id === targetRunId);
    if (!match) return;
    if (session) {
      if (selectedRun !== targetRunId) {
        const targetLabel = match.label;
        setSwitchHint(t("live.switchHint").replace("{label}", targetLabel));
      }
    } else {
      appliedTargetRef.current = targetRunId;
      setSelectedRun(targetRunId);
      setSwitchHint(null);
    }
  }, [targetRunId, runs, session, selectedRun, setSelectedRun, t]);

  // Start session (with GPU busy check)
  const startSession = useCallback(async (cameraState: CameraState, setCameraState: (s: CameraState) => void) => {
    if (!selectedRun) return;
    // Check if GPU is busy with training
    try {
      const statusRes = await fetch(`${API_BASE}/train/global-status`);
      if (statusRes.ok) {
        const status = await statusRes.json();
        if (status.gpu_busy) {
          toast(t("live.toast.gpuBusy"));
          return;
        }
      }
    } catch (err) { console.warn("LiveInspection: GPU status check failed:", err); }
    setConnecting(true);
    try {
      const res = await fetch(`${API_ORIGIN}/v2/session/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id: effectiveProjectId, run_id: selectedRun }),
      });
      if (!res.ok) throw await parseApiError(res);
      const info: SessionInfo = await res.json();
      setSession(info);
      clearResults();
      toast(t("live.toast.sessionStarted").replace("{device}", String(info.device)).replace("{ms}", String(Math.round(info.warmup_ms))));

      // If camera is running, attach inference
      if (cameraState === "PREVIEW") {
        try {
          await fetch(`${API_ORIGIN}/v2/camera/attach`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ project_id: effectiveProjectId, run_id: selectedRun }),
          });
          setCameraState("INSPECT");
        } catch (e) {
          console.error("Camera attach failed:", e);
          toast(t("live.toast.cameraAttachFailed").replace("{msg}", (e as Error).message));
        }
      }
    } catch (e) {
      console.error("Session start failed:", e);
      toast(t("live.toast.sessionStartFailed").replace("{msg}", formatError(e, lang)));
    } finally {
      setConnecting(false);
    }
  }, [effectiveProjectId, selectedRun, toast, t, lang, clearResults]);

  // Stop session
  const stopSession = useCallback(async (
    cameraState: CameraState,
    setCameraState: (s: CameraState) => void,
  ) => {
    // Detach inference from camera if attached
    if (cameraState === "INSPECT") {
      try {
        await fetch(`${API_ORIGIN}/v2/camera/detach`, { method: "POST" });
        setCameraState("PREVIEW");
      } catch (err) { console.warn("LiveInspection: camera detach failed:", err); }
    }

    try {
      await fetch(`${API_ORIGIN}/v2/session/stop`, { method: "POST" });
    } catch (err) { console.warn("LiveInspection: session stop failed:", err); }
    setSession(null);
    setSwitchHint(null);
    if (targetRunId && targetRunId !== appliedTargetRef.current) {
      appliedTargetRef.current = targetRunId;
      setSelectedRun(targetRunId);
    }
  }, [targetRunId, setSelectedRun]);

  return {
    allProjects,
    effectiveProjectId,
    runs,
    selectedRun,
    setSelectedRun,
    session,
    connecting,
    results,
    stats,
    switchHint,
    selectedProjectName,
    startSession,
    stopSession,
    handleProjectChange,
    addResult,
    clearResults,
  };
}
