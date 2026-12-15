// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE } from "../../../api";
import { parseApiDate } from "../../../time";
import type { ProjectOption, RunOption } from "../types";

/** The project and finished-model pickers Live Inspect and File Inspect share. */
export function useRunOptions(
  parentProjectId: string,
  parentProjectName: string | undefined,
  active: boolean,
) {
  const [allProjects, setAllProjects] = useState<ProjectOption[]>([]);
  const [localProjectId, setLocalProjectId] = useState(parentProjectId);
  const [runs, setRuns] = useState<RunOption[]>([]);
  const [selectedRun, setSelectedRun] = useState("");

  // Effective project ID: local selection overrides parent
  const effectiveProjectId = localProjectId || parentProjectId;

  // Sync parent project selection when it changes (only if no local override)
  useEffect(() => {
    if (parentProjectId && !localProjectId) {
      setLocalProjectId(parentProjectId);
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps -- one-way sync on parent change; the local override is deliberately not a trigger
  }, [parentProjectId]);

  // Fetch all projects for dropdown
  useEffect(() => {
    if (!active) return;
    fetch(`${API_BASE}/projects`)
      .then((r) => r.json())
      .then((data: Array<{ id: string; name: string }>) => {
        setAllProjects(data.map((p) => ({ id: p.id, name: p.name })));
      })
      .catch((err) => { console.warn("LiveInspection: fetch projects failed:", err); });
  }, [active]);

  // The project the list was fetched for: coming back to the tab fetches it
  // again, but only another project clears what was chosen.
  const listedFor = useRef<string | null>(null);

  // Fetch runs on project change, and again on coming back to the tab
  useEffect(() => {
    if (!effectiveProjectId || !active) return;
    if (listedFor.current !== effectiveProjectId) {
      listedFor.current = effectiveProjectId;
      setRuns([]);
      setSelectedRun("");
    }
    fetch(`${API_BASE}/projects/${effectiveProjectId}/train/runs`)
      .then((r) => r.json())
      .then((data: Array<{ run_id: string; status?: string; model_name?: string; name?: string; best_f1?: number | null; best_miou?: number | null; created_at: string }>) => {
        const completed = data
          .filter((r) => r.status === "completed")
          .map((r) => {
            const name = r.model_name || r.name || r.run_id.slice(0, 8);
            const f1 = r.best_f1 != null ? `F1=${(r.best_f1 as number).toFixed(3)}` : "";
            const created = parseApiDate(r.created_at);
            const date = created ? created.toLocaleDateString("ja-JP", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
            const parts = [name, f1, date].filter(Boolean);
            return {
              run_id: r.run_id,
              label: parts.join(" | "),
              model_name: r.model_name,
              best_f1: r.best_f1,
              best_miou: r.best_miou,
              created_at: r.created_at,
            };
          });
        setRuns(completed);
        // Keep the model chosen here while it is still in the list; the newest otherwise.
        setSelectedRun((prev) => (completed.some((r) => r.run_id === prev) ? prev : completed[0]?.run_id ?? ""));
      })
      .catch((err) => { console.warn("LiveInspection: fetch runs failed:", err); });
  }, [effectiveProjectId, active]);

  const handleProjectChange = useCallback((projectId: string) => {
    setLocalProjectId(projectId);
    setRuns([]);
    setSelectedRun("");
  }, []);

  const selectedProjectName = allProjects.find((p) => p.id === effectiveProjectId)?.name ?? parentProjectName;

  return {
    allProjects,
    effectiveProjectId,
    runs,
    selectedRun,
    setSelectedRun,
    handleProjectChange,
    selectedProjectName,
  };
}
