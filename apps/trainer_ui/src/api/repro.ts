// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { API_BASE, parseApiError } from "./shared";

/** How the retrained models agreed, over the groups finished so far. */
export type ReproGroup = {
  fold: number;
  photos: number;
  same_count: number;
  objects: number;
  found_both: number;
  found_one: number;
  found_neither: number;
  thresholds: (number | null)[];
};

export type ReproSummary = {
  photos: number;
  same_count: number;
  objects: number;
  found_both: number;
  found_one: number;
  found_neither: number;
  /** Per repeat: photos whose count equals the labels, labelled objects found. */
  repeats: { exact: number; found: number }[];
  groups: ReproGroup[];
  groups_done: number;
  groups_total: number;
  /** Labelled photos the app cannot count object by object, left out. */
  left_out: number;
  /** Held-out photos a model could not count (no image, or an error on it). */
  not_counted?: number;
};

export type ReproStatus =
  | "planning" | "waiting" | "training" | "counting"
  | "completed" | "stopped" | "interrupted" | "failed";

export type ReproJob = {
  id: string;
  source_run: string;
  created_at: string;
  updated_at: string;
  status: ReproStatus;
  units_total: number;
  units_done: number;
  current: { unit: string; fold: number; repeat: number } | null;
  error: string | null;
  /** Set when the project could not be evaluated at all: resuming would refuse again. */
  error_code?: "too_few_countable" | null;
  error_detail?: { countable: number; labelled: number; min: number } | null;
  summary: ReproSummary | null;
  progress: { epoch: number; total_epochs: number } | null;
};

export type ReproState = {
  job: ReproJob | null;
  trainings: number;
  folds: number;
  repeats: number;
  /** How long the run itself took to train; null when not known. */
  seconds_per_training: number | null;
  labelled_photos: number;
  min_photos: number;
  /** An evaluation, of this project or another, holds the job slot. */
  another_running: boolean;
};

const runBase = (projectId: string, runId: string) =>
  `${API_BASE}/projects/${projectId}/train/runs/${runId}/repro`;

export async function fetchReproState(projectId: string, runId: string): Promise<ReproState> {
  const res = await fetch(runBase(projectId, runId));
  if (!res.ok) throw await parseApiError(res);
  return res.json();
}

/** Start an evaluation of the run, or with `resume`, carry one on. */
export async function startRepro(projectId: string, runId: string, resume?: string): Promise<ReproJob> {
  const query = resume ? `?resume=${encodeURIComponent(resume)}` : "";
  const res = await fetch(`${runBase(projectId, runId)}${query}`, { method: "POST" });
  if (!res.ok) throw await parseApiError(res);
  return res.json();
}

export async function stopRepro(projectId: string, jobId: string): Promise<ReproJob> {
  const res = await fetch(`${API_BASE}/projects/${projectId}/repro/${jobId}/stop`, { method: "POST" });
  if (!res.ok) throw await parseApiError(res);
  return res.json();
}
