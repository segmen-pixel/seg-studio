// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useCallback, useEffect, useRef, useState } from "react";
import { useVisibleInterval } from "../../app/hooks/useVisibleInterval";
import { formatError, useI18n } from "../../i18n";
import { formatApiDateShort } from "../../time";
import {
  fetchReproState,
  startRepro,
  stopRepro,
  type ReproState,
  type ReproSummary,
} from "../../api/repro";

/** States in which the job's thread is at work. */
const ACTIVE = new Set(["planning", "waiting", "training", "counting"]);
/** While this run's evaluation runs. */
const POLL_MS = 5000;
/** While something that keeps the start button off can change elsewhere. */
const WATCH_MS = 15000;

function pct(part: number, whole: number): string {
  return whole > 0 ? `${((part / whole) * 100).toFixed(1)}%` : "—";
}

function duration(seconds: number, lang: string): string {
  const minutes = Math.max(1, Math.round(seconds / 60));
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (lang === "ja") return h > 0 ? `${h} 時間 ${m} 分` : `${m} 分`;
  return h > 0 ? `${h} h ${m} min` : `${m} min`;
}

type Props = {
  projectId: string | null;
  runId: string | null;
};

/**
 * Retrain a counting run's settings and show whether the judgments repeat.
 *
 * Totals and per-group numbers only.
 */
export default React.memo(function ReproSection({ projectId, runId }: Props) {
  const { t, lang } = useI18n();
  const [state, setState] = useState<ReproState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  // The job a stop was asked of, until it reads as no longer at work.
  const [stoppingJob, setStoppingJob] = useState<string | null>(null);
  // The run on screen. A reply for a run the user has since left is dropped.
  const shownKey = useRef("");
  const key = `${projectId ?? ""}/${runId ?? ""}`;
  shownKey.current = key;

  const load = useCallback(async () => {
    if (!projectId || !runId) return;
    const asked = `${projectId}/${runId}`;
    try {
      const next = await fetchReproState(projectId, runId);
      if (shownKey.current === asked) {
        setState(next);
        setError(null);
      }
    } catch (err) {
      if (shownKey.current === asked) setError(formatError(err, lang));
    }
  }, [projectId, runId, lang]);

  useEffect(() => {
    setState(null);
    setError(null);
    void load();
  }, [load]);

  const job = state?.job ?? null;
  const active = job != null && ACTIVE.has(job.status);
  const tooFew = state != null && state.labelled_photos < state.min_photos;
  // The tab stays mounted while hidden, so what keeps the start button off --
  // another evaluation, too few labelled photos, a failed read -- is read
  // again until it clears; with nothing to wait for, nothing is polled.
  const watching = state == null ? error != null : state.another_running || tooFew || error != null;
  useVisibleInterval(load, active ? POLL_MS : WATCH_MS, active || watching);

  useEffect(() => {
    if (stoppingJob && (!job || job.id !== stoppingJob || !active)) setStoppingJob(null);
  }, [stoppingJob, job, active]);

  const send = async (action: () => Promise<unknown>) => {
    setSending(true);
    try {
      await action();
    } catch (err) {
      setError(formatError(err, lang));
    } finally {
      // Read again either way: a refusal (another evaluation started
      // meanwhile) leaves the screen behind the server otherwise.
      await load();
      setSending(false);
    }
  };

  if (!projectId || !runId || !state) {
    return error ? <div className="section muted" style={{ fontSize: 11 }}>{error}</div> : null;
  }

  const canStart = !active && !state.another_running && !tooFew && !sending;
  const refused = job?.status === "failed" && job.error_code === "too_few_countable" && job.error_detail
    ? t("results.repro.refused.tooFewCountable")
      .replace("{countable}", String(job.error_detail.countable))
      .replace("{labelled}", String(job.error_detail.labelled))
      .replace("{min}", String(job.error_detail.min))
    : null;
  const stop = (jobId: string) => {
    if (!window.confirm(t("results.repro.confirmStop"))) return;
    setStoppingJob(jobId);
    void send(() => stopRepro(projectId, jobId));
  };
  const startAgain = () => {
    if (job) {
      const ask = job.status === "completed" ? "results.repro.confirmAgain" : "results.repro.confirmAgainPartial";
      if (!window.confirm(t(ask))) return;
    }
    void send(() => startRepro(projectId, runId));
  };
  const estimate = state.seconds_per_training
    ? t("results.repro.estimate")
      .replace("{time}", duration(state.seconds_per_training * state.trainings, lang))
      .replace("{trainings}", String(state.trainings))
    : null;

  let statusLine: string | null = null;
  if (job && active) {
    const n = String(Math.min(job.units_done + 1, job.units_total));
    const total = String(job.units_total);
    statusLine = t(`results.repro.status.${job.status}` as "results.repro.status.training")
      .replace("{n}", n)
      .replace("{total}", total);
    if (job.status === "training" && job.progress) {
      statusLine += ` · ${t("results.repro.epoch")
        .replace("{e}", String(job.progress.epoch))
        .replace("{total}", String(job.progress.total_epochs))}`;
    }
  }
  const progressText = (which: "results.repro.stopped" | "results.repro.interrupted") =>
    t(which).replace("{done}", String(job?.units_done ?? 0)).replace("{total}", String(job?.units_total ?? 0));

  const summary: ReproSummary | null = job?.summary && job.summary.photos > 0 ? job.summary : null;

  return (
    <div className="section" style={{ marginTop: 12 }} data-testid="repro-section">
      <div className="section-title">{t("results.repro.title")}</div>

      {!job && (
        <div className="muted" style={{ fontSize: 11 }}>
          {t("results.repro.intro")
            .replace("{trainings}", String(state.trainings))
            .replace("{folds}", String(state.folds))
            .replace("{repeats}", String(state.repeats))}
        </div>
      )}

      {statusLine && (
        <div style={{ fontSize: 12, marginTop: 6 }} data-testid="repro-status">
          {stoppingJob === job?.id ? t("results.repro.stopping") : statusLine}
        </div>
      )}
      {job?.status === "stopped" && (
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>{progressText("results.repro.stopped")}</div>
      )}
      {job?.status === "interrupted" && (
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>{progressText("results.repro.interrupted")}</div>
      )}
      {job?.status === "failed" && (
        <div style={{ fontSize: 11, marginTop: 6, color: "var(--danger)" }} data-testid="repro-failed">
          {refused ?? t("results.repro.failed").replace("{error}", job.error ?? "")}
        </div>
      )}

      {summary && (
        <>
          <div
            className="score-grid"
            // Two columns, not the four of the metrics above: the labels are sentences.
            style={{ marginTop: 6, gridTemplateColumns: "auto 1fr" }}
            data-testid="repro-summary"
          >
            <span className="score-label" title={t("results.repro.sameCount.tooltip")}>
              {t("results.repro.sameCount")}
            </span>
            <span className="score-val best">
              {summary.same_count} / {summary.photos} ({pct(summary.same_count, summary.photos)})
            </span>
            <span className="score-label" title={t("results.repro.foundBoth.tooltip")}>
              {t("results.repro.foundBoth")}
            </span>
            <span className="score-val best">
              {summary.found_both} / {summary.objects} ({pct(summary.found_both, summary.objects)})
            </span>
            <span className="score-label">{t("results.repro.foundOne")}</span>
            <span className="score-val">{summary.found_one}</span>
            <span className="score-label">{t("results.repro.foundNeither")}</span>
            <span className="score-val">{summary.found_neither}</span>
          </div>
          <div className="muted" style={{ fontSize: 10, marginTop: 4 }}>
            {summary.repeats.map((r, i) => (
              <div key={i}>
                {t("results.repro.exactRun")
                  .replace("{n}", String(i + 1))
                  .replace("{folds}", String(summary.groups_done))
                  .replace("{ok}", String(r.exact))
                  .replace("{photos}", String(summary.photos))}
              </div>
            ))}
            {summary.groups_done < summary.groups_total && (
              <div>
                {t("results.repro.partial")
                  .replace("{done}", String(summary.groups_done))
                  .replace("{total}", String(summary.groups_total))}
              </div>
            )}
            {summary.left_out > 0 && (
              <div>{t("results.repro.leftOut").replace("{n}", String(summary.left_out))}</div>
            )}
            {(summary.not_counted ?? 0) > 0 && (
              <div>{t("results.repro.notCounted").replace("{n}", String(summary.not_counted))}</div>
            )}
            {job?.status === "completed" && (
              <div>{t("results.repro.finishedAt").replace("{date}", formatApiDateShort(job.updated_at))}</div>
            )}
          </div>
        </>
      )}

      {!active && (job == null || job.status === "completed") && estimate && (
        <div className="muted" style={{ fontSize: 10, marginTop: 6 }}>{estimate}</div>
      )}
      {!active && tooFew && (
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
          {t("results.repro.tooFew")
            .replace("{min}", String(state.min_photos))
            .replace("{n}", String(state.labelled_photos))}
        </div>
      )}
      {!active && state.another_running && (
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>{t("results.repro.another")}</div>
      )}
      {error && <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>{error}</div>}

      <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
        {active && job && (
          <button
            className="ghost"
            style={{ fontSize: 11, flex: 1 }}
            disabled={sending || stoppingJob === job.id}
            onClick={() => stop(job.id)}
            title={t("results.repro.stop.desc")}
            data-desc={t("results.repro.stop.desc")}
            data-testid="repro-stop"
          >
            {t("results.repro.stop")}
          </button>
        )}
        {!active && job && !refused && (job.status === "stopped" || job.status === "interrupted" || job.status === "failed") && (
          <button
            className="primary"
            style={{ fontSize: 11, flex: 1 }}
            disabled={!canStart}
            onClick={() => send(() => startRepro(projectId, runId, job.id))}
            title={t("results.repro.resume.desc")}
            data-desc={t("results.repro.resume.desc")}
            data-testid="repro-resume"
          >
            {t("results.repro.resume")}
          </button>
        )}
        {!active && (
          <button
            className={job ? "ghost" : "primary"}
            style={{ fontSize: 11, flex: 1 }}
            disabled={!canStart}
            onClick={startAgain}
            title={t("results.repro.start.desc").replace("{trainings}", String(state.trainings))}
            data-desc={t("results.repro.start.desc").replace("{trainings}", String(state.trainings))}
            data-testid="repro-start"
          >
            {job ? t("results.repro.again") : t("results.repro.start")}
          </button>
        )}
      </div>
    </div>
  );
});
