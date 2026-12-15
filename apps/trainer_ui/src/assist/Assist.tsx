// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useCallback, useEffect, useId, useRef, useState } from "react";

import {
  AGENT_DRIVERS,
  type AgentConnection,
  type AgentDriver,
  type AgentRunEvent,
  type AgentRunState,
  type AgentTeachers,
  clearAgentThread,
  fetchAgentModels,
  fetchAgentThread,
  pauseAgentRun,
  replyToAgentRun,
  saveAgentConnection,
  startAgentRun,
  stopAgentRun,
} from "../api/agent";
import { isImeEnter } from "../components/imeEnter";
import { type TranslationKey, useI18n } from "../i18n";
import SendNotice from "./SendNotice";

type Props = {
  projectId: string | null;
  active: boolean;
  lang: string;
  /** Told what the run is doing, for the dock's bar, which says it while the panel is folded. */
  onStatus?: (status: AssistStatus) => void;
};

/** What a run is doing, as the dock's bar says it. */
export type AssistStatus = { running: boolean; paused: boolean; waiting: boolean; turns: number };

/**
 * Labelling with a vision model, in the product rather than beside it.
 *
 * The loop runs on the server -- a browser cannot spawn the bridge -- so this
 * is a conversation and four buttons. The tab chooses two names, the kind of
 * model server on the server's machine and the model. It shows an address and
 * cannot set one, because an address from the browser would make the server
 * fetch whatever it named.
 */
/**
 * Which side of the conversation an event belongs on.
 *
 * Speech goes left and right the way a chat does -- the model's on the left,
 * the person's on the right. Everything else is the machinery of the run: tool
 * calls, the pictures it was shown, the notes about trimming and pausing. Those
 * are not anybody's speech, and putting them on a side reads as though they
 * were said; they run down the middle, small.
 */
function sideOf(type: string): "mine" | "theirs" | "note" {
  if (type === "you") return "mine";
  if (type === "say" || type === "final" || type === "question") return "theirs";
  // The rehearsal is the model's own dry run against an image somebody already
  // labelled -- its answer to "am I about to get this right", which is the
  // thing worth reading before it labels the rest. It belongs with its words.
  if (type === "rehearsal") return "theirs";
  // A step's answer is the model saying what it understands, which is speech.
  if (type === "step") return "theirs";
  return "note";
}

/**
 * Who walks the parts, remembered for this viewer across projects: it is a way
 * of working with the model, not a fact about one project. The browser may
 * refuse storage (a private window, blocked site data); the choice then lasts
 * as long as the tab.
 */
const DRIVER_KEY = "seg.assist.driver";

/**
 * The names people know the model servers by. The keys are the kinds the
 * server offers; a kind it adds later is shown under its own key.
 */
const SERVER_NAMES: Record<string, string> = {
  ollama: "Ollama",
  lmstudio: "LM Studio",
  vllm: "vLLM",
  mlx: "MLX",
  llamacpp: "llama.cpp",
  openai: "OpenAI",
};

function rememberedDriver(): AgentDriver {
  try {
    const got = localStorage.getItem(DRIVER_KEY);
    return AGENT_DRIVERS.find((d) => d === got) ?? "harness";
  } catch {
    return "harness";
  }
}


type Translate = ReturnType<typeof useI18n>["t"];

/**
 * The words for each way of failing to reach the model server, by the code
 * the server names it with (backends.failure_kind; "empty" is a server that
 * answered and holds no model): what happened, then what to do.
 */
const PROBLEM_WORDS: Record<string, [TranslationKey, TranslationKey]> = {
  refused: ["assist.problem.refused", "assist.problem.refusedTodo"],
  timeout: ["assist.problem.timeout", "assist.problem.timeoutTodo"],
  unreachable: ["assist.problem.unreachable", "assist.problem.unreachableTodo"],
  dropped: ["assist.problem.dropped", "assist.problem.droppedTodo"],
  denied: ["assist.problem.denied", "assist.problem.deniedTodo"],
  not_found: ["assist.problem.notFound", "assist.problem.notFoundTodo"],
  http: ["assist.problem.http", "assist.problem.httpTodo"],
  bad_reply: ["assist.problem.badReply", "assist.problem.badReplyTodo"],
  empty: ["assist.problem.empty", "assist.problem.emptyTodo"],
};

/**
 * A failure to reach the model server, in the screen's words. Null for a
 * code it has no words for: the server's own text is then what there is.
 */
function problemWords(t: Translate, code: string | undefined, backend: string,
                      status?: number | null): { what: string; todo: string } | null {
  const keys = code ? PROBLEM_WORDS[code] : undefined;
  if (!keys) return null;
  const server = SERVER_NAMES[backend] ?? (backend || t("assist.server"));
  const fill = (s: string) =>
    s.split("{server}").join(server).split("{status}").join(String(status ?? ""));
  // An Ollama with nothing pulled is the usual first try: say the command.
  const todo = code === "empty" && backend === "ollama"
    ? "assist.problem.emptyTodoOllama" : keys[1];
  return { what: fill(t(keys[0])), todo: fill(t(todo)) };
}

/**
 * Something went wrong: what, marked with a triangle as well as the colour,
 * then what to do and where. The server's own text stays on it as a
 * tooltip, and is shown in full when there are no words for it here.
 */
function ProblemBox({ what, todo, place, setting, detail, showDetail, retry, onRetry }: {
  what: string; todo?: string; place?: string; setting?: string; detail?: string;
  showDetail?: boolean; retry?: string; onRetry?: () => void;
}) {
  return (
    <div className="assist-problem" title={detail || undefined}>
      <p className="assist-problem-what"><span aria-hidden="true">{"\u25B2 "}</span>{what}</p>
      {todo ? <p>{todo}</p> : null}
      {place ? <p className="muted assist-problem-place">{place}</p> : null}
      {setting ? <p className="muted">{setting}</p> : null}
      {showDetail && detail ? <p className="muted assist-problem-detail">{detail}</p> : null}
      {onRetry && retry ? (
        <button type="button" className="ghost" onClick={onRetry}>{retry}</button>
      ) : null}
    </div>
  );
}

/**
 * The servers and models this browser has been told about (SendNotice): the
 * notice is said once for each. Another kind of server, an address set on the
 * machine, or another model is told about again -- what leaves the machine is
 * the model's to decide as well as the address's. With storage refused, it is
 * said before every run.
 */
const NOTICE_KEY = "seg.assist.noticeSeen";
/** A bound on the list, not a number anybody reaches. */
const NOTICE_KEEP = 50;

/** Where a run goes: the server, its address and the model. Unknown while the state is. */
function destinationOf(conn: AgentConnection | null | undefined, model: string): string | null {
  return conn ? `${conn.backend} ${conn.base_url} ${model || conn.model}` : null;
}

function toldAbout(): string[] {
  try {
    const got: unknown = JSON.parse(localStorage.getItem(NOTICE_KEY) ?? "[]");
    return Array.isArray(got) ? got.filter((d): d is string => typeof d === "string") : [];
  } catch {
    return [];
  }
}

function rememberTold(dest: string | null): void {
  if (!dest) return;
  try {
    const kept = toldAbout().filter((d) => d !== dest);
    localStorage.setItem(NOTICE_KEY, JSON.stringify([...kept, dest].slice(-NOTICE_KEEP)));
  } catch {
    // not stored: the notice is said again next time
  }
}

export default function Assist({ projectId, active, lang, onStatus }: Props) {
  const { t } = useI18n();
  const [entries, setEntries] = useState<AgentRunEvent[]>([]);
  // Remembered per project: a person who is stepping through one project is
  // usually still stepping through it after a reload.
  const [debugSteps, setDebugSteps] = useState(false);
  const [state, setState] = useState<AgentRunState | null>(null);
  // An answer in words to the question a run waits on: the job itself is the button's.
  const [reply, setReply] = useState("");
  // What the person has labelled by hand, which the button's job labels from.
  // Null until the server says: a server that does not say is not refused here.
  const [teachers, setTeachers] = useState<AgentTeachers | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const [error, setError] = useState("");
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("");
  // Why the list of models is empty, when it is; and a counter that asks for
  // the list again once the kind of server has been changed.
  const [modelsWhy, setModelsWhy] = useState("");
  const [modelsWhyCode, setModelsWhyCode] = useState("");
  const [modelsWhyStatus, setModelsWhyStatus] = useState<number | null>(null);
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [serverPick, setServerPick] = useState(0);
  const [driver, setDriver] = useState<AgentDriver>(rememberedDriver);
  // Each panel its own group: the dock and the tab can both be open.
  const driverGroup = useId();
  // The question whose answer was just pressed, so a second press does not
  // send a second reply to a question that no longer waits.
  const [pressed, setPressed] = useState<string | null>(null);
  // which picture is open: a run shows dozens, each up to 1344x896
  const [expanded, setExpanded] = useState<number | null>(null);
  // Open while the notice before a run waits for an answer (SendNotice).
  const [notice, setNotice] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);

  // Rejoin whatever is already going, and show what the last run said. The
  // server keeps the conversation whether or not a screen was listening, so a
  // reload is not a lost run, and a run that has ended -- the case where why
  // it stopped matters most -- can still be read. One request when the panel
  // opens: while a run is going the server's copy is the whole of it; after
  // one, what this screen already shows is kept, and an empty screen takes
  // the stored thread.
  useEffect(() => {
    if (!active || !projectId) return;
    let cancelled = false;
    fetchAgentThread(projectId)
      .then((got) => {
        if (cancelled) return;
        setState(got.state);
        setTeachers(got.teachers ?? null);
        setEntries((have) => (got.state?.running || !have.length ? got.entries : have));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [active, projectId]);

  // What the model server holds. A model is a name, and so is the kind of
  // server on this machine, so both are picked from here; an address is not
  // offered, because one from a browser would make the server fetch whatever
  // was named.
  useEffect(() => {
    if (!projectId) return;
    setDebugSteps(!!localStorage.getItem(`seg.assist.debugSteps.${projectId}`));
    setTeachers(null);
    setNotice(false);
    // another project's conversation is not this one's, even for a moment
    setEntries([]);
  }, [projectId]);

  useEffect(() => {
    if (!active || !projectId) return;
    let cancelled = false;
    fetchAgentModels(projectId)
      .then((got) => {
        if (cancelled) return;
        setModels(got.models);
        setModelsWhy(got.why);
        setModelsWhyCode(got.why_code ?? "");
        setModelsWhyStatus(got.why_status ?? null);
        setModelsLoaded(true);
        const remembered = localStorage.getItem(`seg.assist.model.${projectId}`) ?? "";
        // A name the server lists wins: after a change of server the first
        // model it holds stands in until one is picked. A server that lists
        // nothing keeps the model the machine named, which is sent as it is.
        const usable = got.models.includes(remembered) ? remembered
          : got.models.includes(got.selected) ? got.selected
          : got.models.length > 0 ? got.models[0] : got.selected;
        setModel(usable);
      })
      .catch(() => undefined);
    return () => { cancelled = true; };
  }, [active, projectId, serverPick]);

  /**
   * Another kind of model server on this machine. The server stores the name
   * and answers with the address that kind stands for; the list of models is
   * then asked for again. Not during a run, which keeps the server it began with.
   */
  const chooseServer = useCallback(async (backend: string) => {
    setError("");
    try {
      const connection = await saveAgentConnection({ backend });
      setState((s) => (s ? { ...s, connection } : s));
      setModels([]);
      setModel("");
      setModelsLoaded(false);
      setServerPick((n) => n + 1);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    }
  }, []);

  /** The model for this project on this browser, and the one a new browser starts with. */
  const chooseModel = useCallback((name: string) => {
    setModel(name);
    setError("");
    try {
      if (projectId) localStorage.setItem(`seg.assist.model.${projectId}`, name);
    } catch { /* storage refused: the choice lasts as long as the tab */ }
    // Kept on the server too so the choice outlives this browser. A machine
    // that fixes the model itself refuses, and the per-run choice still holds.
    void saveAgentConnection({ model: name }).catch(() => undefined);
  }, [projectId]);

  // While something is running, the server is the authority on pause and on a
  // question waiting: another screen -- or a reload of this one -- can be the
  // thing that answered it.
  // The conversation, not only the state. A run is driven by the request that
  // started it, and its events reach the browser down that request's own
  // stream -- so a tab that reloaded, or one opened later, has no stream and
  // was left with the snapshot it fetched on mount. The state poll kept
  // "waiting for a reply" true, so the box appeared, over a panel that never
  // showed the question. It looked like a run that had stopped talking.
  useEffect(() => {
    if (!active || !projectId || !state?.running) return;
    const id = window.setInterval(() => {
      fetchAgentThread(projectId)
        .then((got) => {
          setState(got.state);
          if (got.state?.running) setEntries(got.entries);
        })
        .catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(id);
  }, [active, projectId, state?.running]);

  useEffect(() => {
    const box = logRef.current;
    if (box) box.scrollTop = box.scrollHeight;
  }, [entries.length]);

  // The dock's bar says what the run is doing, so a folded panel still does.
  const running = !!state?.running;
  const paused = !!state?.paused;
  const waiting = !!state?.waiting_for_reply;
  const turns = state?.turns ?? 0;
  useEffect(() => {
    onStatus?.({ running, paused, waiting, turns });
  }, [onStatus, running, paused, waiting, turns]);

  /**
   * Empties the log and the thread the next run would carry on from. The
   * server keeps its own record of every run. A button at the foot, at the
   * other end from Start -- asked for by the person using it. Not during a
   * run: the log is its own.
   */
  const clearLog = useCallback(async () => {
    if (!projectId) return;
    setEntries([]);
    try {
      setState(await clearAgentThread(projectId));
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    }
  }, [projectId]);

  /**
   * Stepping: the next run stops after each step before labelling, with what
   * it found. The checkbox among the next run's settings. It goes with a run
   * when it starts, so not while one is going.
   */
  const setStepMode = useCallback((on: boolean) => {
    if (!projectId) return;
    setDebugSteps(on);
    localStorage.setItem(`seg.assist.debugSteps.${projectId}`, on ? "1" : "");
  }, [projectId]);


  /**
   * Whether the person has labelled an image by hand, asked again: one painted
   * in the annotator since the panel opened counts. Null when the server
   * could not say.
   */
  const askTeachers = useCallback(async (): Promise<AgentTeachers | null> => {
    if (!projectId) return null;
    try {
      const got = (await fetchAgentThread(projectId)).teachers ?? null;
      setTeachers(got);
      return got;
    } catch {
      return null;
    }
  }, [projectId]);

  /**
   * The one job: label the images nobody has labelled, the way the person
   * labelled theirs. It was typed in a box before every run, the same words
   * each time; the server words it now, and the person's own examples say
   * what to look for. A press is the whole of asking.
   */
  const start = useCallback(async (told = false) => {
    if (!projectId) return;
    if (!model && modelsLoaded) {
      // The list is asked for again, so a model server started since the
      // panel opened is found on the next press.
      setError(models.length > 0 ? t("assist.pickModel") : t("assist.problem.seeAbove"));
      setServerPick((n) => n + 1);
      return;
    }
    // Nothing to label like: the box above says so, and nothing starts. A
    // server that cannot say is asked all the same, and refuses for itself.
    const taught = await askTeachers();
    if (taught && taught.images === 0) return;
    // Nothing goes to a server this browser has not been told about: the
    // notice first, and the run when the person goes ahead (goAhead).
    const dest = destinationOf(state?.connection, model);
    if (!told && !(dest && toldAbout().includes(dest))) {
      setNotice(true);
      return;
    }
    setError("");
    // A new run starts on a clean sheet rather than under the previous one.
    // Cleared, not seeded. The run puts the instruction into the stream itself
    // -- the person's side of the conversation is the server's to record -- and
    // adding it here as well showed everything you typed twice.
    setEntries([]);
    setState((s) => (s ? { ...s, running: true, paused: false, turns: 0 } : s));
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await startAgentRun(
        projectId,
        { confirm, lang, model, debugSteps, driver },
        (event) => {
          setEntries((was) => [...was, event]);
          // A new question: its answers can be pressed, whatever was pressed before.
          if (event.type === "question") setPressed(null);
          setState((s) => {
            if (!s) return s;
            if (event.type === "question") {
              return { ...s, question: event.text ?? null, waiting_for_reply: true };
            }
            if (event.type === "tool") return { ...s, turns: s.turns + 1 };
            if (event.type === "paused") return { ...s, paused: true };
            if (event.type === "resumed") return { ...s, paused: false };
            if (event.type === "final" || event.type === "stopped" || event.type === "error") {
              return { ...s, running: false, waiting_for_reply: false, question: null };
            }
            return s;
          });
        },
        controller.signal,
      );
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      abortRef.current = null;
      setState((s) => (s ? { ...s, running: false } : s));
      if (projectId) {
        fetchAgentThread(projectId)
          .then((g) => { setState(g.state); setTeachers(g.teachers ?? null); })
          .catch(() => undefined);
      }
    }
  }, [projectId, confirm, lang, model, models, modelsLoaded, debugSteps, driver, askTeachers, t,
      state?.connection]);

  /** The notice answered: remembered for that server and model, and the run starts. */
  const goAhead = useCallback(() => {
    rememberTold(destinationOf(state?.connection, model));
    setNotice(false);
    void start(true);
  }, [state?.connection, model, start]);

  const cancelNotice = useCallback(() => setNotice(false), []);

  const chooseDriver = useCallback((next: AgentDriver) => {
    setDriver(next);
    try {
      localStorage.setItem(DRIVER_KEY, next);
    } catch {
      // not stored: the choice holds for this tab
    }
  }, []);

  const stop = useCallback(async () => {
    if (!projectId) return;
    setState(await stopAgentRun(projectId));
  }, [projectId]);

  const togglePause = useCallback(async () => {
    if (!projectId) return;
    setState(await pauseAgentRun(projectId, !(state?.paused ?? false)));
  }, [projectId, state?.paused]);

  const send = useCallback(async () => {
    if (!projectId || !reply.trim()) return;
    const said = reply.trim();
    setReply("");
    setState(await replyToAgentRun(projectId, said));
  }, [projectId, reply]);

  /**
   * A question's answer chosen with its button: the label goes back as the
   * reply, the same way a typed one does, and whatever was typed stays.
   */
  const choose = useCallback(async (question: string, label: string) => {
    if (!projectId) return;
    setPressed(question);
    try {
      setState(await replyToAgentRun(projectId, label));
    } catch (exc) {
      setPressed(null);
      setError(exc instanceof Error ? exc.message : String(exc));
    }
  }, [projectId]);

  // What it did, against what it looked at. Every call is logged, and in a
  // run the looking outnumbers the doing several times over: a frame is
  // fetched, the status asked, the band read, and one box is kept. Naming the
  // few that change something keeps the list readable and keeps it honest when
  // a new read is added later -- an unknown tool is a read until it says
  // otherwise, and the count of what was folded away is always shown.
  // Every tool call and every picture, behind the toggle. The writing ones --
  // accept_mask, write_kept -- used to be left in view on the grounds that they
  // are what the run is for, and a hundred images of them buried the two or
  // three lines anybody reads. What is left is the conversation; the count says
  // how much is folded, and one click brings it all back.
  const quiet = (e: { type: string; name?: string }) =>
    e.type === "tool" || e.type === "image";
  // context carries no text -- it is the token budget, once per step -- and had
  // no branch below, so a long run laid down one empty div per step and pushed
  // the conversation up out of view.
  const legible = entries.filter((e) => e.type !== "context");
  const shown = showSteps ? legible : legible.filter((e) => !quiet(e));
  const folded = legible.length - shown.length;
  // The question a reply is waiting on: the last one asked, with nothing said
  // to it since. Its answers are buttons. They were only words at the end of
  // its text, and a person had to type "1" or the label back; an older
  // question's answers stay words, since nothing waits on them any more.
  const lastQuestion = shown.reduce((at, e, i) => (e.type === "question" ? i : at), -1);
  const standing = state?.waiting_for_reply && lastQuestion >= 0
    && !shown.slice(lastQuestion + 1).some((e) => e.type === "you") ? lastQuestion : -1;

  if (!projectId) return <p className="muted">{t("assist.noProject")}</p>;

  const conn = state?.connection;
  // Why there is no model to choose, when there is none: said above the log.
  const noModels = !!conn && modelsLoaded && models.length === 0 && !state?.running;
  const listProblem = noModels && conn
    ? problemWords(t, modelsWhyCode, conn.backend, modelsWhyStatus) : null;
  // A run that stopped on a failure says it the same way, with the server it was using.
  const runProblem = (e: AgentRunEvent) => {
    const said = problemWords(t, e.code, conn?.backend ?? "", e.status);
    return <ProblemBox what={said?.what ?? t("assist.problem.runFailed")} todo={said?.todo}
                       detail={e.text} showDetail={!said} />;
  };
  return (
    <div className="assist">
      {/* The server and the model up here, beside what they are about, so the
          conversation below gets the height: asked for by the person using
          it. Where the server is goes on the picker's tooltip; what the run
          is doing is on the dock's bar, where a folded panel still shows it. */}
      <div className="assist-head">
        {conn && conn.selectable && (conn.kinds?.length ?? 0) > 0 ? (
          <select
            className="assist-kind"
            value={conn.backend}
            disabled={state?.running}
            aria-label={t("assist.server")}
            title={`${t("assist.serverTitle")} ${conn.base_url}`}
            onChange={(ev) => void chooseServer(ev.target.value)}
          >
            {(conn.kinds ?? []).map((k) => (
              <option key={k.backend} value={k.backend}>{SERVER_NAMES[k.backend] ?? k.backend}</option>
            ))}
          </select>
        ) : conn ? (
          <span className="muted assist-conn" title={`${t("assist.setOnMachine")} ${conn.where}`}>
            {SERVER_NAMES[conn.backend] ?? conn.backend}
          </span>
        ) : null}
        {models.length > 0 ? (
          <select
            className="assist-model"
            value={model}
            disabled={state?.running}
            aria-label={t("assist.model")}
            title={conn ? `${conn.backend} ${conn.base_url}` : undefined}
            onChange={(ev) => chooseModel(ev.target.value)}
          >
            {models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        ) : conn && !conn.selectable ? (
          <span className="muted assist-conn">{conn.base_url}</span>
        ) : null}
      </div>

      {noModels && conn && (
        <ProblemBox
          what={listProblem?.what ?? t("assist.noServer")}
          todo={listProblem?.todo ?? (conn.selectable ? t("assist.noServerHint") : "")}
          place={`${SERVER_NAMES[conn.backend] ?? conn.backend} ${conn.base_url}`}
          setting={conn.selectable ? "" : `${t("assist.setOnMachine")} ${conn.where}`}
          detail={modelsWhy}
          showDetail={!listProblem}
          retry={t("assist.problem.retry")}
          onRetry={() => setServerPick((n) => n + 1)}
        />
      )}

      {/* The job labels from the person's own: with none there is nothing to
          label like, and the button does not start. Said before it is
          pressed, with where to make one. */}
      {teachers && teachers.images === 0 && !state?.running && (
        <ProblemBox
          what={t("assist.untaught")}
          todo={t("assist.untaughtTodo")}
          retry={t("assist.problem.retry")}
          onRetry={() => void askTeachers()}
        />
      )}

      {(folded > 0 || showSteps) && (
        <button className="assist-steps-toggle" onClick={() => setShowSteps(!showSteps)}>
          {showSteps
            ? t("assist.hideSteps")
            : t("assist.showSteps").replace("{n}", String(folded))}
        </button>
      )}

      <div className="assist-log" ref={logRef}>
        {shown.length === 0 && <p className="muted">{t("assist.empty")}</p>}
        {shown.map((e, i) => (
          <div key={i} className={`assist-entry assist-${e.type} assist-${sideOf(e.type)}`}>
            {e.type === "tool" && (
              <div>
                <code>{e.name}</code>
                <span className="muted"> {String(e.result ?? "").slice(0, 200)}</span>
              </div>
            )}
            {e.type === "image" && (
              e.jpeg_b64 ? (
                <figure className={expanded === i ? "wide" : ""}>
                  <img
                    src={`data:image/jpeg;base64,${e.jpeg_b64}`}
                    alt={e.caption ?? ""}
                    onClick={() => setExpanded(expanded === i ? null : i)}
                  />
                  <figcaption className="muted">{e.caption} - {t("assist.shown")}</figcaption>
                </figure>
              ) : (
                <span className="muted">{e.caption} - {t("assist.shown")}</span>
              )
            )}
            {e.type === "started" && (
              <p className="muted">{e.text}</p>
            )}
            {(e.type === "say" || e.type === "you") && <p>{e.text}</p>}
            {e.type === "step" && (
              /* No class of its own: the wrapper above already carries
                 assist-step from the event type, and naming the inner one the
                 same made every selector match two elements. */
              <div>
                <div className="assist-step-head">
                  {e.step_no && e.of
                    ? t("assist.prepStep").replace("{n}", String(e.step_no)).replace("{of}", String(e.of))
                    : t("assist.prep")}
                  {e.name ? <span className="muted"> {e.name}</span> : null}
                </div>
                <p>{e.text}</p>
              </div>
            )}
            {e.type === "rehearsal" && (
              <p className={e.ok ? "assist-rehearsal" : "assist-rehearsal assist-rehearsal-bad"}>
                <span aria-hidden="true">{e.ok ? "\u25CF " : "\u25B2 "}</span>
                {e.text}
              </p>
            )}
            {e.type === "failed" && (
              <p className="assist-failed">
                <span aria-hidden="true">{"\u25B2 "}</span>
                <code>{e.name}</code> {e.text}
                {typeof e.n === "number" && e.n > 1 ? (
                  <span className="muted"> &times;{e.n}</span>
                ) : null}
              </p>
            )}
            {e.type === "auto" && <p className="muted">{e.text}</p>}
            {(e.type === "final" || e.type === "stopped"
              || e.type === "paused" || e.type === "resumed" || e.type === "trimmed") && (
              <p>{e.text}</p>
            )}
            {e.type === "error" && runProblem(e)}
            {e.type === "question" && <p className="assist-question">{e.text}</p>}
            {e.type === "question" && i === standing && e.choices && e.choices.length > 0 && (
              <div className="assist-choices" role="group" aria-label={t("assist.choices")}>
                {e.choices.map((c) => (
                  <button key={c} type="button" disabled={pressed === e.text}
                          onClick={() => void choose(e.text ?? "", c)}>{c}</button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      {/* A box to type in only while a question waits: the job is the
          button's, and the question's answers are buttons in the log. This
          is for an answer in words. */}
      {state?.waiting_for_reply && (
        <textarea id="assist-reply" rows={2} value={reply}
                  aria-label={t("assist.answering")}
                  placeholder={t("assist.answerPlaceholder")}
                  onChange={(ev) => setReply(ev.target.value)}
                  onKeyDown={(ev) => {
                    // The Enter that confirms a Japanese conversion is not a send.
                    if (ev.key === "Enter" && !ev.shiftKey && !isImeEnter(ev)) {
                      ev.preventDefault();
                      void send();
                    }
                  }} />
      )}
      {/* Two rows at the foot. The first is what can be done now: Start,
          or while a run goes, Pause and Stop -- and Answer when it waits on
          you. A button that cannot be pressed is not shown, greyed, beside
          the one that can. Clear history is at the other end, away from
          Start. The second row is what the next run is set to; while one
          goes it shows what that one started with, and cannot be changed. */}
      <div className="assist-actions">
        {!state?.running && (
          <button className="ghost" onClick={() => void clearLog()} title={t("assist.clearTitle")}>
            {t("assist.clear")}
          </button>
        )}
        <span className="assist-actions-go">
          {state?.running && (
            <>
              <button className="ghost" onClick={() => void togglePause()}>
                {state.paused ? t("assist.resume") : t("assist.pause")}
              </button>
              <button className="ghost" onClick={() => void stop()}>{t("assist.stop")}</button>
            </>
          )}
          {state?.waiting_for_reply ? (
            <button className="primary" onClick={() => void send()} disabled={!reply.trim()}>
              {t("assist.reply")}
            </button>
          ) : !state?.running ? (
            <button className="primary" onClick={() => void start()}>
              {t("assist.run")}
            </button>
          ) : null}
        </span>
      </div>
      <div className="assist-options">
        <span>{t("assist.nextRun")}</span>
        <label title={t("assist.stepViewTitle")}>
          <input type="checkbox" checked={debugSteps} disabled={state?.running}
                 onChange={(ev) => setStepMode(ev.target.checked)} />
          {t("assist.stepView")}
        </label>
        <label title={t("assist.confirmTitle")}>
          <input type="checkbox" checked={confirm} disabled={state?.running}
                 onChange={(ev) => setConfirm(ev.target.checked)} />
          {t("assist.confirm")}
        </label>
        {/* Who walks an image part by part at a filed zoom: two answers, so
            two radio buttons rather than a list to open -- the lists of the
            panel stay the server's and the model's, in the head. Goes with the
            run when it starts, so not while one is going. */}
        <span className="assist-driver" role="radiogroup" aria-label={t("assist.driver")}
              title={t("assist.driverTitle")}>
          {t("assist.driver")}
          {AGENT_DRIVERS.map((d) => (
            <label key={d}>
              <input type="radio" name={driverGroup} value={d} checked={driver === d}
                     disabled={state?.running} onChange={() => chooseDriver(d)} />
              {d === "model" ? t("assist.driverModel") : t("assist.driverHarness")}
            </label>
          ))}
        </span>
      </div>
      {error && <p className="error"><span aria-hidden="true">{"\u25B2 "}</span>{error}</p>}
      {notice && (
        <SendNotice
          connection={conn}
          serverName={conn ? SERVER_NAMES[conn.backend] ?? conn.backend : ""}
          model={model || conn?.model || ""}
          onGo={goAhead}
          onCancel={cancelNotice}
        />
      )}
    </div>
  );
}
