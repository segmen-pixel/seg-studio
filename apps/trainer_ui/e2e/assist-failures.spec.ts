// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { test, expect } from "@playwright/test";

import { selectFirstProject, waitForApi } from "./helpers";

/**
 * A run that is failing has to look like one.
 *
 * A refused tool call was an ordinary "tool" event, which this log folds away
 * behind the steps toggle, and the rehearsal's numbers were inside that same
 * hidden event -- cut at two hundred characters when it was unfolded, in the
 * middle of the word "verdict". So the same refusal, again and again, read
 * from here as a run thinking quietly.
 *
 * The thread is the one a Japanese screen is sent, since that is the language
 * these specs run in: the run words a step's name and the rehearsal line in
 * the screen's language, and what the model itself said comes as it said it.
 */
const THREAD = {
  state: { running: false, paused: false, turns: 3, connection: null },
  entries: [
    { type: "started", text: "labelling zz-e2e" },
    // one per step, carries no text: it used to leave an empty div behind
    { type: "context", used: 1200, budget: 8000, pct: 15 },
    { type: "say", text: "gears on a table" },
    {
      type: "step", step: 3, step_no: 2, of: 4,
      name: "人がラベルを付けた画像を読み、対象に名前を付ける",
      text: "the person labels each whole gear, one mask per gear; the table is not it",
    },
    { type: "context", used: 1600, budget: 8000, pct: 20 },
    {
      type: "rehearsal", step: 4, item_id: "img003", ok: false,
      text: "リハーサル（img003）：重なり 0.912、人が付けた1個のうち1個に到達、はみ出し 2.4%、"
        + "モデルのマスク1枚（3片）。人がラベルを付けた物体1個が、モデルのマスクでは3片に分かれています"
        + "（セグメンターが部品ごとに答えています）。",
    },
    {
      type: "failed", step: 5, name: "accept_mask", n: 3,
      text: "400 from /projects/p/datasets/annotate/img003/sam-segment: "
        + "points/labels or box required",
    },
  ],
};

/**
 * The model server is somebody's machine, not part of these specs: without
 * this a run could only be started where one happened to be running, and
 * picking a model wrote the choice into the settings of the API under test.
 * A spec that is about the list or the connection routes them again itself;
 * the route registered last answers.
 */
const LOCAL_KINDS = [
  { backend: "ollama", base_url: "http://127.0.0.1:11434" },
  { backend: "lmstudio", base_url: "http://127.0.0.1:1234/v1" },
];
const CONNECTION = {
  configured: false, backend: "ollama", base_url: "http://127.0.0.1:11434", model: "",
  where: "the vlm block of projects/runtime_settings.json", source: "default",
  selectable: true, model_from_environment: false, kinds: LOCAL_KINDS,
};

test.beforeEach(async ({ page }) => {
  await page.route("**/api/v1/projects/*/agent/models", (route) =>
    route.fulfill({ json: { models: ["a-vision-model"], selected: "a-vision-model", why: "",
                            backend: "ollama", base_url: "http://127.0.0.1:11434" } }));
  await page.route("**/api/v1/agent/connection", (route) =>
    route.fulfill({ json: { connection: CONNECTION } }));
});

async function toLabelTab(page: import("@playwright/test").Page): Promise<void> {
  await page.locator(".tabs-fixed button").nth(1).click();
  await page.locator(".tool-icon[aria-pressed]").waitFor({ state: "visible", timeout: 30_000 });
}

/**
 * Through the notice a run gives before it sends anything. These specs are
 * about the run; assist-send-notice.spec.ts is about the notice. THREAD's
 * state has no connection, so it is given before every run here.
 */
async function goAhead(page: import("@playwright/test").Page): Promise<void> {
  const notice = page.getByRole("dialog");
  await notice.getByRole("button", { name: /^(understood, start|了解して実行)$/i }).click();
  await expect(notice).toHaveCount(0);
}

/** The panel's one button, which asks for the job. */
const start = (page: import("@playwright/test").Page) => page.locator(".assist-actions")
  .getByRole("button", { name: /^(start labelling|ラベル付けを始める)$/i });

async function openPanel(page: import("@playwright/test").Page): Promise<void> {
  await waitForApi(page);
  await selectFirstProject(page);
  await toLabelTab(page);
  const open = page.locator(".tool-icon[aria-pressed]");
  if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();
}

test.describe("A failing run says so", () => {
  test("shows the refused call and the rehearsal, and leaves no empty rows",
    async ({ page }) => {
      await page.route("**/api/v1/projects/*/agent/thread", (route) =>
        route.fulfill({ json: THREAD }));
      await page.goto("/");
      await waitForApi(page);
      await selectFirstProject(page);
      await toLabelTab(page);

      const open = page.locator(".tool-icon[aria-pressed]");
      if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();
      const log = page.locator(".assist-log");
      await expect(log).toBeVisible();

      // The refused call, with the server's own reason -- not "400 Bad Request".
      const failed = log.locator("p.assist-failed");
      await expect(failed).toHaveCount(1);
      await expect(failed).toContainText("points/labels or box required");
      await expect(failed).toContainText("accept_mask");
      await expect(failed).toContainText("\u00d73");          // the third time

      // The dry run, in the model's own column rather than folded away.
      const rehearsal = log.locator("p.assist-rehearsal");
      await expect(rehearsal).toHaveCount(1);
      await expect(rehearsal).toContainText("0.912");
      // the verdict as a Japanese screen is told it, not in the bridge's English
      await expect(rehearsal).toContainText("部品ごとに答えています");
      await expect(rehearsal).toHaveClass(/assist-rehearsal-bad/);
      await expect(log.locator(".assist-entry.assist-theirs.assist-rehearsal")).toHaveCount(1);

      // What it understood, numbered, on the model's own side of the log.
      const stepped = log.locator(".assist-step");
      await expect(stepped).toHaveCount(1);
      await expect(stepped).toContainText(/準備 2\/4|Preparation 2\/4/);
      await expect(stepped).toContainText("人がラベルを付けた画像を読み、対象に名前を付ける");
      await expect(stepped).toContainText("the table is not it");
      await expect(log.locator(".assist-entry.assist-theirs.assist-step")).toHaveCount(1);

      // And nothing rendered for the events that carry no words.
      await expect(log.locator(".assist-context")).toHaveCount(0);
      const empties = await log.locator(".assist-entry:empty").count();
      expect(empties).toBe(0);
    });

  test("a run that could not reach the model server says what happened and what to do",
    async ({ page }) => {
      await page.route("**/api/v1/projects/*/agent/thread", (route) => route.fulfill({ json: {
        state: { ...THREAD.state, connection: CONNECTION },
        entries: [
          { type: "started", text: "a-vision-model (ollama)" },
          { type: "error", text: "<urlopen error [WinError 10061] refused>", code: "refused" },
          { type: "error", text: "KeyError: 'boxes'", code: "other" },
        ] } }));
      await page.goto("/");
      await waitForApi(page);
      await selectFirstProject(page);
      await toLabelTab(page);
      const open = page.locator(".tool-icon[aria-pressed]");
      if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

      const problems = page.locator(".assist-log .assist-problem");
      await expect(problems).toHaveCount(2);
      // a failure it has words for: said in them, marked, the server's text kept on it
      await expect(problems.nth(0)).toContainText("\u25B2");
      await expect(problems.nth(0)).toContainText(/Ollama に接続できません|Cannot connect to Ollama/);
      await expect(problems.nth(0)).not.toContainText("urlopen");
      await expect(problems.nth(0)).toHaveAttribute("title", /urlopen/);
      // one it has none for: said as it came
      await expect(problems.nth(1)).toContainText(/実行が途中で止まりました|The run stopped part-way/);
      await expect(problems.nth(1)).toContainText("KeyError: 'boxes'");
    });
});

test.describe("The job is the button's, from the person's own", () => {
  test("a project nobody has labelled says so, and starts nothing", async ({ page }) => {
    let teachers = { images: 0, classes: [] as string[] };
    let asked = 0;
    let runs = 0;
    await page.route("**/api/v1/projects/*/agent/thread", (route) => {
      asked += 1;
      return route.fulfill({ json: { state: THREAD.state, entries: [], teachers } });
    });
    await page.route("**/api/v1/projects/*/agent/run", (route) => {
      runs += 1;
      return route.fulfill({ body: "", headers: { "content-type": "application/x-ndjson" } });
    });
    await page.goto("/");
    await openPanel(page);

    // Said before it is pressed, marked, with where to make one.
    const box = page.locator(".assist .assist-problem");
    await expect(box).toContainText("\u25B2");
    await expect(box).toContainText(/人がラベルを付けた画像がまだありません|Nobody has labelled an image/);
    await expect(box).toContainText(/ラベルタブ|Annotate tab/);

    // Pressed all the same: asked again, and nothing is sent or told about.
    const before = asked;
    await start(page).click();
    await expect.poll(() => asked).toBeGreaterThan(before);
    await expect(page.getByRole("dialog")).toHaveCount(0);
    expect(runs).toBe(0);

    // One labelled since: asked again, the box goes, and the button starts.
    teachers = { images: 1, classes: ["ネジ"] };
    await box.getByRole("button", { name: /^(check again|もう一度確認)$/i }).click();
    await expect(page.locator(".assist .assist-problem")).toHaveCount(0);
    await start(page).click();
    await goAhead(page);
    await expect.poll(() => runs).toBe(1);
  });

  test("no box to type the job in, and nothing typed goes with the run",
    async ({ page }) => {
      const sent: Array<Record<string, unknown>> = [];
      await page.route("**/api/v1/projects/*/agent/thread", (route) =>
        route.fulfill({ json: { state: THREAD.state, entries: [] } }));
      await page.route("**/api/v1/projects/*/agent/run", (route) => {
        sent.push(JSON.parse(route.request().postData() || "{}"));
        return route.fulfill({ body: "", headers: { "content-type": "application/x-ndjson" } });
      });
      await page.goto("/");
      await openPanel(page);

      await expect(page.locator(".assist textarea")).toHaveCount(0);
      // What to look for is the person's own examples: there is no box for words about it.
      await expect(page.locator(".assist input[type=text]")).toHaveCount(0);
      await start(page).click();
      await goAhead(page);
      await expect.poll(() => sent.length).toBe(1);
      // the server words the job: none is sent from the screen, and no note
      expect("instruction" in sent[0]).toBe(false);
      expect("note" in sent[0]).toBe(false);
    });
});

test.describe("Stepping through a run", () => {
  test("the box to stop at each preparation step goes with the run", async ({ page }) => {
    let sent: Record<string, unknown> | null = null;
    await page.route("**/api/v1/projects/*/agent/thread", (route) =>
      route.fulfill({ json: { state: THREAD.state, entries: [] } }));
    await page.route("**/api/v1/projects/*/agent/run", (route) => {
      sent = JSON.parse(route.request().postData() || "{}");
      return route.fulfill({ body: "", headers: { "content-type": "application/x-ndjson" } });
    });
    await page.goto("/");
    await waitForApi(page);
    await selectFirstProject(page);
    await toLabelTab(page);
    const open = page.locator(".tool-icon[aria-pressed]");
    if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

    // It has to be findable without being told it exists: a box to tick,
    // among what the next run is set to.
    const stepBox = page.locator(".assist-options")
      .getByRole("checkbox", { name: /^(stop at each preparation step|準備の段階ごとに止める)$/i });
    await expect(stepBox).toBeVisible();
    await expect(stepBox).not.toBeChecked();

    await stepBox.check();
    await start(page).click();
    await goAhead(page);
    await expect.poll(() => sent && (sent as Record<string, unknown>).debug_steps).toBe(true);

    // and it can be turned off again
    await stepBox.uncheck();
    await expect(stepBox).not.toBeChecked();
    sent = null;
    await start(page).click();
    await goAhead(page);
    await expect.poll(() => sent && (sent as Record<string, unknown>).debug_steps).toBe(false);
  });
});

test.describe("The log's button and the box", () => {
  test("Clear history sits apart from Start, and empties the log", async ({ page }) => {
    const cleared: string[] = [];
    await page.route("**/api/v1/projects/*/agent/thread", (route) =>
      route.fulfill({ json: THREAD }));
    await page.route("**/api/v1/projects/*/agent/clear", (route) => {
      cleared.push(route.request().url());
      return route.fulfill({ json: THREAD.state });
    });
    await page.goto("/");
    await waitForApi(page);
    await selectFirstProject(page);
    await toLabelTab(page);
    const open = page.locator(".tool-icon[aria-pressed]");
    if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

    const actions = page.locator(".assist-actions");
    const clear = actions.getByRole("button", { name: /^(clear history|履歴を消す)$/i });
    const [s, c] = [await start(page).boundingBox(), await clear.boundingBox()];
    expect(s && c && c.x + c.width < s.x).toBeTruthy();
    // nothing is going, so there is nothing to pause or stop: not offered
    await expect(actions.getByRole("button", { name: /^(pause|一時停止|stop|停止)$/i }))
      .toHaveCount(0);

    await clear.click();
    await expect(page.locator(".assist-log .assist-entry")).toHaveCount(0);
    expect(cleared.length).toBe(1);
  });

  test("while a run goes, what stops it takes Start's place, and the next run's settings wait",
    async ({ page }) => {
      await page.route("**/api/v1/projects/*/agent/thread", (route) =>
        route.fulfill({ json: { state: { ...THREAD.state, running: true }, entries: [] } }));
      await page.goto("/");
      await waitForApi(page);
      await selectFirstProject(page);
      await toLabelTab(page);
      const open = page.locator(".tool-icon[aria-pressed]");
      if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

      const actions = page.locator(".assist-actions");
      await expect(actions.getByRole("button")).toHaveText([/^(pause|一時停止)$/i, /^(stop|停止)$/i]);
      for (const box of await page.locator(".assist-options input").all()) {
        await expect(box).toBeDisabled();
      }
      // no question waits: nothing to type in
      await expect(page.locator(".assist textarea")).toHaveCount(0);
      await expect(page.locator(".assist-dock-bar .assist-state")).toHaveClass(/assist-state-running/);
      await expect(page.locator(".assist-dock-bar .assist-state")).toContainText("\u25B6");
    });

  test("the model picker sits in the head, and the run's state on the panel's bar", async ({ page }) => {
    await page.route("**/api/v1/projects/*/agent/thread", (route) =>
      route.fulfill({ json: { state: THREAD.state, entries: [] } }));
    await page.route("**/api/v1/projects/*/agent/models", (route) =>
      route.fulfill({ json: { models: ["qwen3.8:27b", "gemma4:31b"], selected: "qwen3.8:27b" } }));
    await page.goto("/");
    await waitForApi(page);
    await selectFirstProject(page);
    await toLabelTab(page);
    const open = page.locator(".tool-icon[aria-pressed]");
    if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

    await expect(page.locator(".assist-head select.assist-model")).toHaveValue("qwen3.8:27b");
    await expect(page.locator(".assist-actions select, .assist-options select")).toHaveCount(0);
    await expect(page.locator(".assist-dock-bar .assist-state")).toHaveCount(1);
    await expect(page.locator(".assist-head .badge")).toHaveCount(0);
    await expect(page.locator(".assist-label")).toHaveCount(0);
  });

  test("the kind of model server is chosen in the head, and the models are asked for again",
    async ({ page }) => {
      // The panel offers names only: the kind stands for an address the
      // server keeps, and what goes back is the name.
      let stored = { ...CONNECTION };
      const sent: Array<Record<string, unknown>> = [];
      let listings = 0;
      await page.route("**/api/v1/projects/*/agent/thread", (route) =>
        route.fulfill({ json: { state: { ...THREAD.state, connection: stored }, entries: [] } }));
      await page.route("**/api/v1/agent/connection", (route) => {
        const body = route.request().postDataJSON() as Record<string, unknown>;
        sent.push(body);
        if (typeof body.backend === "string") {
          stored = { ...stored, backend: body.backend, base_url: "http://127.0.0.1:1234/v1", source: "file" };
        }
        return route.fulfill({ json: { connection: stored } });
      });
      await page.route("**/api/v1/projects/*/agent/models", (route) => {
        listings += 1;
        const none = stored.backend === "lmstudio";
        return route.fulfill({ json: {
          models: none ? [] : ["a-vision-model"], selected: "", why: none ? "connection refused" : "",
          why_code: none ? "refused" : "",
          backend: stored.backend, base_url: stored.base_url } });
      });
      await page.goto("/");
      await waitForApi(page);
      await selectFirstProject(page);
      await toLabelTab(page);
      const open = page.locator(".tool-icon[aria-pressed]");
      if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

      const kind = page.locator(".assist-head select.assist-kind");
      await expect(kind).toHaveValue("ollama");
      await expect(page.locator(".assist-head select.assist-model")).toHaveValue("a-vision-model");
      const before = listings;

      await kind.selectOption("lmstudio");
      await expect(kind).toHaveValue("lmstudio");
      expect(sent).toContainEqual({ backend: "lmstudio" });
      expect(sent.every((body) => !("base_url" in body) && !("api_key_env" in body))).toBe(true);
      await expect.poll(() => listings).toBeGreaterThan(before);
      // nothing answers at that address: the panel says so in its own words,
      // marked, with the address it asked, and the server's text kept on it
      const problem = page.locator(".assist .assist-problem");
      await expect(problem).toContainText("\u25B2");
      await expect(problem).toContainText(/LM Studio に接続できません|Cannot connect to LM Studio/);
      await expect(problem).toContainText("127.0.0.1:1234");
      await expect(problem).not.toContainText("connection refused");
      // The server's text stays on the box as its tooltip. Under the pointer the
      // app's instant tooltip holds it in data-native-title instead of title.
      await expect.poll(() => problem.evaluate((el) =>
        el.getAttribute("title") ?? (el as HTMLElement).dataset.nativeTitle ?? null)).toBe("connection refused");
      // and it can be asked again, once the server is started
      const asked = listings;
      await problem.getByRole("button", { name: /^(check again|もう一度確認)$/i }).click();
      await expect.poll(() => listings).toBeGreaterThan(asked);
      await expect(page.locator(".assist-head select.assist-model")).toHaveCount(0);
    });
});

test.describe("Who walks the parts, and a question's answers", () => {
  test("the model can be chosen to walk the parts; the choice goes with the run and is kept",
    async ({ page }) => {
      let sent: Record<string, unknown> | null = null;
      await page.route("**/api/v1/projects/*/agent/thread", (route) =>
        route.fulfill({ json: { state: THREAD.state, entries: [] } }));
      await page.route("**/api/v1/projects/*/agent/run", (route) => {
        sent = JSON.parse(route.request().postData() || "{}");
        return route.fulfill({ body: "", headers: { "content-type": "application/x-ndjson" } });
      });
      const openPanel = async () => {
        await waitForApi(page);
        await selectFirstProject(page);
        await toLabelTab(page);
        const open = page.locator(".tool-icon[aria-pressed]");
        if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();
      };
      await page.goto("/");
      await openPanel();

      // Two answers, so two radio buttons, among what the next run is set to.
      const walkers = page.locator(".assist-options").getByRole("radiogroup");
      const program = walkers.getByRole("radio", { name: /^(show one part at a time|1枚ずつ見せる)$/ });
      const model = walkers.getByRole("radio", { name: /^(leave it to the model|モデルに任せる)$/ });
      await expect(program).toBeChecked();
      await expect(model).not.toBeChecked();

      const run = start(page);
      await run.click();
      await goAhead(page);
      await expect.poll(() => sent && (sent as Record<string, unknown>).driver).toBe("harness");

      await model.check();
      sent = null;
      await run.click();
      await goAhead(page);
      await expect.poll(() => sent && (sent as Record<string, unknown>).driver).toBe("model");

      // A way of working with the model, not a fact about one run: kept.
      await page.reload();
      await openPanel();
      await expect(page.locator(".assist-options")
        .getByRole("radio", { name: /^(leave it to the model|モデルに任せる)$/ }))
        .toBeChecked();
    });

  test("the answers of the question waiting for a reply are buttons, and a press answers it",
    async ({ page }) => {
      const replies: string[] = [];
      let answered = false;
      const older = { type: "question", text: "1 枚目を書きました。このままにしますか。",
        choices: ["このままにする", "取り消す", "止める"] };
      const standing = { type: "question", text: "倍率 100% で進めますか。",
        choices: ["100% で進める", "倍率を選び直す", "やめる"] };
      const waiting = { ...THREAD.state, running: true, waiting_for_reply: true, question: standing.text };
      const goingOn = { ...THREAD.state, running: true, waiting_for_reply: false, question: null };
      await page.route("**/api/v1/projects/*/agent/thread", (route) => route.fulfill({
        json: answered
          ? { state: goingOn, entries: [older, { type: "you", text: "このままにする" }, standing,
            { type: "you", text: replies[0] }] }
          : { state: waiting, entries: [older, { type: "you", text: "このままにする" }, standing] },
      }));
      await page.route("**/api/v1/projects/*/agent/reply", (route) => {
        replies.push(JSON.parse(route.request().postData() || "{}").text);
        answered = true;
        return route.fulfill({ json: goingOn });
      });
      await page.goto("/");
      await waitForApi(page);
      await selectFirstProject(page);
      await toLabelTab(page);
      const open = page.locator(".tool-icon[aria-pressed]");
      if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();

      // Only the question a reply waits on: nothing waits on the older one.
      const choices = page.locator(".assist-log .assist-choices");
      await expect(choices).toHaveCount(1);
      await expect(choices.getByRole("button")).toHaveText(standing.choices);
      // and a box for an answer in words, there while the question waits
      await expect(page.locator("#assist-reply")).toBeVisible();

      await choices.getByRole("button", { name: "倍率を選び直す" }).click();
      await expect.poll(() => replies).toEqual(["倍率を選び直す"]);
      await expect(page.locator(".assist-log .assist-choices")).toHaveCount(0);
      await expect(page.locator("#assist-reply")).toHaveCount(0);
      expect(replies.length).toBe(1);
    });
});
