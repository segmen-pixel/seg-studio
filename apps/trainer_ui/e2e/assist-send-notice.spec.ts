// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { test, expect, type Page } from "@playwright/test";

import { selectFirstProject, waitForApi } from "./helpers";

/**
 * Nothing goes to a model server before the person has been told what goes,
 * and where.
 *
 * The panel sends the instruction, the pictures and the project's names to
 * whatever server the machine is set to, and nothing on it said whether that
 * was this machine or a service on the internet. A run now starts with a
 * notice, once on a browser for each server and model, and no run is asked
 * for until the person goes ahead. The model server is somebody's machine,
 * not part of these specs: its answers are routed.
 */
const HERE = {
  configured: true, backend: "ollama", base_url: "http://127.0.0.1:11434", model: "a-vision-model",
  where: "the vlm block of projects/runtime_settings.json", source: "default",
  selectable: true, model_from_environment: false,
  kinds: [{ backend: "ollama", base_url: "http://127.0.0.1:11434" }],
  on_this_machine: true,
};
const AWAY = {
  ...HERE, backend: "openai", base_url: "https://api.openai.com/v1", model: "a-hosted-model",
  source: "file", selectable: false, kinds: [], on_this_machine: false,
};

/** The routes a panel on `connection` is answered by; the models of the runs it asks for. */
async function serve(page: Page, connection: typeof HERE, models: string[]): Promise<string[]> {
  const runs: string[] = [];
  await page.route("**/api/v1/projects/*/agent/thread", (route) => route.fulfill({ json: {
    state: { running: false, paused: false, waiting_for_reply: false, question: null, turns: 0, connection },
    entries: [] } }));
  await page.route("**/api/v1/projects/*/agent/models", (route) => route.fulfill({ json: {
    models, selected: connection.model, why: "", backend: connection.backend, base_url: connection.base_url } }));
  await page.route("**/api/v1/agent/connection", (route) => route.fulfill({ json: { connection } }));
  await page.route("**/api/v1/projects/*/agent/run", (route) => {
    const body = JSON.parse(route.request().postData() || "{}") as { model?: string };
    runs.push(String(body.model ?? ""));
    return route.fulfill({ body: "", headers: { "content-type": "application/x-ndjson" } });
  });
  return runs;
}

async function openPanel(page: Page, model: string): Promise<void> {
  await waitForApi(page);
  await selectFirstProject(page);
  await page.locator(".tabs-fixed button").nth(1).click();
  const open = page.locator(".tool-icon[aria-pressed]");
  await open.waitFor({ state: "visible", timeout: 30_000 });
  if ((await open.getAttribute("aria-pressed")) !== "true") await open.click();
  await expect(page.locator(".assist-head select.assist-model")).toHaveValue(model);
}

const notice = (page: Page) => page.getByRole("dialog", { name: /what ai support sends|AI サポートが送るデータ/i });
const start = (page: Page) => page.locator(".assist-actions")
  .getByRole("button", { name: /^(start labelling|ラベル付けを始める)$/i });
const goAhead = (page: Page) =>
  notice(page).getByRole("button", { name: /^(understood, start|了解して実行)$/i }).click();

test.describe("Before a run sends anything", () => {
  test("the first run says what goes where, and nothing is sent until the person goes ahead",
    async ({ page }) => {
      const runs = await serve(page, HERE, ["a-vision-model"]);
      await page.goto("/");
      await openPanel(page, "a-vision-model");
      await start(page).click();
      await expect(notice(page)).toBeVisible();
      await expect(notice(page)).toContainText("http://127.0.0.1:11434");
      await expect(notice(page)).toContainText("a-vision-model");
      // On this machine, and still said that a model can hand it on.
      await expect(notice(page).locator(".assist-notice-local")).toContainText("Ollama");
      await expect(notice(page).locator(".assist-notice-remote")).toHaveCount(0);

      // Cancel: nothing sent, and nothing remembered.
      await notice(page).getByRole("button", { name: /^(cancel|キャンセル)$/i }).click();
      await expect(notice(page)).toHaveCount(0);
      await start(page).click();
      await expect(notice(page)).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(notice(page)).toHaveCount(0);
      expect(runs).toEqual([]);

      await start(page).click();
      await goAhead(page);
      await expect.poll(() => runs).toEqual(["a-vision-model"]);
      await expect(notice(page)).toHaveCount(0);

      // Told once for that server and model, on this browser: a reload too.
      await start(page).click();
      await expect.poll(() => runs.length).toBe(2);
      await page.reload();
      await openPanel(page, "a-vision-model");
      await start(page).click();
      await expect.poll(() => runs.length).toBe(3);
      await expect(notice(page)).toHaveCount(0);
    });

  test("another model is told about again", async ({ page }) => {
    const runs = await serve(page, HERE, ["a-vision-model", "another-model"]);
    await page.goto("/");
    await openPanel(page, "a-vision-model");
    await start(page).click();
    await goAhead(page);
    await expect.poll(() => runs.length).toBe(1);

    await page.locator(".assist-head select.assist-model").selectOption("another-model");
    await start(page).click();
    await expect(notice(page)).toBeVisible();
    await expect(notice(page)).toContainText("another-model");
    await goAhead(page);
    await expect.poll(() => runs.length).toBe(2);
  });

  test("a server off this machine is said to be, and an Enter does not send to it", async ({ page }) => {
    const runs = await serve(page, AWAY, ["a-hosted-model"]);
    await page.goto("/");
    await openPanel(page, "a-hosted-model");
    await start(page).click();
    await expect(notice(page)).toBeVisible();
    await expect(notice(page)).toContainText("https://api.openai.com/v1");
    await expect(notice(page).locator(".assist-notice-remote")).toHaveCount(1);
    await expect(notice(page).locator(".assist-notice-local")).toHaveCount(0);

    // The focus starts on Cancel where the data would leave the machine.
    await page.keyboard.press("Enter");
    await expect(notice(page)).toHaveCount(0);
    expect(runs).toEqual([]);
  });
});
