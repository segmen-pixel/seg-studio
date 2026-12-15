// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * A results tab put back by a reload starts at the run's own operating point,
 * the one the run list's Results button gives it.
 *
 * The tab mounts with its run id before the shared run list has been fetched.
 * The run's inference_threshold and inference_min_area used to be applied on
 * the run id alone, so the lookup found no run and the restored tab sat at 0%
 * -- showing, and counting, every pixel above zero -- until it was closed and
 * opened again. The run list is answered with known values so the test knows
 * what to expect, and held back after the reload so it lands after the tab
 * does, as it can on any machine.
 */
import type { Page } from "@playwright/test";
import { test, expect } from "../fixtures/base.fixture";
import { waitForApi, selectProjectByName, switchTab, SEL } from "../helpers";

const THRESHOLD_PCT = 42;
const MIN_AREA = 7;
const RUNS_URL = /\/api\/v1\/projects\/[^/]+\/train\/runs(\?.*)?$/;

/** Answer the run list with this test's defaults on every finished run, after `hold.ms`. */
async function serveRunDefaults(page: Page, hold: { ms: number }): Promise<void> {
  await page.route(RUNS_URL, async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const res = await route.fetch();
    const runs = (await res.json()) as Array<Record<string, unknown>>;
    for (const run of runs) {
      if (run.status === "completed" && run.has_model) {
        run.inference_threshold = THRESHOLD_PCT / 100;
        run.inference_min_area = MIN_AREA;
      }
    }
    if (hold.ms > 0) await new Promise((r) => setTimeout(r, hold.ms));
    await route.fulfill({ response: res, json: runs });
  });
}

test.describe("Results tab restored by a reload", () => {
  test("takes the run's threshold and size filter, and keeps a value moved after", async ({ page }) => {
    const hold = { ms: 0 };
    await serveRunDefaults(page, hold);
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, "zz-e2e-seed-2");

    await switchTab(page, "training");
    const openResults = page.getByRole("button", { name: /結果を見る|Results/ }).first();
    if (!(await openResults.isVisible({ timeout: 5_000 }).catch(() => false))) {
      test.skip(true, "No completed training run — cannot open results");
      return;
    }
    await openResults.click();

    const panel = page.locator(".tab-panel.active");
    const slider = panel.getByTestId("confidence-slider");
    const minArea = panel.getByTestId("min-area-input");
    await expect(panel.locator(SEL.resultsLayout)).toBeVisible({ timeout: 10_000 });
    // Opened from the run list, where the list is already loaded.
    await expect(slider).toHaveValue(String(THRESHOLD_PCT), { timeout: 10_000 });
    await expect(minArea).toHaveValue(String(MIN_AREA));

    // Reload with the tab still open; the run list arrives after the tab.
    hold.ms = 1_500;
    await page.reload();
    await waitForApi(page);
    await expect(page.locator(SEL.tabResult).first()).toBeVisible({ timeout: 15_000 });
    await expect(panel.locator(SEL.resultsLayout)).toBeVisible({ timeout: 15_000 });
    await expect(slider).toHaveValue(String(THRESHOLD_PCT), { timeout: 15_000 });
    await expect(minArea).toHaveValue(String(MIN_AREA));

    // A value the user moves is theirs: the run list is polled, and the next
    // copy of the same run must not put the default back.
    // Arrow keys, as a hand on the slider would: they go through the
    // browser's own input event, which React's onChange listens to.
    hold.ms = 0;
    const moved = String(THRESHOLD_PCT + 3);
    for (let i = 0; i < 3; i++) await slider.press("ArrowRight");
    await expect(slider).toHaveValue(moved);
    const refetched = page.waitForResponse(
      (r) => RUNS_URL.test(r.url()) && r.request().method() === "GET",
    );
    await switchTab(page, "projects");
    await refetched;
    await page.locator(SEL.tabResult).first().click();
    await expect(panel.locator(SEL.resultsLayout)).toBeVisible({ timeout: 10_000 });
    await expect(slider).toHaveValue(moved);
    await expect(minArea).toHaveValue(String(MIN_AREA));
  });
});
