// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * ? shows the label and results tabs' keys over the tab, and ? or Esc closes
 * the list. While it is up the tab's own keys wait, so a key pressed while
 * reading it does not act on the image behind. The other tabs have no list,
 * and ? typed into a text field stays a question mark.
 */
import type { Page } from "@playwright/test";
import { test, expect } from "../fixtures/base.fixture";
import { waitForApi, selectProjectByName, switchTab, SEL } from "../helpers";

const LIST = ".shortcut-panel";

/** The list's rows whose keys read exactly so, as "B" or "Shift+B". */
function rowFor(page: Page, keys: string) {
  const exact = new RegExp(`^${keys.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`);
  return page.locator(`${LIST} .shortcut-row`, { has: page.locator(".shortcut-keys", { hasText: exact }) });
}

async function blur(page: Page) {
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
}

test.describe("Shortcut list", () => {
  test("label tab: ? opens the list, the tab's keys wait, and ? or Esc closes it", async ({ page }) => {
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, "zz-e2e-seed-1");
    await switchTab(page, "annotate");
    await page.locator(SEL.imageListItem).first().click();
    await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 15_000 });
    await blur(page);
    await page.keyboard.press("b");
    const brush = page.locator(".brush-size-label").first();
    const b0 = Number(await brush.innerText());

    await page.keyboard.press("?");
    const list = page.locator(LIST);
    await expect(list).toBeVisible();
    await expect(list.locator("h2")).toHaveText(/ラベルのショートカット|Label tab shortcuts/);
    await expect(rowFor(page, "B")).toHaveCount(1);
    await expect(rowFor(page, "Shift+B")).toHaveCount(1);
    await expect(rowFor(page, process.platform === "darwin" ? "⌘+Z" : "Ctrl+Z")).toHaveCount(1);

    // Behind the list, ] leaves the brush as it was.
    await page.keyboard.press("]");
    await page.waitForTimeout(300);
    expect(Number(await brush.innerText())).toBe(b0);
    await page.keyboard.press("Escape");
    await expect(list).toHaveCount(0);
    await page.keyboard.press("]");
    await expect.poll(async () => Number(await brush.innerText())).toBeGreaterThan(b0);

    await page.keyboard.press("?");
    await expect(list).toBeVisible();
    await page.keyboard.press("?");
    await expect(list).toHaveCount(0);
  });

  test("results tab: ? opens the results tab's list", async ({ page }) => {
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, "zz-e2e-seed-2");
    let resultTab = page.locator(SEL.tabResult).first();
    if (!(await resultTab.isVisible({ timeout: 3_000 }).catch(() => false))) {
      await switchTab(page, "training");
      const openResults = page.getByRole("button", { name: /結果を見る|Results/ }).first();
      if (!(await openResults.isVisible({ timeout: 3_000 }).catch(() => false))) {
        test.skip(true, "No completed training run — cannot open results");
        return;
      }
      await openResults.click();
      resultTab = page.locator(SEL.tabResult).first();
    } else {
      await resultTab.click();
    }
    await expect(page.locator(SEL.resultsLayout)).toBeVisible({ timeout: 10_000 });
    await blur(page);

    await page.keyboard.press("?");
    const list = page.locator(LIST);
    await expect(list.locator("h2")).toHaveText(/結果のショートカット|Results tab shortcuts/);
    await expect(rowFor(page, "P")).toHaveCount(1);
    await expect(rowFor(page, "Space")).toHaveCount(1);
    await list.locator(".settings-header button").click();
    await expect(list).toHaveCount(0);
  });

  test("no list on the other tabs, and ? in a text field is typed", async ({ page }) => {
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, "zz-e2e-seed-1");
    await switchTab(page, "training");
    await blur(page);
    await page.keyboard.press("?");
    await page.waitForTimeout(300);
    await expect(page.locator(LIST)).toHaveCount(0);

    await switchTab(page, "annotate");
    // Any text field on the tab: one made for the test, so the check does not
    // hang on which fields the label tab happens to have.
    await page.evaluate(() => {
      const field = document.createElement("input");
      field.id = "e2e-question";
      document.querySelector(".tab-panel.active")!.appendChild(field);
      field.focus();
    });
    await page.keyboard.press("?");
    await expect(page.locator("#e2e-question")).toHaveValue("?");
    await expect(page.locator(LIST)).toHaveCount(0);
  });
});
