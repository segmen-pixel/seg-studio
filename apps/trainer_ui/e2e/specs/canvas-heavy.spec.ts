// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * @heavy — Large image and canvas-intensive tests.
 * These are slower and should run with limited parallelism.
 *
 * Three 4000x3000 pictures of its own: on the seed projects these ran on 64x64
 * pictures, and on a dev server on whichever project listed first.
 */
import { request as pwRequest, type APIRequestContext } from "@playwright/test";
import { test, expect } from "../fixtures/base.fixture";
import { waitForApi, selectProjectByName, switchTab, SEL } from "../helpers";
import { API, SCRATCH_PREFIX, dropScratchProjects, largePng, makeScratchProject } from "../helpers/scratch-project";

const SUFFIX = "canvas-heavy";
const NAME = SCRATCH_PREFIX + SUFFIX;

test.describe("Canvas Heavy (@heavy)", () => {
  let ctx: APIRequestContext;
  let projectId = "";

  test.beforeAll(async () => {
    test.setTimeout(180_000);
    ctx = await pwRequest.newContext();
    projectId = (await makeScratchProject(ctx, SUFFIX, [0, 1, 2].map((k) => (
      { name: `large-0${k + 1}.png`, png: largePng(k) })))).id;
  });

  test.afterAll(async () => {
    await dropScratchProjects(ctx, NAME);
    await ctx.dispose();
  });

  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, NAME);
    await switchTab(page, "annotate");
  });

  test("large image loads without timeout or crash", async ({ page, request }) => {
    // Arrange
    const items = (await (await request.get(`${API}/projects/${projectId}/datasets/annotate`)).json()).items ?? [];
    expect(items.map((i: { width: number; height: number }) => [i.width, i.height]),
      "the pictures are the size the test is about").toEqual([[4000, 3000], [4000, 3000], [4000, 3000]]);
    const images = page.locator(SEL.imageListItem);
    await expect(images).toHaveCount(3, { timeout: 20_000 });

    // Act: click first image and wait for canvas
    await images.first().click();

    // Assert: canvas loads within extended timeout
    await expect(page.locator(SEL.canvasStack)).toBeVisible({ timeout: 30_000 });
    await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 30_000 });
    await expect(images.first()).toHaveClass(/active/);
  });

  test("rapid image switching does not crash canvas", async ({ page }) => {
    // Arrange
    const images = page.locator(SEL.imageListItem);
    await expect(images).toHaveCount(3, { timeout: 20_000 });

    // Act: rapidly click through images
    for (let i = 0; i < 3; i++) {
      await images.nth(i).click();
    }

    // Assert: canvas is still functional (no crash), on the last one clicked
    await expect(page.locator(SEL.canvasStack)).toBeVisible({ timeout: 15_000 });
    await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 15_000 });
    await expect(images.nth(2)).toHaveClass(/active/);
  });
});
