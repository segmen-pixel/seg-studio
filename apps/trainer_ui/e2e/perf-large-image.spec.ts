// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { test, expect, request as pwRequest, type APIRequestContext } from "@playwright/test";
import { SEL, selectProjectByName, switchTab, waitForApi } from "./helpers";
import { API, SCRATCH_PREFIX, dropScratchProjects, largePng, makeScratchProject } from "./helpers/scratch-project";

/**
 * A brush stroke on a camera-sized picture, then the next picture: the stroke
 * is saved as a mark, and the picture is not shown as OK.
 *
 * Two 4000x3000 pictures of its own: the seed pictures are 64x64, and it used
 * to paint on whichever project listed first -- a real one, on a dev server.
 */
const SUFFIX = "large-brush";
const NAME = SCRATCH_PREFIX + SUFFIX;
let ctx: APIRequestContext;
let projectId = "";

test.beforeAll(async () => {
  test.setTimeout(180_000);
  ctx = await pwRequest.newContext();
  projectId = (await makeScratchProject(ctx, SUFFIX, [
    { name: "large-01.png", png: largePng(0) },
    { name: "large-02.png", png: largePng(1) },
  ])).id;
});

test.afterAll(async () => {
  await dropScratchProjects(ctx, NAME);
  await ctx.dispose();
});

type Annotation = { hasMask?: boolean; hasForeground?: boolean; markedClean?: boolean };

async function annotationOf(request: APIRequestContext, itemId: string): Promise<Annotation | null> {
  const res = await request.get(`${API}/projects/${projectId}/datasets/annotate`);
  if (!res.ok()) return null;
  const items: Array<{ id: string; annotation?: Annotation }> = (await res.json()).items ?? [];
  return items.find((i) => i.id === itemId)?.annotation ?? null;
}

test("large image: brush mark → switch → saved as a mark, no false OK", async ({ page, request }) => {
  test.setTimeout(120_000);
  page.on("console", (msg) => {
    const text = msg.text();
    if (text.includes("[DEBUG]") || text.includes("[PERF]")) console.log(text);
  });

  await page.goto("/");
  await waitForApi(page);
  await selectProjectByName(page, NAME);
  await switchTab(page, "annotate");

  const items = page.locator(SEL.imageListItem);
  await expect(items).toHaveCount(2, { timeout: 20_000 });
  await items.first().click();
  await expect(page.locator(SEL.canvasStack)).toBeVisible({ timeout: 30_000 });
  await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 30_000 });
  const before = await annotationOf(request, "large-01");
  expect(before, "the picture is in the annotate index").not.toBeNull();
  expect(before!.hasForeground, "the picture starts unmarked").toBeFalsy();
  await expect(items.first().locator(".clean-badge")).toHaveCount(0);

  // Brush stroke on first image
  await page.keyboard.press("B");
  await page.waitForTimeout(300);
  const box = await page.locator(SEL.canvasStack).boundingBox();
  expect(box, "the canvas has a box to draw in").not.toBeNull();

  // Draw a thick stroke
  for (let row = 0; row < 5; row++) {
    await page.mouse.move(box!.x + box!.width * 0.3, box!.y + box!.height * 0.4 + row * 3);
    await page.mouse.down();
    for (let i = 0; i < 20; i++) {
      await page.mouse.move(
        box!.x + box!.width * 0.3 + i * 5,
        box!.y + box!.height * 0.4 + row * 3
      );
    }
    await page.mouse.up();
    await page.waitForTimeout(50);
  }

  // Press ArrowDown to switch to next image; leaving it saves the stroke.
  await page.keyboard.press("ArrowDown");
  await expect(items.nth(1)).toHaveClass(/active/, { timeout: 30_000 });
  await expect.poll(async () => (await annotationOf(request, "large-01"))?.hasForeground,
    { timeout: 30_000, message: "the stroke is saved as a mark" }).toBe(true);

  // THE CRITICAL ASSERTION
  expect((await annotationOf(request, "large-01"))?.markedClean, "not marked OK").toBeFalsy();
  await expect(items.first().locator(".clean-badge"), "First image should NOT have OK badge after brush marking")
    .toHaveCount(0);
});
