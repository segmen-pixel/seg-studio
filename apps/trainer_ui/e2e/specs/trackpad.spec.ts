// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * A trackpad on the label and results tabs: a pinch zooms with the fingers,
 * two fingers move the image, and the mouse wheel still zooms in steps. The
 * events are dispatched as the browser sends them, from values recorded in
 * Chrome on a MacBook: a pinch is a wheel event with ctrlKey set while the
 * Control key is not down; two fingers send whole pixels with the old
 * wheelDelta at -3 times them; a mouse notch sends 4.000244 px with
 * wheelDelta 120. Ctrl and the mouse wheel, with the key held, still set the
 * label tab's brush size.
 */
import { request as pwRequest, type Locator } from "@playwright/test";
import { test, expect } from "../fixtures/base.fixture";
import { waitForApi, selectProjectByName, switchTab, SEL } from "../helpers";
import { SCRATCH_PREFIX, dropScratchProjects, largePng, makeScratchProject } from "../helpers/scratch-project";

const SCRATCH = SCRATCH_PREFIX + "trackpad";
/** The handlers' zoom factor for one pinch event of this delta. */
const pinchFactor = (deltaY: number) => Math.exp(-deltaY * 0.01);

type Wheel = { deltaX?: number; deltaY: number; ctrlKey?: boolean; wheelDeltaX?: number; wheelDeltaY?: number };
const PINCH_IN: Wheel = { deltaY: -30, ctrlKey: true, wheelDeltaY: 120 };
const PINCH_OUT: Wheel = { deltaY: 30, ctrlKey: true, wheelDeltaY: 120 };
const TWO_FINGERS: Wheel = { deltaX: 12, deltaY: -9, wheelDeltaX: -36, wheelDeltaY: 27 };
const MOUSE_NOTCH_OUT: Wheel = { deltaY: 4.000244, wheelDeltaY: -120 };

type View = { x: number; y: number; s: number };

/** Where an image viewport draws: its offset and scale; NaNs while it is not up. */
function viewOf(stack: Locator): Promise<View> {
  return stack.evaluate((el) => {
    const t = (el.querySelector(".canvas-inner") as HTMLElement | null)?.style.transform ?? "";
    const m = t.match(/translate\(([-\d.e]+)px,\s*([-\d.e]+)px\)\s*scale\(([-\d.e]+)\)/);
    return m ? { x: Number(m[1]), y: Number(m[2]), s: Number(m[3]) } : { x: Number.NaN, y: Number.NaN, s: Number.NaN };
  });
}

/** The view once it stops moving: the first fit lands after the image loads. */
async function settledView(stack: Locator): Promise<View> {
  let last = "";
  let view: View = { x: Number.NaN, y: Number.NaN, s: Number.NaN };
  await expect.poll(async () => {
    view = await viewOf(stack);
    const key = JSON.stringify(view);
    const settled = view.s > 0 && key === last;
    last = key;
    return settled;
  }, { timeout: 10_000, intervals: [300] }).toBe(true);
  return view;
}

/** One wheel event at the middle of the viewport, as the browser sends it; true when its default was prevented. */
function wheel(stack: Locator, w: Wheel): Promise<boolean> {
  return stack.evaluate((el, w) => {
    const r = el.getBoundingClientRect();
    const x = r.left + r.width / 2;
    const y = r.top + r.height / 2;
    const target = document.elementFromPoint(x, y) ?? el;
    const event = new WheelEvent("wheel", {
      deltaX: w.deltaX ?? 0, deltaY: w.deltaY, deltaMode: 0, ctrlKey: Boolean(w.ctrlKey),
      clientX: x, clientY: y, bubbles: true, cancelable: true,
    });
    // The old wheelDelta, which the browser fills in from the device.
    for (const k of ["wheelDeltaX", "wheelDeltaY"] as const) {
      if (w[k] !== undefined) Object.defineProperty(event, k, { value: w[k] });
    }
    return !target.dispatchEvent(event);
  }, w);
}

test.describe("Trackpad", () => {
  test.beforeAll(async () => {
    const ctx = await pwRequest.newContext();
    try {
      // Small enough for the plain canvas (not the tiled viewer), large enough to fit below the 6x cap.
      await makeScratchProject(ctx, "trackpad", [{ name: "trackpad-01.png", png: largePng(0, 800, 600) }]);
    } finally {
      await ctx.dispose();
    }
  });

  test.afterAll(async () => {
    const ctx = await pwRequest.newContext();
    try {
      await dropScratchProjects(ctx, SCRATCH);
    } finally {
      await ctx.dispose();
    }
  });

  test("label tab: pinch zooms, two fingers move, the wheel steps, Ctrl and the wheel set the brush", async ({ page }) => {
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, SCRATCH);
    await switchTab(page, "annotate");
    await page.locator(SEL.imageListItem).first().click();
    await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 15_000 });
    await page.keyboard.press("b");
    const stack = page.locator(`${SEL.annotateLayout} ${SEL.canvasStack}`);
    const brush = page.locator(".brush-size-label").first();
    const v0 = await settledView(stack);
    const b0 = Number(await brush.innerText());

    expect(await wheel(stack, PINCH_IN)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).s).toBeCloseTo(Math.min(6, v0.s * pinchFactor(-30)), 3);
    expect(Number(await brush.innerText())).toBe(b0);

    const v1 = await viewOf(stack);
    expect(await wheel(stack, TWO_FINGERS)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).x).toBeCloseTo(v1.x - 12, 3);
    const v2 = await viewOf(stack);
    expect(v2.y).toBeCloseTo(v1.y + 9, 3);
    expect(v2.s).toBeCloseTo(v1.s, 6);

    expect(await wheel(stack, MOUSE_NOTCH_OUT)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).s).toBeCloseTo(Math.max(0.25, v2.s * 0.9), 3);

    const v3 = await viewOf(stack);
    const box = await stack.boundingBox();
    if (!box) throw new Error("label viewport not laid out");
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.keyboard.down("Control");
    await page.mouse.wheel(0, -100);
    await page.keyboard.up("Control");
    await expect.poll(async () => Number(await brush.innerText())).toBeGreaterThan(b0);
    expect((await viewOf(stack)).s).toBeCloseTo(v3.s, 6);
  });

  test("results tab: pinch zooms the image and not the page, two fingers move, the wheel steps", async ({ page }) => {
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
    const items = page.locator(`${SEL.resultsLayout} .side-panel .card.list-item-flat`);
    if ((await items.count()) === 0) {
      test.skip(true, "No images in results");
      return;
    }
    await items.first().click();
    const stack = page.locator(`${SEL.resultsLayout} ${SEL.canvasStack}`);
    const v0 = await settledView(stack);

    // Out, so the 64 px seed, fitted large, is not held at the 10x cap.
    expect(await wheel(stack, PINCH_OUT)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).s).toBeCloseTo(Math.max(0.1, Math.min(10, v0.s * pinchFactor(30))), 3);

    const v1 = await viewOf(stack);
    expect(await wheel(stack, TWO_FINGERS)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).x).toBeCloseTo(v1.x - 12, 3);
    const v2 = await viewOf(stack);
    expect(v2.y).toBeCloseTo(v1.y + 9, 3);
    expect(v2.s).toBeCloseTo(v1.s, 6);

    expect(await wheel(stack, MOUSE_NOTCH_OUT)).toBe(true);
    await expect.poll(async () => (await viewOf(stack)).s).toBeCloseTo(Math.max(0.1, v2.s / 1.15), 3);
  });
});
