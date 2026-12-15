// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * The label tab stays mounted behind the other tabs, and its shortcuts listen
 * on the window. They must act only while that tab is in front. Delete on the
 * training tab used to clear the image open on the label tab, and its autosave
 * wrote the empty mask to the server as soon as the label tab was in front
 * again; O, L, F, + and - never reached the results tab, whose own keys give
 * way to a key already handled.
 *
 * DESTRUCTIVE whenever that comes back, so it runs inside its own throwaway
 * project created through the API, as class-clear-refresh does.
 */
import { request as pwRequest, type APIRequestContext, type Page } from "@playwright/test";
import { test, expect } from "../fixtures/base.fixture";
import { waitForApi, selectProjectByName, switchTab, SEL } from "../helpers";
import { SEED_IMAGES, seedMask } from "../helpers/seed-assets";

const API = "http://localhost:8002/api/v1";
const SCRATCH = "zz-e2e-keys-scratch";
const ITEM = "seed-01";

/** Opaque pixels on the mask overlay canvas; -1 when the canvas is not up. */
function overlayPixelCount(page: Page): Promise<number> {
  return page.evaluate(() => {
    const canvas = document.querySelectorAll(
      ".canvas-inner canvas",
    )[1] as HTMLCanvasElement | undefined;
    if (!canvas || canvas.width === 0) return -1;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return -1;
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    let n = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i]! > 0) n += 1;
    return n;
  });
}

async function classIdsOf(
  request: APIRequestContext, pid: string, itemId: string,
): Promise<number[]> {
  const res = await request.get(`${API}/projects/${pid}/datasets/annotate`);
  if (!res.ok()) return [];
  const items = ((await res.json()) as { items?: Array<{ id: string; annotation?: { classIds?: number[] } }> }).items ?? [];
  return items.find((it) => it.id === itemId)?.annotation?.classIds ?? [];
}

/** Create (or reuse) the scratch project and paint a fresh class-1 mask. */
async function ensureScratchProject(request: APIRequestContext): Promise<string> {
  const projects = (await (await request.get(`${API}/projects`)).json()) as Array<{ id: string; name: string }>;
  let pid = projects.find((p) => p.name === SCRATCH)?.id;
  if (!pid) {
    const created = await request.post(`${API}/projects`, { data: { name: SCRATCH } });
    expect(created.ok()).toBeTruthy();
    pid = ((await created.json()) as { id: string }).id;
  }
  const index = await (await request.get(`${API}/projects/${pid}/datasets/annotate`)).json() as { items?: Array<{ id: string }> };
  if (!(index.items ?? []).some((it) => it.id === ITEM)) {
    const up = await request.post(`${API}/projects/${pid}/datasets/annotate/upload`, {
      multipart: { files: { name: `${ITEM}.png`, mimeType: "image/png", buffer: Buffer.from(SEED_IMAGES[`${ITEM}.png`]!, "base64") } },
    });
    expect(up.ok()).toBeTruthy();
  }
  await request.put(`${API}/projects/${pid}/classes`, {
    data: {
      version: 1, ignore_index: 255,
      classes: [
        { id: 0, name: "background", color: [0, 0, 0], active: true },
        { id: 1, name: "class1", color: [255, 0, 0], active: true },
      ],
      next_class_id: 2,
    },
  });
  const put = await request.put(
    `${API}/projects/${pid}/datasets/annotate/masks/${ITEM}.png?raw=1&w=64&h=64`,
    { headers: { "content-type": "application/octet-stream" }, data: Buffer.from(seedMask()) },
  );
  expect(put.ok()).toBeTruthy();
  // The UI reads the annotate index once at project open: wait for the PUT.
  await expect.poll(() => classIdsOf(request, pid!, ITEM), { timeout: 10_000 }).toContain(1);
  return pid;
}

test.describe("Label tab keys on another tab", () => {
  test.afterAll(async () => {
    // Best-effort cleanup; the zz- name keeps a leftover harmless.
    const ctx = await pwRequest.newContext();
    try {
      const projects = (await (await ctx.get(`${API}/projects`)).json()) as Array<{ id: string; name: string }>;
      const pid = projects.find((p) => p.name === SCRATCH)?.id;
      if (pid) await ctx.delete(`${API}/projects/${pid}`).catch(() => {});
    } finally {
      await ctx.dispose();
    }
  });

  test("Delete on another tab leaves the label tab's image alone", async ({ page, request }) => {
    const pid = await ensureScratchProject(request);
    await page.goto("/");
    await waitForApi(page);
    await selectProjectByName(page, SCRATCH);
    await switchTab(page, "annotate");
    await page.locator(SEL.imageListItem).filter({ hasText: ITEM }).first().click();
    await expect(page.locator(SEL.annotatorBusyOverlay)).toHaveCount(0, { timeout: 15_000 });
    await expect(page.locator(SEL.headerProjectName)).toContainText(SCRATCH);
    await expect.poll(() => overlayPixelCount(page), { timeout: 10_000 }).toBeGreaterThan(0);

    await switchTab(page, "training");
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await page.keyboard.press("Delete");
    await page.keyboard.press("Backspace");
    // The cleared mask reached the server once the label tab was in front
    // again, so look after coming back, past the autosave debounce.
    await switchTab(page, "annotate");
    await page.waitForTimeout(1500);
    expect(await classIdsOf(request, pid, ITEM)).toContain(1);
    await expect.poll(() => overlayPixelCount(page), { timeout: 10_000 }).toBeGreaterThan(0);

    // In front, the same key still clears, so the keys are not just gone.
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await page.keyboard.press("Delete");
    await expect.poll(() => overlayPixelCount(page), { timeout: 10_000 }).toBe(0);
  });
});
