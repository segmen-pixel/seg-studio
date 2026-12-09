// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { test, expect, type APIRequestContext, type Locator, type Page } from "@playwright/test";
import { SEED_IMAGES } from "./helpers/seed-assets";

// Must stay on the same origin as playwright.config.ts baseURL — the seeded
// storageState (tutorial suppression) is origin-scoped, and 127.0.0.1 and
// localhost are different origins.
const BASE = "http://localhost:8002";

test.describe("Live Inspection tab", () => {
  test("tab exists and renders session controls", async ({ page }) => {
    await page.goto(`${BASE}/ui/`, { waitUntil: "networkidle" });

    // Wait for app to load
    await page.waitForSelector(".tabs.tabs-fixed", { timeout: 15000 });

    // Find the inspect tab
    const inspectTab = page.locator(".tabs.tabs-fixed > button", { hasText: /ライブ検査|Live Inspect/ });
    await expect(inspectTab).toBeVisible({ timeout: 5000 });

    // Click inspect tab
    await inspectTab.click();

    // Should show session controls (either "モデルを選択" or "プロジェクトを選択")
    const panel = page.locator(".tab-panel.active");
    await expect(panel).toBeVisible();

    // Check for inspect container or empty message
    const hasContent = await page.locator(".inspect-container, .inspect-empty").count();
    expect(hasContent).toBeGreaterThan(0);
  });

  test("the camera's place is up to 70% of the window at every display size", async ({ page }) => {
    await page.goto(`${BASE}/ui/`, { waitUntil: "networkidle" });
    await page.waitForSelector(".tabs.tabs-fixed", { timeout: 15000 });
    await page.locator(".tabs.tabs-fixed > button", { hasText: /ライブ検査|Live Inspect/ }).click();
    const idle = page.locator(".tab-panel.active .inspect-preview-idle");
    await expect(idle).toBeVisible();
    const windowHeight = page.viewportSize()!.height;
    for (const size of ["small", "medium", "large"]) {
      await setDisplaySize(page, size);
      // Held to 70vh inside the app drawn at the display size's zoom, it came out at 60% at Medium.
      expect(Math.abs((await boxOf(idle)).height - 0.7 * windowHeight), size).toBeLessThan(3);
    }
  });

  // Starting a session needs a camera, which the E2E box does not have. The
  // test that stood here looked for a session row the tab no longer renders,
  // found none, and passed having done nothing; the inference it named is
  // checked below, through File Inspect.
});


test.describe("File Inspect tab", () => {
  test("tab exists and asks for a model, then pictures", async ({ page }) => {
    await page.goto(`${BASE}/ui/`, { waitUntil: "networkidle" });
    await page.waitForSelector(".tabs.tabs-fixed", { timeout: 15000 });
    const fileTab = page.locator(".tabs.tabs-fixed > button", { hasText: /ファイル検査|File Inspect/ });
    await expect(fileTab).toBeVisible({ timeout: 5000 });
    await fileTab.click();
    const panel = page.locator(".tab-panel.active");
    await expect(panel.locator(".inspect-preview-file")).toBeVisible();
    await expect(panel.locator(".inspect-topbar-center button", { hasText: /画像ロード|Load images/ })).toBeVisible();
  });

  test("a picture is checked with a finished model and shown with its verdict", async ({ page, request }) => {
    const { panel, body } = await inspectSeedPicture(page, request);

    // The list, the viewer and the picture's details all show what came back.
    const item = panel.locator(".inspect-file-item");
    await expect(item).toHaveCount(1);
    await expect(item.locator(".inspect-file-name")).toHaveText("seed-01.png");
    await expect(item.locator(".inspect-badge")).toHaveText(body.judgement);
    await expect(panel.locator(".inspect-preview-badge .inspect-badge")).toHaveText(body.judgement);
    await expect(panel.locator(".inspect-file-image")).toBeVisible();
    await expect(panel.locator(".inspect-side-row", { hasText: /64×64/ })).toHaveCount(1);
  });

  test("the picture runs to the bottom of the panel at every display size", async ({ page, request }) => {
    const { panel } = await inspectSeedPicture(page, request);
    const image = panel.locator(".inspect-file-image");
    await expect(image).toBeVisible();
    for (const size of ["small", "medium", "large"]) {
      await setDisplaySize(page, size);
      const [c, l, p, i] = await Promise.all([
        panel.locator(".inspect-container"),
        panel.locator(".inspect-preview-layout"),
        panel.locator(".inspect-file-center > .inspect-preview"),
        image,
      ].map(boxOf));
      // Held to 70vh, the picture left 150 px and more of empty panel under it here.
      expect(c.y + c.height - (l.y + l.height), `${size}: panel under the columns`).toBeLessThan(16);
      expect(l.y + l.height - (p.y + p.height), `${size}: column under the picture`).toBeLessThan(2);
      expect(p.height - i.height, `${size}: picture short of its frame`).toBeLessThan(4);
    }

    // The detail table takes at most 40% of the column, and the picture keeps the rest.
    await panel.locator('button.bottom-icon[title="確信度・クラス・面積・BBox"], button.bottom-icon[title="Confidence / class / area / bbox"]').click();
    const detail = panel.locator(".inspect-file-detail");
    await expect(detail).toBeVisible();
    const [column, p, d] = await Promise.all([panel.locator(".inspect-file-center"), panel.locator(".inspect-file-center > .inspect-preview"), detail].map(boxOf));
    expect(d.height).toBeLessThanOrEqual(0.4 * column.height + 1);
    expect(p.height).toBeGreaterThan(0.5 * column.height);
  });
});

/** File Inspect with seed-01.png checked by the trained fixture run global-setup makes on zz-e2e-seed-2. */
async function inspectSeedPicture(page: Page, request: APIRequestContext) {
  const API = `${BASE}/api/v1`;
  const projects = (await (await request.get(`${API}/projects`)).json()) as Array<{ id: string; name: string }>;
  const seed = projects.find((p) => p.name === "zz-e2e-seed-2");
  const runs = seed
    ? ((await (await request.get(`${API}/projects/${seed.id}/train/runs`)).json()) as Array<{ run_id: string; status: string }>)
    : [];
  const run = runs.find((r) => r.status === "completed");
  test.skip(!seed || !run, "no trained fixture run (the GPU was busy when global-setup ran)");

  await page.goto(`${BASE}/ui/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".tabs.tabs-fixed", { timeout: 15000 });
  await page.locator(".tabs.tabs-fixed > button", { hasText: /ファイル検査|File Inspect/ }).click();
  const panel = page.locator(".tab-panel.active");
  const [projectSelect, runSelect] = [panel.locator(".inspect-topbar-left select").nth(0),
                                      panel.locator(".inspect-topbar-left select").nth(1)];
  await projectSelect.selectOption(seed!.id);
  await expect(runSelect.locator(`option[value="${run!.run_id}"]`)).toHaveCount(1, { timeout: 10_000 });
  await runSelect.selectOption(run!.run_id);

  const inferred = page.waitForResponse((r) => r.url().endsWith("/v2/infer") && r.request().method() === "POST");
  await panel.locator("input[type='file']").setInputFiles({
    name: "seed-01.png", mimeType: "image/png", buffer: Buffer.from(SEED_IMAGES["seed-01.png"]!, "base64"),
  });
  const res = await inferred;
  expect(res.ok(), `/v2/infer -> ${res.status()}`).toBe(true);
  const body = (await res.json()) as { frame_id: string; judgement: string };
  expect(body.frame_id).toBe("seed-01.png");
  expect(["OK", "NG"]).toContain(body.judgement);
  return { panel, body };
}

/** The display size is CSS alone, the root's data-ui-size, which is what the setting sets. */
async function setDisplaySize(page: Page, size: string) {
  await page.evaluate((s) => { document.documentElement.dataset.uiSize = s; }, size);
}

async function boxOf(locator: Locator) {
  const box = await locator.boundingBox();
  if (!box) throw new Error(`${locator} is not laid out`);
  return box;
}
