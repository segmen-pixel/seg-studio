// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { test, expect, request as pwRequest, type APIRequestContext } from "@playwright/test";
import { API, SCRATCH_PREFIX, dropScratchProjects, largePng, makeScratchProject } from "./helpers/scratch-project";

/**
 * SAM embedding cache regression test.
 *
 * Bug: The SAM predictor holds only ONE image's embedding at a time, but the
 * old cache stored a `True` flag per image path. When switching between images
 * of different sizes (e.g. 1280x960 → 2048x2048), the cache
 * incorrectly reported "already loaded" and skipped `set_image`, causing the
 * predictor to return masks at the wrong resolution and coordinates.
 *
 * This test calls the SAM API directly (via Playwright's request context) to
 * verify that masks always match the target image dimensions, even after
 * switching between projects with different image sizes. The two sizes are
 * made here: the seed pictures are all 64x64, and with two of one size the
 * test passed whether the cache was right or not.
 */

/** 64x64 seed pictures (global-setup). */
const SEED_PROJECT = "zz-e2e-seed-1";
const OTHER = "sam-sizes";
const OTHER_SIZE: [number, number] = [1280, 960];

type ImageInfo = {
  projectId: string;
  projectName: string;
  itemId: string;
  width: number;
  height: number;
};

/** The first picture of the project called `name`, or null when there is none. */
async function firstImage(request: APIRequestContext, name: string): Promise<ImageInfo | null> {
  const projects = (await (await request.get(`${API}/projects`)).json()) as { id: string; name: string }[];
  const proj = projects.find((p) => p.name === name);
  if (!proj) return null;
  const annRes = await request.get(`${API}/projects/${proj.id}/datasets/annotate`);
  if (!annRes.ok()) return null;
  const items: { id: string; width: number; height: number }[] = (await annRes.json()).items ?? [];
  const item = items[0];
  if (!item || !(item.width > 0 && item.height > 0)) return null;
  return { projectId: proj.id, projectName: proj.name, itemId: item.id, width: item.width, height: item.height };
}

/** Call SAM predict and return the decoded mask dimensions. */
async function samPredict(
  request: APIRequestContext,
  projectId: string,
  itemId: string,
  point: [number, number],
  model = "mobile_sam",
): Promise<{ maskWidth: number; maskHeight: number; score: number; timeMs: number }> {
  const res = await request.post(
    `${API}/projects/${projectId}/datasets/annotate/${itemId}/sam-segment`,
    {
      data: {
        points: [point],
        labels: [1],
        model,
      },
      timeout: 60_000,
    },
  );
  expect(res.ok(), `SAM API returned ${res.status()}`).toBe(true);
  const body = await res.json();

  // Decode mask PNG to get dimensions
  // Use a data URI trick: fetch the base64 PNG and check the PNG header for dimensions
  const maskB64: string = body.mask;
  const maskBytes = Buffer.from(maskB64, "base64");

  // PNG header: bytes 16-19 = width (big-endian), bytes 20-23 = height (big-endian)
  // (after 8-byte signature + 4-byte chunk length + 4-byte "IHDR")
  const maskWidth = maskBytes.readUInt32BE(16);
  const maskHeight = maskBytes.readUInt32BE(20);

  return { maskWidth, maskHeight, score: body.score, timeMs: body.predict_time_ms };
}

test.describe("SAM Embedding Cache", () => {
  let ctx: APIRequestContext;

  test.beforeAll(async () => {
    ctx = await pwRequest.newContext();
    await makeScratchProject(ctx, OTHER, [{ name: "wide.png", png: largePng(0, ...OTHER_SIZE) }]);
  });

  test.afterAll(async () => {
    await dropScratchProjects(ctx, SCRATCH_PREFIX + OTHER);
    await ctx.dispose();
  });

  test("mask dimensions match image after switching between projects", async ({ request }) => {
    const imgA = await firstImage(request, SEED_PROJECT);
    test.skip(!imgA, `no ${SEED_PROJECT} picture (seeding failed)`);
    const imgB = await firstImage(request, SCRATCH_PREFIX + OTHER);
    expect(imgB, "the scratch picture made in beforeAll").not.toBeNull();
    const [a, b] = [imgA!, imgB!];
    expect([b.width, b.height], "the second picture is the size made for it").toEqual(OTHER_SIZE);
    expect([a.width, a.height], "the two pictures differ in size").not.toEqual([b.width, b.height]);

    console.log(
      `Testing SAM cache: A=${a.projectName} (${a.width}x${a.height}), ` +
      `B=${b.projectName} (${b.width}x${b.height})`,
    );

    const centerA: [number, number] = [Math.floor(a.width / 2), Math.floor(a.height / 2)];
    const centerB: [number, number] = [Math.floor(b.width / 2), Math.floor(b.height / 2)];

    // Step 1: SAM predict on Image A
    const r1 = await samPredict(request, a.projectId, a.itemId, centerA);
    expect(r1.maskWidth, "First call: mask width must match image A").toBe(a.width);
    expect(r1.maskHeight, "First call: mask height must match image A").toBe(a.height);
    console.log(`  A first:  mask=${r1.maskWidth}x${r1.maskHeight}, score=${r1.score}, ${r1.timeMs}ms`);

    // Step 2: SAM predict on Image B (different project/size)
    const r2 = await samPredict(request, b.projectId, b.itemId, centerB);
    expect(r2.maskWidth, "Second call: mask width must match image B").toBe(b.width);
    expect(r2.maskHeight, "Second call: mask height must match image B").toBe(b.height);
    console.log(`  B:        mask=${r2.maskWidth}x${r2.maskHeight}, score=${r2.score}, ${r2.timeMs}ms`);

    // Step 3: SAM predict on Image A again (THIS is where the bug manifested)
    // With the old buggy cache, the predictor still had B's embedding,
    // returning a mask at B's dimensions instead of A's.
    const r3 = await samPredict(request, a.projectId, a.itemId, centerA);
    expect(r3.maskWidth, "Third call (back to A): mask width must match image A, NOT image B").toBe(a.width);
    expect(r3.maskHeight, "Third call (back to A): mask height must match image A, NOT image B").toBe(a.height);
    console.log(`  A second: mask=${r3.maskWidth}x${r3.maskHeight}, score=${r3.score}, ${r3.timeMs}ms`);
  });

  test("multi-click on same image reuses embedding (no re-encode)", async ({ request }) => {
    // A seed picture, not whichever project the server lists first.
    const img = await firstImage(request, SEED_PROJECT);
    test.skip(!img, `no ${SEED_PROJECT} picture (seeding failed)`);
    const { projectId: pid, itemId, width, height } = img!;

    // First click (cold — includes set_image)
    const r1 = await samPredict(request, pid, itemId, [width / 4, height / 4]);
    expect(r1.maskWidth).toBe(width);

    // Second click on same image (should reuse embedding — faster)
    const r2 = await samPredict(request, pid, itemId, [width * 3 / 4, height * 3 / 4]);
    expect(r2.maskWidth).toBe(width);
    expect(r2.maskHeight).toBe(height);

    console.log(`  Cold: ${r1.timeMs}ms, Warm: ${r2.timeMs}ms`);
    // Warm call should be faster (no set_image), but we only assert correctness
  });
});
