// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
/**
 * Throw-away projects, for specs that need pictures the seed projects do not
 * have: a camera-sized one, or two of different sizes.
 *
 * The projects tab lists the newest project first and several specs take the
 * first tile, so a project left behind becomes what they work on. A spec makes
 * one in beforeAll and drops it in afterAll; global-setup drops any that a
 * killed run left behind. Names under SCRATCH_PREFIX are reserved for this.
 */
import { expect, type APIRequestContext } from "@playwright/test";
import { encodePngRgb } from "./png";

export const API = "http://localhost:8002/api/v1";
export const SCRATCH_PREFIX = "zz-e2e-scratch-";

type Project = { id: string; name: string };

/** An RGB PNG, camera-sized unless told otherwise: gray, one dark rectangle placed by `variant` (0-2). */
export function largePng(variant: number, width = 4000, height = 3000): Buffer {
  const rgb = new Uint8Array(width * height * 3).fill(200 - variant * 10);
  const x0 = Math.floor(width * (0.2 + 0.1 * variant));
  const x1 = x0 + Math.floor(width / 5);
  const y0 = Math.floor(height * 0.3);
  const y1 = y0 + Math.floor(height / 4);
  for (let y = y0; y < y1; y++) rgb.fill(60, (y * width + x0) * 3, (y * width + x1) * 3);
  return encodePngRgb(width, height, rgb);
}

/** Delete the scratch project called `name`, or with no name every scratch project. */
export async function dropScratchProjects(ctx: APIRequestContext, name?: string): Promise<void> {
  const res = await ctx.get(`${API}/projects`);
  if (!res.ok()) return;
  for (const p of (await res.json()) as Project[]) {
    if (name ? p.name === name : p.name.startsWith(SCRATCH_PREFIX)) {
      const del = await ctx.delete(`${API}/projects/${p.id}`);
      if (!del.ok()) console.warn(`[e2e-scratch] delete ${p.name} -> ${del.status()}`);
    }
  }
}

/** Make SCRATCH_PREFIX + `suffix` afresh, holding these pictures. */
export async function makeScratchProject(
  ctx: APIRequestContext,
  suffix: string,
  pictures: Array<{ name: string; png: Buffer }>,
): Promise<Project> {
  const name = SCRATCH_PREFIX + suffix;
  await dropScratchProjects(ctx, name);
  const created = await ctx.post(`${API}/projects`, { data: { name } });
  expect(created.ok(), `create ${name} -> ${created.status()}`).toBe(true);
  const proj = (await created.json()) as Project;
  for (const p of pictures) {
    const up = await ctx.post(`${API}/projects/${proj.id}/datasets/annotate/upload`, {
      multipart: { files: { name: p.name, mimeType: "image/png", buffer: p.png } },
      timeout: 120_000,
    });
    expect(up.ok(), `upload ${p.name} -> ${up.status()}`).toBe(true);
  }
  return proj;
}
