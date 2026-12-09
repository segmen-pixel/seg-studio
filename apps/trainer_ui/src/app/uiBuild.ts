// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

/**
 * Whether this page is still the UI the server serves.
 *
 * A tab left open while the server is updated keeps running the old bundle.
 * Every API call still works, so nothing looks wrong -- but the old form's
 * defaults go to the new server, which takes them as chosen. That is how an
 * instance run started with a fixed 768 patch after the default had become
 * auto. Each build compiles its id into the bundle and writes the same id to
 * ui-build.json beside index.html (vite.config.mjs); comparing the two tells
 * the page it is out of date.
 *
 * The dev server has no ui-build.json (it answers with index.html), and any
 * failure to fetch or parse it counts as "not known stale": the check must
 * never block work on a network hiccup.
 */

export const UI_BUILD_FILE = "ui-build.json";
/** Fired on window when a check finds the page stale, so every listener can show it. */
export const UI_STALE_EVENT = "seg:ui-stale";

export async function fetchServedUiBuildId(): Promise<string | null> {
  try {
    const res = await fetch(new URL(UI_BUILD_FILE, document.baseURI).toString(), { cache: "no-store" });
    if (!res.ok) return null;
    const body: unknown = await res.json();
    const id = (body as { build_id?: unknown } | null)?.build_id;
    return typeof id === "string" && id ? id : null;
  } catch {
    return null;
  }
}

export async function isUiStale(): Promise<boolean> {
  const served = await fetchServedUiBuildId();
  const stale = served !== null && served !== __UI_BUILD_ID__;
  if (stale) window.dispatchEvent(new Event(UI_STALE_EVENT));
  return stale;
}
