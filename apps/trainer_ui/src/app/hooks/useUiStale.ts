// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useEffect, useState } from "react";
import { isUiStale, UI_STALE_EVENT } from "../uiBuild";

/**
 * True once this page is found to be an older build than the server serves.
 *
 * Checked on load, every minute, whenever the tab comes back into view, and
 * by anything else that calls isUiStale (the training start does, right
 * before it sends the form). Once stale it stays stale: only a reload fixes it.
 */
export function useUiStale(intervalMs = 60_000): boolean {
  const [stale, setStale] = useState(false);
  useEffect(() => {
    let cancelled = false;
    const check = () => {
      void isUiStale().then((s) => {
        if (s && !cancelled) setStale(true);
      });
    };
    const onStale = () => setStale(true);
    const onVisible = () => {
      if (document.visibilityState === "visible") check();
    };
    check();
    const timer = window.setInterval(check, intervalMs);
    window.addEventListener(UI_STALE_EVENT, onStale);
    window.addEventListener("focus", check);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      window.removeEventListener(UI_STALE_EVENT, onStale);
      window.removeEventListener("focus", check);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [intervalMs]);
  return stale;
}
