// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useEffect, useRef } from "react";
import { useI18n, type TranslationKey } from "../../i18n";
import { SHORTCUTS, type ShortcutScreen } from "../shortcuts";

const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.userAgent);

type ShortcutListProps = {
  /** The tab whose keys are shown; null while the list is closed. */
  screen: ShortcutScreen | null;
  onClose: () => void;
};

/** The label or results tab's keys, over the tab. ? opens it (App), and ? or Esc closes it. */
export default function ShortcutList({ screen, onClose }: ShortcutListProps) {
  const { t } = useI18n();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!screen) return;
    const before = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    // The tab's own keys wait while the list is up: B or Delete pressed while
    // reading it would act on the image behind. Keys with Ctrl, ⌘ or Alt pass,
    // so Ctrl+S still saves rather than open the browser's Save page.
    function onKey(event: KeyboardEvent) {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      event.stopPropagation();
      if (event.key === "Escape" || event.key === "?") {
        event.preventDefault();
        onClose();
      }
    }
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      before?.focus();
    };
  }, [screen, onClose]);

  if (!screen) return null;
  const title = t(screen === "label" ? "shortcuts.title.label" : "shortcuts.title.results");
  return (
    <div className="settings-overlay" onClick={onClose}>
      <div className="shortcut-panel" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => e.stopPropagation()}>
        <div className="settings-header">
          <h2>{title}</h2>
          <button ref={closeRef} className="ghost" onClick={onClose} aria-label={t("common.close")}>×</button>
        </div>
        <div className="shortcut-groups">
          {SHORTCUTS[screen].map((group) => (
            <section key={group.title} className="shortcut-group">
              <h3>{t(group.title)}</h3>
              {group.items.map((item) => (
                <div key={`${item.keys.join()} ${item.action}`} className="shortcut-row">
                  <span className="shortcut-keys">
                    {item.keys.map((combo, i) => (
                      <React.Fragment key={combo}>
                        {i > 0 && <span className="shortcut-sep">/</span>}
                        <Combo combo={combo} />
                      </React.Fragment>
                    ))}
                  </span>
                  <span>{t(item.action)}</span>
                </div>
              ))}
            </section>
          ))}
        </div>
        <p className="shortcut-foot">{t("shortcuts.foot")}</p>
      </div>
    </div>
  );
}

/** One way to do it, kept on one line: keys joined by "+", a gesture named in braces drawn as words. */
function Combo({ combo }: { combo: string }) {
  const { t } = useI18n();
  const parts = combo === "+" ? ["+"] : combo.split("+");
  return (
    <span className="shortcut-combo">
      {parts.map((part, i) => (
        <React.Fragment key={i}>
          {i > 0 && <span className="shortcut-sep">+</span>}
          {part.startsWith("{") ? (
            <span className="shortcut-gesture">{t(`shortcuts.gesture.${part.slice(1, -1)}` as TranslationKey)}</span>
          ) : (
            <kbd className="shortcut-key">{part === "Mod" ? (IS_MAC ? "⌘" : "Ctrl") : part}</kbd>
          )}
        </React.Fragment>
      ))}
    </span>
  );
}
