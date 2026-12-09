// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useEffect, useId, useRef } from "react";
import { createPortal } from "react-dom";

import type { AgentConnection } from "../api/agent";
import { useI18n, type TranslationKey } from "../i18n";

type Props = {
  /** where the run would go; null while the panel has not read it */
  connection: AgentConnection | null | undefined;
  serverName: string;
  model: string;
  onGo: () => void;
  onCancel: () => void;
};

/**
 * Said before a run sends anything: what goes to the model server, and where
 * that server is.
 *
 * The panel sends the instruction, the pictures and the project's names to
 * whatever server the machine is set to, and nothing on it said whether that
 * was this machine or a service on the internet. Even a server on this
 * machine can hand a model's requests on -- Ollama's cloud models do -- so
 * the words say that too. Where the data leaves the machine, or where is not
 * known, the focus starts on Cancel: an Enter does not send it.
 *
 * Built as the Annotate screen's other dialogs are (ClassMergeDialog), on
 * the page's body rather than in the dock, which is a stacking context of its
 * own: what the page puts above the dock would have covered it.
 */
export default function SendNotice({ connection, serverName, model, onGo, onCancel }: Props) {
  const { t } = useI18n();
  const titleId = useId();
  const go = useRef<HTMLButtonElement | null>(null);
  const cancel = useRef<HTMLButtonElement | null>(null);
  const where = !connection ? "unknown" : connection.on_this_machine ? "local" : "remote";

  useEffect(() => {
    (where === "local" ? go : cancel).current?.focus();
  }, [where]);

  return createPortal(
    <div
      className="modal-overlay"
      onClick={onCancel}
      onKeyDown={(e) => {
        // Kept from the screen beneath, whose keys are shortcuts.
        e.stopPropagation();
        if (e.key === "Escape") {
          e.preventDefault();
          onCancel();
        }
      }}
    >
      <div
        className="modal-content assist-notice"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id={titleId}>{t("assist.notice.title")}</h3>
        <p>{t("assist.notice.what")}</p>
        <dl className="assist-notice-to">
          <dt>{t("assist.notice.to")}</dt>
          <dd>
            {connection ? (
              <>
                {serverName}{model ? ` \u00b7 ${model}` : ""}
                <br />
                <code>{connection.base_url}</code>
              </>
            ) : "\u2014"}
          </dd>
        </dl>
        {/* A mark with the words, not a colour alone. */}
        <p className={`assist-notice-where assist-notice-${where}`}>
          <span aria-hidden="true">{where === "local" ? "\u25CF " : "\u25B2 "}</span>
          {t(`assist.notice.${where}` as TranslationKey)}
        </p>
        <p>{t("assist.notice.check")}</p>
        {connection ? <p className="muted">{t("assist.notice.once")}</p> : null}
        <div className="assist-notice-actions">
          <button type="button" className="ghost" ref={cancel} onClick={onCancel}>{t("common.cancel")}</button>
          <button type="button" className="primary" ref={go} onClick={onGo}>{t("assist.notice.go")}</button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
