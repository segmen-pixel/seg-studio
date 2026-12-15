// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useEffect, useRef } from "react";
import { useI18n } from "../../../i18n";
import type { InferenceResult } from "../types";

type FileListProps = {
  results: InferenceResult[];
  /** The picture in the viewer; -1 when there is none. */
  selectedIdx: number;
  onSelect: (idx: number) => void;
  onClear: () => void;
};

/** File Inspect's left panel: every loaded picture with its OK/NG, the shown one marked. */
export function FileList({ results, selectedIdx, onSelect, onClear }: FileListProps) {
  const { t } = useI18n();
  const listRef = useRef<HTMLDivElement>(null);

  // ← → move the selection; keep it in sight.
  useEffect(() => {
    listRef.current?.querySelector(".inspect-file-item.selected")?.scrollIntoView({ block: "nearest" });
  }, [selectedIdx]);

  return (
    <div className="inspect-side-panel inspect-side-left inspect-file-list-panel">
      <div className="inspect-side-section">
        <div className="inspect-side-title inspect-file-list-title">
          <span>{t("file.list").replace("{n}", String(results.length))}</span>
          {results.length > 0 && (
            <button className="ghost inspect-file-clear" onClick={onClear} title={t("live.clearResults")}>
              {t("live.clearShort")}
            </button>
          )}
        </div>
        {results.length === 0 ? (
          <div className="muted" style={{ fontSize: 11 }}>—</div>
        ) : (
          <div className="inspect-file-list" ref={listRef}>
            {results.map((r, i) => (
              <button
                key={`${r.frame_id}-${i}`}
                type="button"
                className={`inspect-file-item${i === selectedIdx ? " selected" : ""}`}
                onClick={() => onSelect(i)}
              >
                <span className="inspect-file-thumb">
                  {r.imageUrl && <img src={r.imageUrl} alt="" />}
                  {r.maskUrl && <img src={r.maskUrl} className="inspect-file-thumb-mask" alt="" />}
                </span>
                <span className="inspect-file-name" title={r.frame_id}>{r.frame_id}</span>
                <span className={`inspect-badge ${r.judgement === "NG" ? "inspect-badge-ng" : "inspect-badge-ok"}`}>
                  {r.judgement}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
