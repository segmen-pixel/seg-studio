// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React, { useEffect, useState } from "react";
import { exportOnnx, exportCoreML, exportCoreMLUpdatable, exportInstanceOnnx, exportRuntimePackage, type OpenVinoPrecision, type RuntimeSettings } from "../../api";
import { useI18n, type TranslationKey } from "../../i18n";

type Fmt = "onnx" | "runtime" | "openvino" | "coreml_runtime" | "coreml" | "coreml_updatable" | "instance_onnx";

/** The weight precisions a runtime package is exported at; formats not listed have one. */
const PRECISIONS: Partial<Record<Fmt, OpenVinoPrecision[]>> = {
  openvino: ["fp32", "fp16", "int8"],
  coreml_runtime: ["fp32", "fp16"],
};
/** A counting run's packages have no INT8 (instance_runtime_export.INSTANCE_PRECISIONS). */
const INSTANCE_PRECISIONS: Partial<Record<Fmt, OpenVinoPrecision[]>> = {
  openvino: ["fp32", "fp16"],
  coreml_runtime: ["fp32", "fp16"],
};
/** The runtime packages as a counting run has them: its objects at the confidence, no size filter. */
const INSTANCE_DESC: Partial<Record<Fmt, TranslationKey>> = {
  runtime: "results.export.desc.instanceRuntime",
  openvino: "results.export.desc.instanceOpenvino",
  coreml_runtime: "results.export.desc.instanceCoremlRuntime",
};
/** A counting run's runtime packages can carry validation pictures for a device to check itself with: this many. */
const SELFCHECK_PICTURES = 4;
const SELFCHECK_FORMATS: Fmt[] = ["runtime", "openvino", "coreml_runtime"];

type Props = {
  open: boolean;
  projectId: string;
  runId: string;
  onClose: () => void;
  showToast?: (msg: string) => void;
  /** A counting run: the serving-registry ONNX and the counting runtime packages. */
  isInstance?: boolean;
  /** The tab's threshold and size filter, which the runtime package's recipe carries. */
  runtimeSettings?: RuntimeSettings;
};

type FormatEntry = {
  id: Fmt; label: string; descKey: TranslationKey;
  fn: (projectId: string, runId: string, precision: OpenVinoPrecision, pictures: number) => Promise<unknown>;
};

const FORMATS: FormatEntry[] = [
  { id: "onnx", label: "ONNX", descKey: "results.export.desc.onnx", fn: exportOnnx },
  { id: "coreml", label: "CoreML", descKey: "results.export.desc.coreml", fn: exportCoreML },
  { id: "coreml_updatable", label: "CoreML (Updatable)", descKey: "results.export.desc.coremlUpdatable", fn: exportCoreMLUpdatable },
];

const INSTANCE_FORMATS: FormatEntry[] = [
  { id: "instance_onnx", label: "ONNX (Serving)", descKey: "results.export.desc.instanceOnnx", fn: exportInstanceOnnx },
];

export default function ExportDialog({ open, projectId, runId, onClose, showToast, isInstance = false, runtimeSettings }: Props) {
  const { t } = useI18n();
  // The runtime packages carry this tab's threshold and size filter in their recipe.
  const runtimes: FormatEntry[] = [
    { id: "runtime", label: "ONNX Runtime", descKey: "results.export.desc.runtime",
      fn: (p, r, precision, pictures) => exportRuntimePackage(p, r, runtimeSettings, "onnx", precision, pictures) },
    { id: "openvino", label: "OpenVINO", descKey: "results.export.desc.openvino",
      fn: (p, r, precision, pictures) => exportRuntimePackage(p, r, runtimeSettings, "openvino", precision, pictures) },
    { id: "coreml_runtime", label: "CoreML (Runtime)", descKey: "results.export.desc.coremlRuntime",
      fn: (p, r, precision, pictures) => exportRuntimePackage(p, r, runtimeSettings, "coreml", precision, pictures) },
  ];
  const formats = isInstance
    ? [...INSTANCE_FORMATS, ...runtimes.map((f) => ({ ...f, descKey: INSTANCE_DESC[f.id] ?? f.descKey }))]
    : [FORMATS[0]!, ...runtimes, ...FORMATS.slice(1)];
  const [fmt, setFmt] = useState<Fmt>("onnx");
  const [precision, setPrecision] = useState<OpenVinoPrecision>("fp32");
  const [selfcheck, setSelfcheck] = useState(false);
  const [busy, setBusy] = useState(false);
  // The pictures leave with the model, so each opening starts with the box clear.
  useEffect(() => {
    if (open) setSelfcheck(false);
  }, [open]);
  if (!open) return null;
  const sel = formats.find((f) => f.id === fmt) ?? formats[0]!;
  const choices = (isInstance ? INSTANCE_PRECISIONS : PRECISIONS)[sel.id];
  // A precision picked for one format that another does not have falls back to FP32.
  const prec: OpenVinoPrecision = choices?.includes(precision) ? precision : "fp32";
  const label = choices ? `${sel.label} ${prec.toUpperCase()}` : sel.label;
  // The pictures are the project's own and leave with the model: off until ticked, and only where they apply.
  const takesPictures = isInstance && SELFCHECK_FORMATS.includes(sel.id);
  const run = async () => {
    if (!projectId || !runId) return;
    setBusy(true);
    try {
      showToast?.(t("results.export.exportingToast").replace("{label}", label));
      await sel.fn(projectId, runId, prec, takesPictures && selfcheck ? SELFCHECK_PICTURES : 0);
      showToast?.(t("results.export.doneToast").replace("{label}", label));
      onClose();
    } catch (e) {
      showToast?.(t("results.export.failedToast").replace("{label}", label).replace("{msg}", String(e)));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div
      onClick={onClose}
      style={{ position: "fixed", inset: 0, zIndex: 1000, background: "rgba(0,0,0,0.45)", display: "flex", alignItems: "center", justifyContent: "center" }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{ background: "var(--panel)", border: "1px solid var(--border)", borderRadius: 12, padding: "18px 20px", width: "min(92vw, 460px)", boxShadow: "0 10px 40px rgba(0,0,0,0.35)" }}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 4 }}>
          <h3 style={{ margin: 0, fontSize: 16 }}>{t("results.exportModel")}</h3>
          <button className="ghost" onClick={onClose} aria-label={t("common.close")} style={{ fontSize: 18, lineHeight: 1, padding: "2px 8px" }}>×</button>
        </div>
        <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 12 }}>{t("results.export.choosePrompt")}</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {formats.map((f) => {
            const on = fmt === f.id;
            return (
              <button
                key={f.id}
                type="button"
                onClick={() => setFmt(f.id)}
                aria-pressed={on}
                style={{
                  textAlign: "left", cursor: "pointer", padding: "10px 12px", borderRadius: 10,
                  border: on ? "2px solid var(--accent)" : "1px solid var(--border)",
                  background: on ? "color-mix(in srgb, var(--accent) 12%, transparent)" : "var(--panel-2)",
                  display: "flex", flexDirection: "column", gap: 3,
                }}
              >
                <span style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 14, fontWeight: 700, color: "var(--ink)" }}>
                  <span style={{ width: 14, display: "inline-flex", color: "var(--accent)" }}>{on ? "✓" : ""}</span>{f.label}
                </span>
                <span style={{ fontSize: 12, color: "var(--muted)", lineHeight: 1.45 }}>{t(f.descKey)}</span>
              </button>
            );
          })}
        </div>
        {choices && (
          <div style={{ marginTop: 12 }}>
            <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>{t("results.export.precision")}</div>
            <div style={{ display: "flex", gap: 6 }}>
              {choices.map((p) => (
                <button key={p} type="button" className={p === prec ? "primary" : "ghost"} aria-pressed={p === prec}
                  onClick={() => setPrecision(p)} disabled={busy}>
                  {p.toUpperCase()}
                </button>
              ))}
            </div>
            <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 6, lineHeight: 1.45 }}>
              {t((isInstance && prec === "fp16" ? "results.export.precision.fp16Count" : `results.export.precision.${prec}`) as TranslationKey)}
            </div>
          </div>
        )}
        {takesPictures && (
          <label style={{ display: "flex", alignItems: "flex-start", gap: 8, marginTop: 12, cursor: "pointer" }}>
            <input type="checkbox" checked={selfcheck} disabled={busy} onChange={(e) => setSelfcheck(e.target.checked)}
              style={{ margin: "2px 0 0", flexShrink: 0, accentColor: "var(--accent)" }} />
            <span style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              <span style={{ fontSize: 13, color: "var(--ink)" }}>{t("results.export.selfcheck")}</span>
              <span style={{ fontSize: 12, color: "var(--muted)", lineHeight: 1.45 }}>
                {t("results.export.selfcheck.desc").replace("{n}", String(SELFCHECK_PICTURES))}
              </span>
            </span>
          </label>
        )}
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 16 }}>
          <button className="ghost" onClick={onClose} disabled={busy}>{t("common.cancel")}</button>
          <button className="primary" onClick={run} disabled={busy}>{busy ? t("results.export.exporting") : t("results.export.exportFmt").replace("{label}", label)}</button>
        </div>
      </div>
    </div>
  );
}
