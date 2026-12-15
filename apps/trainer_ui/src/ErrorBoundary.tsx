// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React from "react";
import ja from "./i18n/ja";
import en from "./i18n/en";
import { storedLang } from "./i18n/errorText";

type Props = { children: React.ReactNode };
type State = { error: Error | null };

export default class ErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error("[ErrorBoundary]", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      // Outside the i18n provider: the language as the header last left it.
      const text = storedLang() === "en" ? en : ja;
      return (
        <div style={{ padding: 32, fontFamily: "monospace", color: "#e74c3c" }}>
          <h1>{text["errorBoundary.title"]}</h1>
          <pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
            {this.state.error.message}
          </pre>
          <details style={{ marginTop: 16 }}>
            <summary>{text["errorBoundary.stack"]}</summary>
            <pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontSize: 12 }}>
              {this.state.error.stack}
            </pre>
          </details>
          <button
            onClick={() => window.location.reload()}
            style={{
              marginTop: 24,
              padding: "8px 24px",
              fontSize: 16,
              cursor: "pointer",
            }}
          >
            {text["errorBoundary.reload"]}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
