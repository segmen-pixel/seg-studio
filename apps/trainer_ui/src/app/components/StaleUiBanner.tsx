// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import React from "react";
import { useI18n } from "../../i18n";

/** Shown while this page is an older build than the server: reload to fix. */
export default React.memo(function StaleUiBanner({ stale }: { stale: boolean }) {
  const { t } = useI18n();
  if (!stale) return null;
  return (
    <div className="stale-ui-banner" role="alert" data-testid="stale-ui-banner">
      <span className="stale-ui-banner-icon" aria-hidden="true">{"\u26A0"}</span>
      <span className="stale-ui-banner-text">{t("app.staleUi.message")}</span>
      <button className="primary" type="button" onClick={() => window.location.reload()}>
        {t("app.staleUi.reload")}
      </button>
    </div>
  );
});
