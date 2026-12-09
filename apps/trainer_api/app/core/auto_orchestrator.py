# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""AutoOrchestrator — one-pass Auto-select + Auto-config for training jobs.

Consolidates FeatureBundle construction (Phase A), Recipe selection
selection (Phase B), and the Phase-3 config mutation / VRAM warning into
a two-step API:

  decide(...)          -> AutoDecision   # no config mutation
  apply_decision(...)  -> str | None     # mutates config, writes JSON,
                                          # returns pretrained_checkpoint

Config mutation happens exclusively in apply_decision; decide only reads
config and packages the recommenders' output. Log ordering matches the
pre-refactor stream: bundle notes fire immediately, Auto-select messages
are buffered inside decide() and flushed inside the [PHASE 2/6] block,
Recipe messages are emitted inside the [PHASE 3/6] block.

See ADR-005 (Phase C) for the design context.
"""
from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .auto_feature_bundle import FeatureBundle, build_feature_bundle
from .auto_select_utils import (
    _DEFAULT_SCRATCH_EPOCHS,
    _recommend_scratch_epochs,
)
from .auto_select_utils import (
    compute_basic_stats_fallback as _compute_basic_stats_fallback,
)
from .paths import write_json
from .torch_device import (
    current_configured_torch_device,
    resolve_torch_device_or_cpu,
)

if TYPE_CHECKING:
    from segcore.auto_select.config_selector import ConfigRecommendation

logger = logging.getLogger(__name__)

# Modern user-facing knob (ADR-005 Phase D). The legacy field
# `auto_config` remains supported for callers that set it explicitly
# (backward-compat window until v1.0.0). The former "full" mode
# (automatic donor warm-start) was retired as a product decision
# (ADR-005 addendum, 2026-07): it now coerces to "recipe_only", and a
# legacy `auto_select` field is accepted but ignored.
_AUTO_MODES = ("recipe_only", "off")


def _resolve_phase_toggles(config: dict) -> tuple[bool, str]:
    """Derive (auto_config_on, mode_used) from config.

    Resolution rules:
      1. If the legacy ``auto_config`` field is set to a non-None value
         (i.e. the caller passed it, rather than it being serialised in
         from a schema default), it wins. This preserves pre-Phase-D
         behaviour for existing API callers that pass it in the request
         body. ``TrainRequest.auto_config`` defaults to None precisely so
         that model_dump() emitting the key does not count as a caller
         setting it.
      2. Otherwise the field is derived from ``config["auto_mode"]``:
             "recipe_only" -> config on   (default)
             "off"         -> config off
      3. Any other ``auto_mode`` value — including the retired "full" —
         coerces to "recipe_only" silently. The returned ``mode_used``
         reflects the coercion so callers can surface it in the log.
    """
    legacy_config = config.get("auto_config")
    mode = str(config.get("auto_mode", "recipe_only")).lower()
    if mode not in _AUTO_MODES:
        mode = "recipe_only"

    default_config = mode != "off"
    auto_config = bool(legacy_config) if legacy_config is not None else default_config
    return auto_config, mode


@dataclass
class AutoDecision:
    """Aggregated recommendation from decide() — no config mutation.

    ``apply_decision`` consumes this to update ``config`` in place.

    Fields
    ------
    project_id, pretrained_checkpoint
        Echoed from ``decide`` inputs so ``apply_decision`` does not need
        to be handed the raw config twice.
    resolved_torch_device, device_kind
        Resolved once for the whole pipeline (used by the VRAM predictor).
    feature_bundle
        The bundle shared across the recipe phase; kept for observability
        and epoch budgeting.
    bundle_notes
        Human-readable trace of which fallbacks fired while building the
        bundle. Already logged in ``decide``; kept for observability.
    recipe
        ``ConfigRecommendation`` from ``recommend_combo``. None if
        Auto-config was off or precompute failed.
    recipe_error
        Stringified precompute exception (None when the call succeeded or
        Auto-config was off).
    apply_recipe
        Gate result (source in {"ml", "measured"} OR confidence in
        {"high", "medium"}).
        When True the recipe's arch/bc/patch/distill will replace the
        user's config in apply_decision.
    runtime_features_from_bundle
        True when Auto-config's ML path consumed the bundle's cached
        runtime features (Phase A optimisation).
    query_features
        The features dict that fed ``recommend_combo`` — kept because the
        VRAM predictor still needs ``num_train`` from it in apply_decision.
    recommended_epochs
        From-scratch epoch budget (training-volume rule) computed when the
        caller left ``epochs`` unset or at the request default. None when
        the user set any other value. Written back to config by
        ``apply_decision``.
    epochs_basis
        One-line reason for ``recommended_epochs``, printed with the
        writeback.
    pinned_target_arch
        The arch apply_decision will write into config when the recipe is
        applied.
    """

    project_id: str
    pretrained_checkpoint: str | None

    resolved_torch_device: str = "cpu"
    device_kind: str = "cpu"

    feature_bundle: FeatureBundle | None = None
    bundle_notes: list[str] = field(default_factory=list)

    recipe: ConfigRecommendation | None = None
    recipe_error: str | None = None
    apply_recipe: bool = False
    runtime_features_from_bundle: bool = False
    query_features: dict = field(default_factory=dict)

    recommended_epochs: int | None = None
    epochs_basis: str | None = None

    pinned_target_arch: str = "simpleunet"

    # Phase D: preserve the resolved phase gates so apply_decision can
    # honour them (previously apply_decision re-read config directly,
    # which conflicted with auto_mode support).
    auto_config_on: bool = False


def _resolve_device(config: dict) -> tuple[str, str]:
    """Resolve the training device once. Returns (resolved, kind)."""
    try:
        resolved = str(config.get("resolved_torch_device") or resolve_torch_device_or_cpu(
            str(config.get("torch_device", current_configured_torch_device()))
        ))
    except Exception:
        resolved = "cpu"
    kind = "cuda" if resolved.startswith("cuda") else "cpu"
    return resolved, kind


def _load_query_features(prepared_dir: Path) -> dict:
    """Legacy path: read dataset_stats.json + optional fallback stats."""
    ds_path = prepared_dir / "dataset_stats.json"
    features: dict[str, float] = {}
    if ds_path.exists():
        try:
            raw = json.loads(ds_path.read_text(encoding="utf-8"))
            features = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        except Exception:
            features = {}
    if not features:
        try:
            fb = _compute_basic_stats_fallback(
                prepared_dir / "images",
                prepared_dir / "masks",
                prepared_dir / "report.json",
            )
            if fb:
                features.update(fb)
        except Exception:
            pass
    return features


def _positive_float(value: Any) -> float | None:
    """``value`` as a finite positive float, else None."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) and out > 0 else None


def _is_single_scratch_run(config: dict, pretrained_checkpoint: str | None) -> bool:
    """True for a single from-scratch run: no checkpoint to start from and
    not part of an iterative chain.

    The epoch-volume and learning-rate rules were measured on single
    from-scratch runs only. A fine-tune starts from trained weights, and an
    iterative chain grows its own epoch count between iterations
    (iter_chain), so both keep the request as sent.
    """
    return not bool(config.get("iterative_mode")) and not pretrained_checkpoint


def _training_image_count(decision: AutoDecision, prepared_dir: Path) -> float | None:
    """The training split's image count, or None when nothing reports it.

    Read from the feature bundle's basic stats, then the query features the
    recipe step loaded, then dataset_stats.json directly. The recipe step
    fills ``query_features`` only inside its own try, so a recipe failure
    must not take the epoch budget down with it.
    """
    sources: list[dict] = []
    if decision.feature_bundle is not None:
        sources.append(decision.feature_bundle.basic_stats or {})
    if decision.query_features:
        sources.append(decision.query_features)
    for stats in sources:
        count = _positive_float(stats.get("num_train"))
        if count is not None:
            return count
    try:
        return _positive_float(_load_query_features(prepared_dir).get("num_train"))
    except Exception:
        return None


def decide(
    project_id: str,
    prepared_dir: Path,
    config: dict,
    pretrained_checkpoint: str | None,
    log_fn: Callable[[str], None],
) -> AutoDecision:
    """Precompute the Recipe recommendation. Does not mutate config.

    Order
    -----
    1. Build the shared FeatureBundle (Phase A, one pass).
    2. Precompute the Recipe (``recommend_combo``) silently.
    3. Decide ``apply_recipe`` + ``pinned_target_arch`` from the recipe.
    4. Pick the from-scratch epoch budget (training-volume rule) when
       the caller left epochs unset or at the request default.

    ``log_fn`` receives bundle notes and bundle-construction failures
    immediately (matching the pre-refactor ordering); Recipe log lines
    are not emitted at all in this step.
    """
    auto_config_on, _mode = _resolve_phase_toggles(config)
    need_auto_config = auto_config_on

    decision = AutoDecision(
        project_id=project_id,
        pretrained_checkpoint=pretrained_checkpoint,
        auto_config_on=auto_config_on,
    )

    if need_auto_config:
        decision.resolved_torch_device, decision.device_kind = _resolve_device(config)
        try:
            decision.feature_bundle = build_feature_bundle(
                project_id, prepared_dir,
                arch=str(config.get("arch", "simpleunet")),
                base_channels=int(config.get("base_channels", 64)),
                device=decision.device_kind,
                # The measured ranking reads no per-image features. Only the
                # learned predictor did, and extracting them ran DINOv2 over
                # sample images before every run. The basic statistics and
                # min_width below still come from the bundle.
                compute_runtime_features=False,
                compute_dino_runtime=False,
            )
            decision.bundle_notes = list(decision.feature_bundle.notes)
            for note in decision.feature_bundle.notes:
                log_fn(f"Auto: {note}\n")
        except Exception as err:
            log_fn(f"Auto: feature bundle failed (non-fatal, falling back per-phase): {err}\n")
            decision.feature_bundle = None

    if need_auto_config:
        # Resolved before the try, and this is the point of the change. The
        # broad except below turns anything raised in here into
        # recipe_error, which _apply_recipe prints as one non-fatal line
        # and then drops the recipe -- so a layout problem would arrive as
        # "auto-config failed" and training would carry on with whatever
        # the user had set.
        from segcore.dataset_layout import load_layout as _load_layout
        _source = _load_layout(prepared_dir)
        try:
            from segcore.auto_select.config_selector import load_combo_library, recommend_combo
            combo_lib = load_combo_library()

            if decision.feature_bundle is not None:
                decision.query_features = dict(decision.feature_bundle.basic_stats)
                runtime_override = decision.feature_bundle.runtime_features or None
                dino_override = decision.feature_bundle.dino_global_768
                decision.runtime_features_from_bundle = runtime_override is not None
            else:
                decision.query_features = _load_query_features(prepared_dir)
                runtime_override = None
                dino_override = None

            images = _source.images_dir
            masks = prepared_dir / "masks"
            # Passed unconditionally. The exists() tests these replace sent
            # recommend_combo down its z-score branch, which records
            # "prepared images/masks not available (ML path skipped)" and
            # surfaces as "ML predictor unavailable" -- indistinguishable
            # from a missing dependency, and about to be true of every
            # project the moment the copies go away.
            decision.recipe = recommend_combo(
                decision.query_features, combo_lib,
                images_dir=images,
                masks_dir=masks,
                device=decision.device_kind,
                runtime_features_override=runtime_override,
                dino_global_768_override=dino_override,
                lr=_scoring_lr(config, pretrained_checkpoint),
            )
        except Exception as err:
            decision.recipe_error = str(err)

    if decision.recipe is not None:
        decision.apply_recipe = (
            decision.recipe.source in ("ml", "measured")
            or decision.recipe.confidence in ("high", "medium")
        )
    decision.pinned_target_arch = (
        decision.recipe.arch if (decision.recipe is not None and decision.apply_recipe)
        else str(config.get("arch", "simpleunet"))
    )

    # From-scratch epoch budget, sized by the training volume
    # (_recommend_scratch_epochs). It fires when the request left epochs
    # unset (missing, None or <= 0) or at the request default: the web UI
    # always sends a number, so a rule that waited for "unset" never reached
    # a UI run. Any other value the user typed is honoured, and
    # auto_epochs=False keeps the default as sent. Fine-tunes from a
    # checkpoint and iterative chains keep the plain default -- the volume
    # evidence comes from single from-scratch runs only.
    requested_epochs = config.get("epochs")
    try:
        requested = int(requested_epochs) if requested_epochs is not None else 0
    except (TypeError, ValueError):
        requested = 0
    epochs_unset = requested <= 0
    epochs_at_default = requested == _DEFAULT_SCRATCH_EPOCHS
    if auto_config_on and (epochs_unset or epochs_at_default):
        if (
            bool(config.get("auto_epochs", True))
            and _is_single_scratch_run(config, pretrained_checkpoint)
        ):
            num_train = _training_image_count(decision, prepared_dir)
            decision.recommended_epochs = _recommend_scratch_epochs(
                num_train, config.get("patches_per_image"),
            )
            decision.epochs_basis = (
                f"training-volume budget for {int(num_train)} training images"
                if num_train is not None
                else "default budget, training image count unknown"
            )
        elif epochs_unset:
            decision.recommended_epochs = _DEFAULT_SCRATCH_EPOCHS
            decision.epochs_basis = "default budget"

    return decision


def _apply_recipe(
    config: dict,
    run_path: Path,
    decision: AutoDecision,
    log_fn: Callable[[str], None],
) -> None:
    """Emit Phase-3 recipe logs and mutate config with the applied pick."""
    if decision.recipe_error is not None:
        log_fn(f"Auto-config: failed (non-fatal): {decision.recipe_error}\n")
        return
    if decision.recipe is None:
        log_fn("Auto-config: no recommendation available, keeping user settings\n")
        return

    if decision.runtime_features_from_bundle:
        log_fn(
            f"Auto-config: using cached runtime features from bundle "
            f"(device={decision.device_kind})\n"
        )

    rec = decision.recipe
    if rec.source == "ml":
        ds_suffix = f" distill={'ON' if rec.distill_on else 'OFF'}" if rec.distill_on is not None else ""
        log_fn(
            f"Auto-config [ML]: recommended {rec.arch} bc={rec.base_channels} "
            f"p={rec.patch_size}{ds_suffix} "
            f"pred_f1={rec.pred_f1:.3f}±{rec.pred_std:.3f} "
            f"(confidence={rec.confidence})\n"
        )
        if rec.pred_elapsed_min is not None:
            tag = "calibrated" if rec.time_calibrated else "physical-only"
            # The time model was fitted on 80-epoch runs and takes no epoch
            # count, so scale it to the epochs this run trains (set above).
            _epochs = _positive_float(config.get("epochs")) or float(_DEFAULT_SCRATCH_EPOCHS)
            _minutes = rec.pred_elapsed_min * _epochs / _DEFAULT_SCRATCH_EPOCHS
            log_fn(
                f"Auto-config [ML]: estimated training time "
                f"~{_minutes:.1f} min for {int(_epochs)} epochs ({tag})\n"
            )
            if not rec.time_calibrated and rec.time_anchor_combo:
                log_fn(
                    f"  (tip) for calibrated ETAs run the anchor combo first: "
                    f"{rec.time_anchor_combo}\n"
                )
        for k, s in rec.top_combos[:5]:
            log_fn(f"  top: {k}  score={s:.3f}\n")
    elif rec.source == "measured":
        log_fn(
            f"Auto-config [measured]: recommended {rec.arch} bc={rec.base_channels} "
            f"p={rec.patch_size} distill={'ON' if rec.distill_on else 'OFF'} "
            f"({rec.reasoning})\n"
        )
        for k, s in rec.top_combos[1:3]:
            log_fn(f"  next: {k}  within the noise on {s:.0%}\n")
    else:
        # A z-score recommendation means the ML predictor did not run —
        # say why, or a broken predictor degrades every run invisibly
        # (e.g. xgboost missing from the serving venv, 2026-07-07).
        fallback_reason = getattr(rec, "ml_fallback_reason", None)
        if fallback_reason:
            log_fn(
                f"Auto-config: ML predictor unavailable "
                f"({fallback_reason}); using z-score fallback\n"
            )
        log_fn(
            f"Auto-config [zscore]: recommended {rec.arch} bc={rec.base_channels} "
            f"p={rec.patch_size} (score={rec.score:.3f}, "
            f"confidence={rec.confidence})\n"
        )

    if not decision.apply_recipe:
        log_fn("Auto-config: low confidence, keeping user settings\n")
        return

    config["arch"] = rec.arch
    config["base_channels"] = rec.base_channels
    config["patch_size"] = rec.patch_size
    # The input follows the patch (segcore model_input_size). A recommended
    # patch that differs from the form's would otherwise keep the form's input
    # and train at another scale from the one it predicts at.
    from segcore.training.train_config import model_input_size
    config["input_size"] = model_input_size(rec.patch_size, config.get("input_size") or [256, 256])
    # NOTE: intentionally do NOT reset the surrounding recipe (loss, HNM,
    # deep_supervision, frequency_map, ...) back to a library baseline.
    # The library was captured with an older recipe but the modern
    # seg-studio defaults typically match or beat those library-era
    # numbers when val split / epochs are matched.
    if rec.distill_on is not None:
        old_distill = str(config.get("distill_mode", "off"))
        if rec.distill_on:
            if old_distill in ("off", "", "none"):
                config["distill_mode"] = "feature"
                if not config.get("distill_teacher_model_dir"):
                    config["distill_teacher_model_dir"] = "dinov2_vitb14"
        else:
            config["distill_mode"] = "off"
        if old_distill != config["distill_mode"]:
            log_fn(f"Auto-config: distill_mode {old_distill} -> {config['distill_mode']}\n")

    try:
        write_json(run_path / "train_config.json", config)
    except Exception as err:
        log_fn(f"Auto-config: failed to persist train_config.json: {err}\n")
    log_fn("Auto-config: applied recommendation\n")

    _vram_check(config, decision, log_fn)


def _vram_check(
    config: dict,
    decision: AutoDecision,
    log_fn: Callable[[str], None],
) -> None:
    """Predict peak VRAM for the picked combo and warn on OOM risk."""
    rec = decision.recipe
    if rec is None:
        return
    try:
        if not (rec.source in ("ml", "measured") and rec.top_combos_detail and decision.resolved_torch_device.startswith("cuda")):
            return
        from segcore.auto_select import get_default_vram_predictor
        vp = get_default_vram_predictor()
        if vp is None:
            return
        import torch as _torch
        gpu_idx = (
            int(decision.resolved_torch_device.split(":")[1])
            if ":" in decision.resolved_torch_device else 0
        )
        gpu_total_mb = _torch.cuda.get_device_properties(gpu_idx).total_memory / (1024 ** 2)
        is_wddm = os.name == "nt"
        combo_str = rec.top_combos_detail[0]["combo"]
        num_train = float(decision.query_features.get("num_train", 0) or 0)
        verdict = vp.verdict(combo_str, gpu_total_mb, is_wddm, num_train)
        log_fn(
            f"Auto-config [VRAM]: {gpu_total_mb:.0f}MB GPU "
            f"({'WDDM' if is_wddm else 'Linux'}); "
            f"predicted peak ~{verdict['pred_vram_mb']:.0f}MB "
            f"(safe ~{verdict['vram_safe_mb']:.0f}MB / "
            f"budget {verdict['budget_mb']:.0f}MB) -> "
            f"{verdict['verdict']}\n"
        )
        if verdict["verdict"] == "oom_risk":
            log_fn(
                "Auto-config [VRAM]: WARNING - this combo may OOM on this "
                "GPU. Consider a smaller base_channels or ce/focal loss "
                "(lovasz has the highest VRAM overhead).\n"
            )
    except Exception as err:
        log_fn(f"Auto-config [VRAM]: check skipped ({err})\n")


# Post-ML sanity rules — 2026-07-07 per-axis EDA over the benchmark projects.
# Each rule fires only for a value shown by per-project best-F1 analysis to be
# dominated by a wide margin (a far lower best-hit rate than the target's).
# The ML model's picks on other axes are left untouched.
_SANITY_RULES: list[tuple[str, Any, Any, str]] = [
    (
        "arch",
        "simpleunet",
        "stdc",
        "arch simpleunet -> stdc (benchmark EDA: stdc is the per-project best far more often)",
    ),
    (
        "fg_patch_prob",
        0.5,
        0.7,
        "fg_patch_prob 0.5 -> 0.7 (benchmark EDA: 0.7 is the per-project best far more often)",
    ),
    (
        "class_weight_strength",
        0.8,
        0.5,
        "class_weight_strength 0.8 -> 0.5 (benchmark EDA: 0.5 is the per-project best far more often)",
    ),
]


def _matches(current: Any, target: Any) -> bool:
    """Value-equality with a small numeric tolerance for float rules."""
    if isinstance(target, str):
        return current == target
    if current is None:
        return False
    try:
        return abs(float(current) - float(target)) < 0.05
    except (TypeError, ValueError):
        return False


def _apply_evidence_based_sanity_rules(config: dict) -> list[str]:
    """Conservative post-ML sanity rules from per-axis EDA (2026-07-07).

    Returns a list of one-line notes describing any rules that fired.
    Does not persist the config; the caller is responsible for that.
    """
    notes: list[str] = []
    for key, dominated_value, target_value, note in _SANITY_RULES:
        if _matches(config.get(key), dominated_value):
            config[key] = target_value
            notes.append(f"Auto-config [sanity]: {note}")
    return notes


#: The request schema's default learning rate (``TrainRequest.lr``). The
#: model-size rule replaces only this value: any other rate is the user's.
_DEFAULT_REQUEST_LR = 5e-4


def _request_lr(config: dict) -> float | None:
    """The learning rate the request asks for; a missing lr is the default.
    None when the value is not a number."""
    raw = config.get("lr")
    try:
        return _DEFAULT_REQUEST_LR if raw is None else float(raw)
    except (TypeError, ValueError):
        return None


def _lr_rule_applies(config: dict, pretrained_checkpoint: str | None) -> bool:
    """Whether the lr rule sets this run's rate: a single from-scratch run
    whose lr still holds the request default."""
    if not _is_single_scratch_run(config, pretrained_checkpoint):
        return False
    current = _request_lr(config)
    return current is not None and math.isclose(current, _DEFAULT_REQUEST_LR, rel_tol=1e-6)


def _scoring_lr(config: dict, pretrained_checkpoint: str | None) -> float | None:
    """The rate the combo predictor scores every candidate at: None while
    the lr rule will set it per candidate, else the rate the run is fixed at."""
    return None if _lr_rule_applies(config, pretrained_checkpoint) else _request_lr(config)


def _apply_lr_rule(
    config: dict,
    decision: AutoDecision,
    log_fn: Callable[[str], None],
) -> bool:
    """Set the learning rate by model size (segcore.auto_select.lr_rule).

    The same pattern as the sanity rules: it fires only while lr still holds
    the request default (5e-4), so a rate the user typed is kept; to train
    at 5e-4 regardless, turn Auto-config off. Single from-scratch runs only,
    the population the rule was measured on. Runs after the recipe and the
    sanity rules, which settle the architecture and width it keys on.
    Returns True when lr changed.
    """
    if not _lr_rule_applies(config, decision.pretrained_checkpoint):
        return False
    current = _DEFAULT_REQUEST_LR
    arch = str(config.get("arch", ""))
    try:
        from segcore.auto_select.lr_rule import recommend_lr
        new_lr = recommend_lr(arch, config.get("base_channels"))
    except Exception as err:
        log_fn(f"Auto-config [lr rule]: skipped ({err})\n")
        return False
    if new_lr is None or math.isclose(new_lr, current, rel_tol=1e-6):
        return False
    config["lr"] = new_lr
    log_fn(
        f"Auto-config [lr rule]: lr {current:g} -> {new_lr:g} "
        f"({arch} base_channels={config.get('base_channels')}, "
        f"from-scratch rate by model size)\n"
    )
    return True


def _apply_augment_cut_rule(
    config: dict,
    decision: AutoDecision,
    log_fn: Callable[[str], None],
) -> bool:
    """Turn on the augmentation cut (segcore training/augment_cut.py):
    where the early stop would end the run, the augmentation goes off
    and the run trains a third of its epochs so far without it.

    Only while the request left it unset (None): a value sent either way
    is the user's. Single from-scratch runs only, the population it was
    measured on (docs/auto-config-rationale.md, finding 1f). Returns
    True when the config changed.
    """
    if config.get("augment_off_at_stop") is not None:
        return False
    if not _is_single_scratch_run(config, decision.pretrained_checkpoint):
        return False
    config["augment_off_at_stop"] = True
    log_fn(
        "Auto-config [augmentation cut]: on (augmentation off where the early stop "
        "would end the run, which then trains a third of its epochs so far without it)\n"
    )
    return True


def apply_decision(
    config: dict,
    run_path: Path,
    decision: AutoDecision,
    log_fn: Callable[[str], None],
) -> str | None:
    """Emit the [PHASE 2/6] + [PHASE 3/6] log stream and mutate config.

    Returns the possibly-updated pretrained checkpoint path.
    """
    pretrained_checkpoint = decision.pretrained_checkpoint
    config_changed = False

    log_fn("[PHASE 2/6] 転移学習選択（Transfer learning selection）\n")
    if pretrained_checkpoint:
        log_fn(f"Transfer: using user-specified checkpoint {pretrained_checkpoint}\n")
    else:
        log_fn("Transfer: none requested — training from scratch\n")
    if decision.recommended_epochs and int(decision.recommended_epochs) > 0:
        prev_epochs = config.get("epochs")
        new_epochs = int(decision.recommended_epochs)
        if prev_epochs != new_epochs:
            log_fn(
                f"Auto-config: epochs {prev_epochs} -> {new_epochs} "
                f"({decision.epochs_basis or 'from-scratch budget'})\n"
            )
            config_changed = True
        config["epochs"] = new_epochs

    log_fn("[PHASE 3/6] モデル設定（Model configuration）\n")
    if decision.auto_config_on:
        _apply_recipe(config, run_path, decision, log_fn)

        # Post-ML sanity rules are part of the Auto-config recommendation
        # surface: auto_mode="off" means "use the request body verbatim"
        # (docs/auto-config-rationale.md), so they must not fire there.
        sanity_notes = _apply_evidence_based_sanity_rules(config)
        if sanity_notes:
            for note in sanity_notes:
                log_fn(note + "\n")
            try:
                write_json(run_path / "train_config.json", config)
            except Exception as err:
                log_fn(
                    f"Auto-config [sanity]: failed to persist train_config.json: {err}\n"
                )

        if _apply_lr_rule(config, decision, log_fn):
            config_changed = True
        if _apply_augment_cut_rule(config, decision, log_fn):
            config_changed = True

    # The recipe and sanity steps persist their own changes. The epoch
    # budget and the lr rule are persisted here, once, so a run where
    # neither of those fired still records what it trains with.
    if config_changed:
        try:
            write_json(run_path / "train_config.json", config)
        except Exception as err:
            log_fn(f"Auto-config: failed to persist train_config.json: {err}\n")

    return pretrained_checkpoint
