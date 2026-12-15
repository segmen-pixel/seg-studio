# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The measured model ranking Auto-config recommends from (since 0.10.0).

Each entry is ``(model, mean_loss_in_noise, within_noise)``, best first. A
model is the part of a configuration Auto-config sets: architecture, width,
patch size and distillation.

How it was measured (2026-11): 25 industrial inspection projects that no
predictor here had seen were each trained with these six models and four
training recipes, 600 runs of 80 epochs at learning rate 5e-4, and every run
was scored the same way: the whole validation set at full resolution,
256-pixel windows at stride 128, foreground F1.

Each project has its own noise: the standard deviation of the F1 difference
between two of its conditions when its validation images are resampled with
replacement. It ran from 0.006 to 0.125 across the projects, and cells that
were trained twice differed by 1.03 times it on median, so a difference
smaller than it is a tie.

For every project and recipe a model's loss is (the best F1 among the six
models - its F1) / the project's noise. ``mean_loss_in_noise`` is that loss
averaged over the 100 project-recipe pairs and ``within_noise`` the share of
the pairs where it was at most 1. The first two entries kept their places in
all four recipes.

Picked this way, the model was within the noise of each project's best on 17
of the 25 projects (loss averaged over the recipes); the schema v6.0 predictor,
which chose the model through 0.9.13, picked such a model on 13. See
``docs/auto-config-rationale.md``, "Measured ranking".
"""
from __future__ import annotations

MEASURED_RANKING: tuple[tuple[str, float, float], ...] = (
    ("stdc_bc64_p256_distillOn", 0.81, 0.65),
    ("stdc_bc64_p256_distillOff", 1.35, 0.58),
    ("stdc_bc128_p256_distillOff", 1.76, 0.42),
    ("stdc_bc32_p256_distillOff", 2.00, 0.38),
    ("simpleunet_bc64_p256_distillOff", 2.60, 0.29),
    ("simpleunet_bc32_p256_distillOff", 4.43, 0.17),
)
