# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Augmentation off for the end of a run (``TrainConfig.augment_off_at_stop``).

Where the early stop (train_phase_eval.update_slope_stop) would end a run,
the run goes on without augmentation for a third of the epochs it has had,
rounded up to a validation round, and then ends: the part without
augmentation is about a quarter of the run. A run the early stop has not
ended by three quarters of its epoch budget goes without augmentation from
there to the budget. After the cut the early stop is not read again, the
learning-rate schedule is left as it is, and the checkpoint is still the
best validation F1 of the whole run.

Augmentation lets a small training set stand for variation it does not
hold; late in a run it also keeps the model from settling on the training
images as they are. Taking it away for the end lowered the regions a model
reports where nothing is labelled, and did not lower the labelled regions
it finds (docs/auto-config-rationale.md, finding 1f).

"Without augmentation" is every amount in AUGMENT_AMOUNTS at zero: no flip,
quarter turn, shift, brightness, contrast or noise, in the dataset and in
the GPU finish (device_finish.py), which reads the same amounts. The patch
sampling is not augmentation and goes on as before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

#: The amounts SegDataset._apply_augment and DeviceFinisher read. The cut
#: sets every one of them to zero.
AUGMENT_AMOUNTS = (
    "augment_hflip_prob",
    "augment_vflip_prob",
    "augment_rotate90_prob",
    "augment_translate",
    "augment_brightness",
    "augment_contrast",
    "augment_noise_std",
)
#: No early stop by this share of the epoch budget: the cut is put there.
BUDGET_SHARE = 0.75
#: Validation comes every fifth epoch after epoch 10 (run_validation_round);
#: the end of the run is put on such an epoch.
VALIDATION_STEP = 5
#: The shortest epoch budget the cut is used with.
MIN_BUDGET = 4 * VALIDATION_STEP


def tail_epochs(cut_after: int) -> int:
    """Epochs trained without augmentation after a cut that follows epoch
    *cut_after*: a third of them, rounded up to a whole validation step."""
    return VALIDATION_STEP * math.ceil(int(cut_after) / (3 * VALIDATION_STEP))


def augmentation_on(dataset) -> bool:
    """Whether *dataset* augments at all: on, and some amount above zero."""
    return bool(getattr(dataset, "augment_enabled", False)) and any(
        float(getattr(dataset, k, 0.0) or 0.0) > 0.0 for k in AUGMENT_AMOUNTS
    )


@dataclass
class AugmentCut:
    """When the augmentation goes off, and when the run then ends.

    The training loop asks ``step`` once an epoch, where it would read the
    early stop, and passes that answer on. ``"cut"``: the augmentation goes
    off after this epoch. ``"end"``: the run ends here. None: go on.
    """

    budget: int
    #: The last epoch trained with augmentation; None before the cut.
    cut_after: int | None = None
    #: The last epoch of the run once the cut is set.
    end_at: int | None = None
    #: True when the early stop set the cut, False when the budget share did.
    by_rule: bool = False
    _saved: dict = field(default_factory=dict, repr=False)

    def step(self, stop_due: bool, epoch: int) -> str | None:
        e = int(epoch)
        if self.cut_after is None:
            if stop_due or e >= int(self.budget * BUDGET_SHARE):
                self.cut_after, self.by_rule = e, bool(stop_due)
                self.end_at = min(int(self.budget), e + tail_epochs(e))
                return "cut"
            return None
        # At the budget the loop ends by itself.
        return "end" if self.end_at <= e < int(self.budget) else None

    def switch_off(self, dataset) -> None:
        """Set every augmentation amount on *dataset* to zero, keeping the values."""
        for k in AUGMENT_AMOUNTS:
            self._saved[k] = getattr(dataset, k)
            setattr(dataset, k, 0.0)

    def restore(self, dataset) -> None:
        """Put back what switch_off set to zero; nothing when it never ran."""
        for k, v in self._saved.items():
            setattr(dataset, k, v)
        self._saved.clear()
