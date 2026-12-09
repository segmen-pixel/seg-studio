// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
import { useState } from "react";
import {
  snapToStride,
  DEFAULT_OUTPUT_STRIDE,
  VALID_OUTPUT_STRIDES,
  type TrainRunItem,
} from "../../utils";

// "nano" was dropped in v0.9.8 (not accurate enough for exact counting);
// existing nano checkpoints stay usable for prediction.
export type InstanceModelSize = "small" | "medium" | "large";

/** How the objects lie in the real frame.
 *
 *  "scattered" turns every synthetic cutout to a random angle, which is right
 *  for parts tipped into a tray and wrong for anything always placed the same
 *  way up: the model is then trained on an arrangement it will never be shown.
 */
export type InstanceArrangement = "scattered" | "aligned";
export const INSTANCE_ARRANGEMENTS: readonly InstanceArrangement[] = ["scattered", "aligned"];
export const INSTANCE_MODEL_SIZES: InstanceModelSize[] = ["small", "medium", "large"];

export const INPUT_SIZE_PRESETS = [128, 192, 256, 320, 384, 512] as const;
export const PATCH_SIZE_PRESETS = [128, 256, 512] as const;

// Instance tiling. The detector's input is fixed (384 small/nano, 432
// medium/large), so a patch is what decides the scale an object reaches the
// model at -- and the same value is used for inference, because a mismatch
// produces no error, only a quietly wrong count. 0 turns tiling off and
// composes whole plates. 768 is the default: it doubles the small model's
// input, and an image smaller than it is a single padded tile, so projects
// with small images behave exactly as they did before tiling existed.
export const INSTANCE_PATCH_SIZE_PRESETS = [0, 384, 512, 768, 1024] as const;

export type TrainFormState = {
  // Basic
  trainEpochs: number;
  trainAutoEpochs: boolean;
  trainPatchSize: number;
  trainFgRatioMin: number;
  trainFgRatioMax: number;
  trainValPct: number;
  trainTestPct: number;
  trainKFolds: number;
  trainSplitMethod: "hash" | "embedding_stratified";
  trainIterativeMode: boolean;
  trainTargetPrecision: number;
  trainTargetRecall: number;
  trainTargetConfidence: number;
  trainIterMax: number;
  trainHardWeightBoost: number;
  trainContextExpand: number;
  // Augmentation
  trainAugmentEnabled: boolean;
  trainAugmentHFlipProb: number;
  trainAugmentVFlipProb: number;
  trainAugmentRotate90Prob: number;
  trainAugmentBrightness: number;
  trainAugmentContrast: number;
  trainAugmentNoiseStd: number;
  // Model
  trainOutputStride: number;
  trainLearningRate: number;
  trainUseClassWeights: boolean;
  trainUseAutoClassWeightStrength: boolean;
  trainClassWeightStrength: number;
  trainUseAutoBackgroundBoost: boolean;
  trainBackgroundWeightBoost: number;
  trainEarlyStoppingPatience: number;
  trainMinEpochs: number;
  trainModelName: string;
  trainMemo: string;
  trainBaseChannels: number;
  trainArch: "simpleunet" | "stdc";
  trainLossType: "auto" | "ce" | "focal" | "lovasz";
  trainDeepSupervision: boolean;
  trainFrequencyMap: boolean;
  trainUseAutoMinArea: boolean;
  trainMinArea: number;
  // Instance mode (v0.9.8): synthesis + rfdetr settings
  trainInstanceModelSize: InstanceModelSize;
  /** Plan the patch from the measured objects (the backend's "auto"). */
  trainInstancePatchAuto: boolean;
  trainInstancePatchSize: number;
  trainInstanceNTrain: number;
  trainInstanceNVal: number;
  trainInstanceObjectsMin: number;
  trainInstanceObjectsMax: number;
  trainInstanceStackPairProb: number;
  trainInstanceArrangement: InstanceArrangement;
  trainInstanceSeed: number;
  trainInstanceAreaBandMin: number;
  trainInstanceAreaBandMax: number;
  // UI
  hyperParamsOpen: boolean;
  // DINOv2
  useDinov2: boolean;
  useAutoConfig: boolean;
};

export type TrainFormSetters = {
  [K in keyof TrainFormState as `set${Capitalize<string & K>}`]: React.Dispatch<React.SetStateAction<TrainFormState[K]>>;
};

export type TrainFormReturn = TrainFormState & TrainFormSetters & {
  buildPayload: (
    runs: TrainRunItem[],
    isStartingTrain: boolean,
    trainingMode: string | null,
  ) => Record<string, unknown> | null;
};

export function useTrainForm(): TrainFormReturn {
  const [trainEpochs, setTrainEpochs] = useState(80);
  const [trainAutoEpochs, setTrainAutoEpochs] = useState(true);
  // Fixed training params — not exposed in the simplified form. They still
  // flow into the payload; backend auto-config may override them per run.
  const trainBatch = 8;
  const trainWidth = 256;
  const trainHeight = 256;
  const trainCropForeground = false;
  const trainCropScale = 0.7;
  const trainPatchesPerImage = 8;
  const [trainPatchSize, setTrainPatchSize] = useState(256);
  const [trainFgRatioMin, setTrainFgRatioMin] = useState(60);
  const [trainFgRatioMax, setTrainFgRatioMax] = useState(80);
  const [trainValPct, setTrainValPct] = useState(15);
  const [trainTestPct, setTrainTestPct] = useState(10);
  const [trainKFolds, setTrainKFolds] = useState(1);
  const [trainSplitMethod, setTrainSplitMethod] = useState<"hash" | "embedding_stratified">("hash");
  const [trainIterativeMode, setTrainIterativeMode] = useState(false);
  const [trainTargetPrecision, setTrainTargetPrecision] = useState(0.80);
  const [trainTargetRecall, setTrainTargetRecall] = useState(0.90);
  const [trainTargetConfidence, setTrainTargetConfidence] = useState(0.70);
  const [trainIterMax, setTrainIterMax] = useState(3);
  const [trainHardWeightBoost, setTrainHardWeightBoost] = useState(3.0);
  const [trainContextExpand, setTrainContextExpand] = useState(3.0);
  const [trainAugmentEnabled, setTrainAugmentEnabled] = useState(true);
  const [trainAugmentHFlipProb, setTrainAugmentHFlipProb] = useState(0.5);
  const [trainAugmentVFlipProb, setTrainAugmentVFlipProb] = useState(0.0);
  const [trainAugmentRotate90Prob, setTrainAugmentRotate90Prob] = useState(0.25);
  const [trainAugmentBrightness, setTrainAugmentBrightness] = useState(0.15);
  const [trainAugmentContrast, setTrainAugmentContrast] = useState(0.15);
  const [trainAugmentNoiseStd, setTrainAugmentNoiseStd] = useState(0.02);
  const [trainOutputStride, setTrainOutputStride] = useState(DEFAULT_OUTPUT_STRIDE);
  const [trainLearningRate, setTrainLearningRate] = useState(0.0005);
  const [trainUseClassWeights, setTrainUseClassWeights] = useState(true);
  const [trainUseAutoClassWeightStrength, setTrainUseAutoClassWeightStrength] = useState(true);
  const [trainClassWeightStrength, setTrainClassWeightStrength] = useState(0.5);
  const [trainUseAutoBackgroundBoost, setTrainUseAutoBackgroundBoost] = useState(true);
  const [trainBackgroundWeightBoost, setTrainBackgroundWeightBoost] = useState(2.0);
  const [trainEarlyStoppingPatience, setTrainEarlyStoppingPatience] = useState(15);
  const [trainMinEpochs, setTrainMinEpochs] = useState(5);
  const [trainModelName, setTrainModelName] = useState("");
  const [trainMemo, setTrainMemo] = useState("");
  const [trainBaseChannels, setTrainBaseChannels] = useState(128);
  const [trainArch, setTrainArch] = useState<"simpleunet" | "stdc">("simpleunet");
  const [trainLossType, setTrainLossType] = useState<"auto" | "ce" | "focal" | "lovasz">("auto");
  const [trainDeepSupervision, setTrainDeepSupervision] = useState(true);
  const [trainFrequencyMap, setTrainFrequencyMap] = useState(true);
  // Auto is what this form has always sent: postprocess_min_area 0, which the
  // backend reads as "measure the threshold from the masks" rather than as
  // "no filtering". Manual starts at 1, which removes nothing, so changing
  // the mode cannot delete anything on its own.
  const [trainUseAutoMinArea, setTrainUseAutoMinArea] = useState(true);
  const [trainMinArea, setTrainMinArea] = useState(1);


  // Instance mode (v0.9.8)
  const [trainInstanceModelSize, setTrainInstanceModelSize] = useState<InstanceModelSize>("small");
  // Auto by default; the number is what a switch to a manual size starts from.
  const [trainInstancePatchAuto, setTrainInstancePatchAuto] = useState(true);
  const [trainInstancePatchSize, setTrainInstancePatchSize] = useState(768);
  const [trainInstanceNTrain, setTrainInstanceNTrain] = useState(300);
  const [trainInstanceNVal, setTrainInstanceNVal] = useState(80);
  const [trainInstanceObjectsMin, setTrainInstanceObjectsMin] = useState(4);
  const [trainInstanceObjectsMax, setTrainInstanceObjectsMax] = useState(8);
  const [trainInstanceStackPairProb, setTrainInstanceStackPairProb] = useState(0.55);
  const [trainInstanceArrangement, setTrainInstanceArrangement] =
    useState<InstanceArrangement>("scattered");
  const [trainInstanceSeed, setTrainInstanceSeed] = useState(42);
  const [trainInstanceAreaBandMin, setTrainInstanceAreaBandMin] = useState(0); // 0 = auto
  const [trainInstanceAreaBandMax, setTrainInstanceAreaBandMax] = useState(0); // 0 = auto

  // UI
  const [hyperParamsOpen, setHyperParamsOpen] = useState(false);

  // DINOv2
  const [useDinov2, setUseDinov2] = useState(false);

  const [useAutoConfig, setUseAutoConfig] = useState(true);

  function buildPayload(
    runs: TrainRunItem[],
    isStartingTrain: boolean,
    trainingMode: string | null,
  ): Record<string, unknown> | null {
    if (isStartingTrain) return null;

    let trimmedName = trainModelName.trim();
    if (!trimmedName) {
      // Local calendar date, not toISOString() (which is UTC): in JST a run
      // started before 09:00 would otherwise be named with yesterday's date,
      // and the daily sequence counter would roll over at 09:00 instead of 00:00.
      const _now = new Date();
      const today = `${_now.getFullYear()}-${String(_now.getMonth() + 1).padStart(2, "0")}-${String(_now.getDate()).padStart(2, "0")}`;
      const todayRuns = runs.filter((r) => r.model_name?.startsWith(today));
      const seq = String(todayRuns.length + 1).padStart(3, "0");
      trimmedName = `${today}_${seq}`;
    }

    const epochs = Number.isFinite(trainEpochs) && trainEpochs > 0 ? trainEpochs : 30;
    const batch = Number.isFinite(trainBatch) && trainBatch > 0 ? trainBatch : 1;
    const outputStride = VALID_OUTPUT_STRIDES.includes(trainOutputStride as 1 | 2 | 4)
      ? trainOutputStride
      : DEFAULT_OUTPUT_STRIDE;
    if (outputStride !== trainOutputStride) setTrainOutputStride(outputStride);
    const inputW = snapToStride(trainWidth, outputStride);
    const inputH = snapToStride(trainHeight, outputStride);
    const cropScale = Number.isFinite(trainCropScale)
      ? Math.max(0.2, Math.min(1.0, trainCropScale))
      : 0.7;
    const lr = Number.isFinite(trainLearningRate) && trainLearningRate > 0 ? trainLearningRate : 0.0003;
    const patchSize = Number.isFinite(trainPatchSize) && trainPatchSize >= 0 ? trainPatchSize : 256;
    const patchesPerImage = Number.isFinite(trainPatchesPerImage) && trainPatchesPerImage > 0
      ? trainPatchesPerImage
      : 4;
    const fgPatchProb = Math.max(0, Math.min(1, (trainFgRatioMin + trainFgRatioMax) / 200));
    const augmentHFlipProb = Number.isFinite(trainAugmentHFlipProb)
      ? Math.max(0, Math.min(1, trainAugmentHFlipProb))
      : 0.5;
    const augmentVFlipProb = Number.isFinite(trainAugmentVFlipProb)
      ? Math.max(0, Math.min(1, trainAugmentVFlipProb))
      : 0.0;
    const augmentRotate90Prob = Number.isFinite(trainAugmentRotate90Prob)
      ? Math.max(0, Math.min(1, trainAugmentRotate90Prob))
      : 0.25;
    const augmentBrightness = Number.isFinite(trainAugmentBrightness)
      ? Math.max(0, Math.min(1, trainAugmentBrightness))
      : 0.15;
    const augmentContrast = Number.isFinite(trainAugmentContrast)
      ? Math.max(0, Math.min(1, trainAugmentContrast))
      : 0.15;
    const augmentNoiseStd = Number.isFinite(trainAugmentNoiseStd)
      ? Math.max(0, Math.min(0.5, trainAugmentNoiseStd))
      : 0.02;
    const useClassWeights = !!trainUseClassWeights;
    const classWeightStrength = Number.isFinite(trainClassWeightStrength)
      ? Math.max(0, Math.min(1, trainClassWeightStrength))
      : 0.5;
    const bgWeightBoost = Number.isFinite(trainBackgroundWeightBoost)
      ? Math.max(1, Math.min(3, trainBackgroundWeightBoost))
      : 2.0;
    const earlyStoppingPatience = Number.isFinite(trainEarlyStoppingPatience) && trainEarlyStoppingPatience >= 0
      ? trainEarlyStoppingPatience
      : 12;
    const minEpochsRaw = Number.isFinite(trainMinEpochs) && trainMinEpochs > 0 ? trainMinEpochs : 5;
    const minEpochs = Math.max(1, Math.min(minEpochsRaw, epochs));
    if (minEpochs !== trainMinEpochs) setTrainMinEpochs(minEpochs);

    const payload: Record<string, unknown> = {
      model_name: trimmedName.length ? trimmedName : undefined,
      memo: trainMemo.trim().length ? trainMemo.trim() : undefined,
      epochs,
      auto_epochs: trainAutoEpochs,
      batch_size: batch,
      lr,
      input_size: [inputW, inputH],
      crop_foreground: !!trainCropForeground,
      crop_scale: cropScale,
      output_stride: outputStride,
      patch_size: patchSize,
      patches_per_image: patchesPerImage,
      fg_patch_prob: fgPatchProb,
      augment_enabled: !!trainAugmentEnabled,
      augment_hflip_prob: augmentHFlipProb,
      augment_vflip_prob: augmentVFlipProb,
      augment_rotate90_prob: augmentRotate90Prob,
      augment_brightness: augmentBrightness,
      augment_contrast: augmentContrast,
      augment_noise_std: augmentNoiseStd,
      use_class_weights: useClassWeights,
      early_stopping_patience: earlyStoppingPatience,
      min_epochs: minEpochs,
      distill_mode: useDinov2 ? "feature" : "off",
      distill_feature_weight: 1.0,
      distill_feature_loss: "smooth_l1",
      distill_teacher_model_dir: useDinov2 ? "dinov2_vitb14" : undefined,
      base_channels: trainBaseChannels,
      arch: trainArch,
      deep_supervision: trainDeepSupervision,
      frequency_map: trainFrequencyMap,
      annotation_patches_only: true,
      context_expand: trainContextExpand,
      val_ratio: trainValPct / 100,
      test_ratio: trainTestPct / 100,
      k_folds: trainKFolds,
      split_method: trainSplitMethod,
      iterative_mode: trainIterativeMode,
      target_precision: trainTargetPrecision,
      target_recall: trainTargetRecall,
      target_confidence: trainTargetConfidence,
      iter_max: trainIterMax,
      hard_weight_boost: trainHardWeightBoost,
      // Single Auto knob = recipe/config recommendation only. Weight
      // transfer is opt-in via the explicit transfer-learning mode; the
      // backend's automatic donor path was removed (ADR-005 addendum).
      auto_mode: useAutoConfig ? "recipe_only" : "off",
      training_mode: trainingMode ?? "standard",
    };
    // Auto omits the key, as the other auto knobs here do: the backend's
    // default of 0 is what makes it measure the 6-sigma threshold from the
    // training masks. Which is also why manual is clamped to 1 -- a 0 that
    // reached the API would read as auto, the opposite of what someone typing
    // it into a minimum-area box is asking for.
    if (!trainUseAutoMinArea) {
      const minArea = Number.isFinite(trainMinArea) ? Math.round(trainMinArea) : 1;
      payload.postprocess_min_area = Math.max(1, Math.min(10000, minArea));
    }
    if (useClassWeights && !trainUseAutoClassWeightStrength) {
      payload.class_weight_strength = classWeightStrength;
    }
    if (useClassWeights && !trainUseAutoBackgroundBoost) {
      payload.background_weight_boost = bgWeightBoost;
    }
    // "auto" → omit loss_type so the backend resolves the data-driven recipe.
    if (trainLossType !== "auto") {
      payload.loss_type = trainLossType;
    }
    if (trainingMode === "instance") {
      // The backend rejects instance runs with k-fold / iterative — force off
      // rather than surfacing a 400 for stale semantic-form state.
      payload.k_folds = 1;
      payload.iterative_mode = false;
      payload.instance_model_size = trainInstanceModelSize;
      // "auto" lets the backend plan the patch from the measured objects. 0 is
      // meaningful (tiling off), so clamp rather than fall back to a default
      // the user did not choose.
      payload.instance_patch_size = trainInstancePatchAuto
        ? "auto"
        : Math.max(0, Math.min(4096, Math.round(trainInstancePatchSize) || 0));
      payload.instance_n_train = Math.max(8, Math.min(5000, Math.round(trainInstanceNTrain) || 300));
      payload.instance_n_val = Math.max(2, Math.min(1000, Math.round(trainInstanceNVal) || 80));
      const objMin = Math.max(1, Math.min(64, Math.round(trainInstanceObjectsMin) || 4));
      payload.instance_objects_min = objMin;
      payload.instance_objects_max = Math.max(objMin, Math.min(64, Math.round(trainInstanceObjectsMax) || 8));
      payload.instance_stack_pair_prob = Math.max(0, Math.min(1, trainInstanceStackPairProb));
      payload.instance_arrangement = trainInstanceArrangement;
      payload.instance_seed = Math.max(0, Math.round(trainInstanceSeed) || 0);
      if (trainInstanceAreaBandMin > 0 && trainInstanceAreaBandMax > 0) {
        payload.instance_area_band_min = Math.round(trainInstanceAreaBandMin);
        payload.instance_area_band_max = Math.max(
          Math.round(trainInstanceAreaBandMin), Math.round(trainInstanceAreaBandMax));
      }
    }
    return payload;
  }

  return {
    trainEpochs, setTrainEpochs,
    trainAutoEpochs, setTrainAutoEpochs,
    trainPatchSize, setTrainPatchSize,
    trainFgRatioMin, setTrainFgRatioMin,
    trainFgRatioMax, setTrainFgRatioMax,
    trainValPct, setTrainValPct,
    trainTestPct, setTrainTestPct,
    trainKFolds, setTrainKFolds,
    trainSplitMethod, setTrainSplitMethod,
    trainIterativeMode, setTrainIterativeMode,
    trainTargetPrecision, setTrainTargetPrecision,
    trainTargetRecall, setTrainTargetRecall,
    trainTargetConfidence, setTrainTargetConfidence,
    trainIterMax, setTrainIterMax,
    trainHardWeightBoost, setTrainHardWeightBoost,
    trainContextExpand, setTrainContextExpand,
    trainAugmentEnabled, setTrainAugmentEnabled,
    trainAugmentHFlipProb, setTrainAugmentHFlipProb,
    trainAugmentVFlipProb, setTrainAugmentVFlipProb,
    trainAugmentRotate90Prob, setTrainAugmentRotate90Prob,
    trainAugmentBrightness, setTrainAugmentBrightness,
    trainAugmentContrast, setTrainAugmentContrast,
    trainAugmentNoiseStd, setTrainAugmentNoiseStd,
    trainOutputStride, setTrainOutputStride,
    trainLearningRate, setTrainLearningRate,
    trainUseClassWeights, setTrainUseClassWeights,
    trainUseAutoClassWeightStrength, setTrainUseAutoClassWeightStrength,
    trainClassWeightStrength, setTrainClassWeightStrength,
    trainUseAutoBackgroundBoost, setTrainUseAutoBackgroundBoost,
    trainBackgroundWeightBoost, setTrainBackgroundWeightBoost,
    trainEarlyStoppingPatience, setTrainEarlyStoppingPatience,
    trainMinEpochs, setTrainMinEpochs,
    trainModelName, setTrainModelName,
    trainMemo, setTrainMemo,
    trainBaseChannels, setTrainBaseChannels,
    trainArch, setTrainArch,
    trainLossType, setTrainLossType,
    trainDeepSupervision, setTrainDeepSupervision,
    trainFrequencyMap, setTrainFrequencyMap,
    trainUseAutoMinArea, setTrainUseAutoMinArea,
    trainMinArea, setTrainMinArea,
    trainInstanceModelSize, setTrainInstanceModelSize,
    trainInstancePatchAuto, setTrainInstancePatchAuto,
    trainInstancePatchSize, setTrainInstancePatchSize,
    trainInstanceNTrain, setTrainInstanceNTrain,
    trainInstanceNVal, setTrainInstanceNVal,
    trainInstanceObjectsMin, setTrainInstanceObjectsMin,
    trainInstanceObjectsMax, setTrainInstanceObjectsMax,
    trainInstanceStackPairProb, setTrainInstanceStackPairProb,
    trainInstanceArrangement, setTrainInstanceArrangement,
    trainInstanceSeed, setTrainInstanceSeed,
    trainInstanceAreaBandMin, setTrainInstanceAreaBandMin,
    trainInstanceAreaBandMax, setTrainInstanceAreaBandMax,
    hyperParamsOpen, setHyperParamsOpen,
    useDinov2, setUseDinov2,
    useAutoConfig, setUseAutoConfig,
    buildPayload,
  };
}
