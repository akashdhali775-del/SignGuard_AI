# IAM OCR Training Preparation — Stage 1

**Project:** `E:\SignGuard_AI`  
**Scope:** environment and data readiness inspection; proposed new-model configuration only. **Training was not started.** No packages were installed or upgraded. Existing checkpoints, vocabulary, annotations, production source, and other recognition modules were not modified.

## Environment inspection

| Item | Observed |
|---|---|
| Project environment | `E:\SignGuard_AI\.venv` |
| Python | 3.12.8, 64-bit Windows |
| TensorFlow | 2.22.0 |
| Keras | 3.16.0 |
| TensorFlow/Keras relationship | `tf.keras` reports 3.16.0 and shares the same `Model` class as installed Keras; `tf.keras.backend.ctc_batch_cost` and `keras.ops.ctc_loss` are present. |
| GPU | No GPU devices visible. TensorFlow reports it was not built with CUDA and warns native Windows TensorFlow 2.11+ does not use CUDA GPUs. The observed runtime is CPU-only. |
| CPU/RAM at inspection | 4 logical processors reported; 8.48 GB total RAM, about 1.11 GB available at the time of inspection. Available RAM varies with other processes. |
| E: drive | 533.27 GB total; 524.86 GB available at inspection. |

**Compatibility assessment:** TensorFlow and Keras imports and their model API identity are compatible in this environment. There is no usable GPU in the current native Windows runtime, so training would run on CPU. The low available RAM is a material constraint; before any training run, close memory-heavy processes and recheck available memory. No dependency changes are recommended in this preparation stage.

## Annotation and image verification

Image root: `E:\IAM_Dataset_Extracted\iam_words\words`  
Annotation directory: `E:\IAM_Processed_Dataset`

All three CSVs have columns `word_id`, `writer_id`, `form_id`, `image_path`, `transcription`, `tag`, `gray_level`, `x`, `y`, `width`, and `height`.

| Split | Rows | Distinct writers | Local image paths found | Empty labels | Characters outside vocabulary | Mean transcription length | Longest transcription |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 27,930 | 22 | 27,930 | 0 | 0 | 4.32 | 19 |
| Validation | 4,050 | 3 | 4,050 | 0 | 0 | 4.17 | 16 |
| Test | 6,198 | 3 | 6,198 | 0 | 0 | 4.39 | 16 |

- Each CSV `image_path` points to a Kaggle mount path. Removing the prefix through `iam_words/words/` and resolving the remaining relative path under the local image root matched every row to an existing image. The CSVs themselves were not changed.
- **Writer separation is verified:** pairwise writer-ID intersections are empty for train/validation, train/test, and validation/test. Word-ID intersections are also zero for every pair.
- Sample images opened as grayscale PNG (`L`). Example source dimensions included 135×80, 405×82, 49×55, and 423×59. Images have variable aspect ratios and widths.
- At a 64-pixel image height, annotation dimensions imply a 95th-percentile width around 329–356 pixels, a 99th-percentile width around 394–470 pixels, and a maximum around 701–1,011 pixels depending on split. This supports variable-width batching or bucketing; blindly resizing every word to 256 pixels wide risks distortion or loss of content.

## Vocabulary and CTC convention

- The existing vocabulary has 76 distinct characters with indices 1–76 and `blank_index: 0`; `num_classes` is 77.
- Every transcription in train, validation, and test uses only characters represented in the vocabulary.
- The proposed new model should emit 77 class logits per time step and use CTC with blank class 0. Labels should retain the vocabulary's 1–76 indices; padding in label tensors must not be confused with the CTC blank.
- The old checkpoint at `backend\artifacts\handwriting\iam_crnn_restored.weights.h5` is to be preserved. It is not the initialization source for the new model.

## Proposed new training configuration

This is a fresh, explicit configuration for a newly trained model. It does not claim to recover the old model's missing preprocessing or graph settings.

| Setting | Proposal | Reason |
|---|---|---|
| Task/data unit | IAM word-image recognition using the existing train and validation splits; keep test split untouched until final evaluation | CSV rows are word crops and writer splits are already disjoint. |
| Image channels | Convert to grayscale, shape `(height, width, 1)`, float32 | Source samples inspected are grayscale; one input channel keeps compute and memory lower. |
| Image height | Resize proportionally to 64 pixels high | A stable handwriting scale while avoiding geometric stretching. |
| Image width | Preserve aspect ratio; pad to a multiple of 4 within width buckets. Use variable-width model input; do not crop. | Word widths vary considerably, and the long tail exceeds 256 pixels at 64-pixel height. |
| Pixel scaling/polarity | Convert pixel intensity to `[0,1]`, retain black ink on light background | A simple documented convention for this new training run. It is a chosen new convention, not recovered history. |
| CNN | Conv2D blocks with 32, 64, and 128 filters; two 2×2 max-pooling stages | Provides a conventional CRNN visual encoder while reducing height and width by 4 overall. Width after pooling defines the CTC time dimension. |
| Sequence model | One bidirectional LSTM with 128 units per direction, return sequences | Provides contextual word-level features. This size is a capacity/compute compromise for the available CPU. |
| Output | Dense 77-way projection per time step; softmax for CTC probabilities (or logits if the selected CTC loss API expects logits) | Matches the current character inventory and blank convention. Keep loss API/output convention internally consistent. |
| Optimizer | Adam, initial learning rate `3e-4`; reduce by 0.5 after 3 validation-CER plateaus, floor `1e-5` | Conservative starting rate for CTC training; validation behavior controls adjustment. |
| Batch size | Start at 2 on the inspected machine; bucket batches by image width. Increase to 4 only after observing stable memory use. | CPU-only runtime and about 1.11 GB free RAM at inspection make large batches risky. |
| Epoch limit | 50 maximum; early stopping after 8 epochs without validation-CER improvement | Allows learning while limiting wasted CPU time and overfitting. |
| Reproducibility | Fixed random seed (42), record package versions/config, and preserve split CSVs unchanged | Makes the run and its evaluation auditable. |

The default minimum pooled width must leave enough CTC time steps for the target transcription, including adjacent repeated characters. The training pipeline should calculate and validate per-example CTC input lengths from each actual padded width and fail clearly if any target cannot fit. Width buckets should keep padding efficient while retaining the full image; the rare very wide samples should use their own bucket rather than being silently cropped.

### Validation checkpoint selection

After each epoch, decode the complete validation split with greedy CTC decoding using blank index 0 and the existing vocabulary. Compute corpus character error rate as total edit distance divided by total reference-character count. Save a new checkpoint under `ml\handwriting\checkpoints\new_iam_model\` only when validation CER improves; record the epoch, validation CER, validation WER, and validation loss alongside it. Early stopping should monitor validation CER and retain the lowest-CER checkpoint. Do not select a checkpoint using training loss or test-set results. Run the test split once after model/configuration selection, for final held-out evaluation.

## Directories prepared

The following requested directories now exist:

- `ml\handwriting\training\`
- `ml\handwriting\config\`
- `ml\handwriting\checkpoints\new_iam_model\`
- `reports\iam_training\`

No training script, config file, checkpoint, or production API change was created in Stage 1; this file records the proposed configuration and preparation findings only.

## Stage 1 readiness summary

The annotations, writer separation, local image resolution, and vocabulary are ready for a new-model pipeline. The environment is import-compatible but CPU-only, and free RAM was low at inspection. The proposed width-bucketed CRNN can preserve long word images and select a checkpoint by validation CER. Before training begins, recheck available RAM and estimate CPU training time; move to a GPU-enabled Linux/WSL environment if practical, without changing the dataset or old checkpoint.
