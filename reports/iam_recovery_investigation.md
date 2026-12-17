# IAM CRNN Recovery Investigation

**Project:** `E:\SignGuard_AI`  
**Investigation scope:** local dataset documentation, recovered project and backup files, IAM checkpoints and training log, vocabulary, reconstructed architecture, and prior diagnostic results. No model was trained or fine-tuned, and no checkpoint, vocabulary, annotation, preprocessing, or production source file was changed.

## Findings at a glance

- **Confirmed:** the available checkpoint tensors strictly load into the current nested reconstruction; the reconstruction produces the historically reported tensor shape `(batch, 64, 77)` in a forward pass.
- **Confirmed:** the checkpoint stores enough tensor dimensions to establish the bidirectional LSTM's 128 units per direction, its 2048-feature input, and a 77-class dense output.
- **Unknown:** the weight files do not preserve the original graph configuration for unweighted layers, the original image preprocessing, sequence-length calculation, or CTC decoding implementation.
- **Confirmed:** the candidate preprocessing used for the real-image diagnostic gives substantially lower results on validation and test than on the 100-sample training subset. This is evidence about that diagnostic setup, not a verified diagnosis of the original model's training or generalization behavior.

## 1. Local IAM dataset documentation and metadata

- **Confirmed:** the extracted dataset is under `E:\IAM_Dataset_Extracted\iam_words`; its image hierarchy is `words\`, and its word annotation file is `words.txt`. The archive extraction also contains `E:\IAM_Dataset_Extracted\words_new.txt`.
- **Confirmed:** the `words.txt` header describes word IDs, segmentation status, bounding-box fields, and the transcription. It documents IAM word annotations; it does not document this CRNN's training pipeline.
- **Confirmed:** the local dataset files inspected did not include a model-specific README, training configuration, preprocessing configuration, or inference configuration that specifies how the checkpoint was trained.
- **Unknown:** whether `words_new.txt` was used by the original model training. Its presence does not establish that relationship.
- **Unknown:** whether the model's original training samples were cropped or prepared from these exact local files in the same way as the current annotations and evaluator.

## 2. Search for original training implementation

- **Confirmed:** searches of the active project, the recovered project backup, `E:\handwriting`, the processed IAM dataset, and the extracted IAM dataset found no original IAM model-training notebook/script or saved implementation containing the original end-to-end data generator, preprocessing, model configuration, and decoder.
- **Confirmed:** the active `ml\handwriting` files inspected contain no recoverable training implementation; the recent reconstruction and evaluation scripts are diagnostic/candidate implementations, not historical source.
- **Confirmed:** the backup's available dataset configuration records Kaggle/local dataset paths, but does not define the original model or image preparation pipeline.
- **Unknown:** whether additional original code still exists in an unsearched remote Kaggle session or an unavailable backup. No such source was available in the inspected local files.

## 3. What the checkpoint tensors establish

The restored checkpoint is `backend\artifacts\handwriting\iam_crnn_restored.weights.h5`. The additional `E:\handwriting\best_iam_crnn.weights.h5` checkpoint has the same 14 model tensors and their values, while also containing training/optimizer wrapper state.

| Evidence | Classification | What it establishes |
|---|---|---|
| Conv kernels `(3,3,1,32)`, `(3,3,32,64)`, `(3,3,64,128)` and biases `(32,)`, `(64,)`, `(128,)` | **Confirmed** | Three convolutional weight sets with filter counts 32, 64, and 128; the first convolution receives one channel. This does not establish whether that channel held grayscale or binary pixels. |
| Each LSTM direction has kernel `(2048,512)`, recurrent kernel `(128,512)`, and bias `(512,)` | **Confirmed** | A Keras LSTM gate width of 512 (`4 × 128`), 128 recurrent units per direction, and 2048 input features per direction. |
| Dense kernel `(256,77)` and bias `(77,)` | **Confirmed** | The output projection has 77 classes and receives 256 features, consistent with concatenating two 128-unit directions. |
| Two `MaxPooling2D` groups, one `Permute`, one `Reshape`, one bidirectional LSTM, one `Dropout`, and one dense group in the saved hierarchy | **Confirmed** | Those layer types/weighted-object organization are represented in the HDF5 hierarchy. The saved groups do not encode their full layer configuration. |
| Pool window, strides, padding, precise CNN activation/padding, permutation axes, reshape config, dropout rate, and recurrent options | **Unknown** | These settings are not recoverable from the listed weight dimensions and weight-only checkpoint hierarchy alone. |

### Pooling and feature geometry

- **Confirmed:** the model input reported in the historical reconstruction and exercised by the current reconstruction is `(batch, 64, 256, 1)`, and its output is `(batch, 64, 77)`.
- **Strongly inferred:** two conventional 2×2 pooling operations with stride 2, together with the candidate permutation, would reduce image width 256 to 64 time steps and image height 64 to 16; flattening 16×128 channels gives the LSTM's 2048 input features. This is a dimensionally consistent explanation of the saved tensors and output sequence length.
- **Unknown:** that specific pool size, stride, padding, ordering, or reshape/permutation was used in the original graph. Other layer configurations can produce compatible dimensions and weight shapes.

## 4. Checkpoint metadata, CTC, and vocabulary

- **Confirmed:** the restored checkpoint is a weights file with nested layer/variable groups and 14 model tensors; it does not contain a complete serialized model configuration or preprocessing function.
- **Confirmed:** the additional `best_iam_crnn.weights.h5` is about 28.2 MB, versus about 9.4 MB for the restored weights file. It includes training-wrapper/optimizer groups in addition to the model weights. The model tensor values match the restored checkpoint's 14 tensors.
- **Confirmed:** the additional file contains wrapper-related groups corresponding to image/label/input-length/label-length inputs and a Lambda group named for `ctc_loss`; it also has optimizer state, including iteration 24446 and a learning rate value of approximately 0.0005.
- **Confirmed:** those groups do not preserve a usable Lambda function body, full CTC wrapper/model configuration, decoder implementation, or image preprocessing configuration. The optimizer slots do not reveal those missing settings.
- **Confirmed:** `iam_vocabulary.json` defines 76 characters at indices 1–76, with class 0 reserved as blank and 77 total output classes.
- **Strongly inferred:** the 77 outputs and the vocabulary's blank-at-zero convention are intended to be used with CTC. This is consistent with the checkpoint's CTC loss wrapper groups and the supplied vocabulary.
- **Unknown:** the original decoder's exact options, including whether it used greedy or beam decoding, its merge-repeated behavior, and its exact input-length calculation. The current experimental evaluator uses TensorFlow greedy CTC decoding with blank index 0; that is the evaluator's configuration and does not prove it was the historical one.

## 5. Training log and optimizer-state evidence

- **Confirmed:** `E:\handwriting\training_log.csv` has columns `epoch`, `learning_rate`, `loss`, and `val_loss`, with nine rows (epoch 0 appears twice; then epochs 1 through 7). The logged learning rate is approximately `0.0005` throughout.
- **Confirmed:** training loss decreases from approximately 11.97/12.01 in the two epoch-0 rows to 1.663 at epoch 7. Validation loss decreases from 9.010/8.884 to a minimum of 4.254 at epoch 6, then rises to 4.373 at epoch 7. The log contains no accuracy metric.
- **Strongly inferred:** the divergence between continued training-loss reduction and the epoch-7 validation-loss increase is consistent with some overfitting during the logged period. This short log alone cannot establish the cause of current recognition errors.
- **Confirmed:** the additional checkpoint's optimizer state and saved learning rate are consistent with the log's approximate learning rate; the checkpoint also records an optimizer iteration count.
- **Unknown:** optimizer class/configuration beyond what the stored state names suggest, training batch size, data split construction, augmentation, stopping/checkpoint selection policy, and whether the log and checkpoint represent the same exact training run. The available files do not establish these details.

## 6. Comparison with the current reconstruction

- **Confirmed:** `scripts/test_iam_nested_reconstruction.py` builds an outer image-input wrapper around a nested Functional model and strictly loads all 14 expected tensors without partial loading. Its random-input forward pass has shape `(1,64,77)` with finite values, and the vocabulary is compatible with 77 output classes.
- **Confirmed:** the current candidate includes three convolutions (32/64/128), two pooling layers, a permutation and reshape, a bidirectional 128-unit-per-direction LSTM, dropout, and a 77-class dense output. Its weighted layer shapes agree with the checkpoint.
- **Strongly inferred:** the candidate's high-level weighted architecture is a plausible match to the checkpoint, given the exact tensor compatibility and matching known dimensions.
- **Unknown:** whether all unweighted layer settings and the candidate graph's precise topology match the original training graph. Strict weight loading verifies tensor compatibility, not equivalence of every operation.
- **Unknown:** whether the experimental grayscale, direct resize to 256×64, and `/255` preprocessing matches original training. Prior preprocessing trials on 20 examples did not recover a better-performing alternative, but cannot identify the historical preprocessing.

## 7. Interpretation of the real-image diagnostic

The prior diagnostic used the current reconstruction, Candidate A preprocessing, the local CSV splits, and a deterministic subset (100 train, 100 validation, 500 test; random state 42).

| Split | CER | WER | Exact word accuracy | Mean blank-argmax frames | Samples with ≥80% blank frames |
|---|---:|---:|---:|---:|---:|
| Train (100) | 0.2895 | 0.7200 | 28% | 0.899 | 91/100 |
| Validation (100) | 0.4855 | 0.9300 | 7% | 0.929 | 97/100 |
| Test (500) | 0.4046 | 0.8260 | 17.4% | 0.919 | 481/500 |

- **Confirmed:** these are results from the candidate model and experimental preprocessing on the selected subsets; they are not results from a verified original inference pipeline and do not establish the model's training accuracy.
- **Confirmed:** the model emits nonempty decodes for these samples, while the per-frame argmax is blank-heavy under the current setup. The decoder combines frame predictions, so blank-heavy frame argmax is a diagnostic observation, not by itself proof of a decoding defect.
- **Strongly inferred:** the large train/validation gap in these selected subsets is consistent with either generalization difficulty or a mismatch in reconstruction/preprocessing/data handling. The current evidence cannot isolate which factor dominates.
- **Unknown:** whether poor scores primarily reflect training quality, train/test distribution, preprocessing mismatch, graph mismatch, annotation alignment, or a combination. The original pipeline needed to distinguish these explanations was not recovered.

## 8. Recovery assessment

- **Confirmed:** the tensor checkpoint establishes recurrent width/directionality, dense class count, and convolution filter widths; strict loading shows the present nested candidate is compatible at the weight level.
- **Confirmed:** the dataset documentation, training log, and optimizer state add context but do not contain the missing original preprocessing and inference configuration described above.
- **Unknown:** the exact original end-to-end model and inference pipeline cannot be established from the available local evidence; current predictions therefore cannot be treated as representative of a verified original pipeline.

**Recommendation: B. Original configuration cannot be recovered reliably; retraining is recommended.**
