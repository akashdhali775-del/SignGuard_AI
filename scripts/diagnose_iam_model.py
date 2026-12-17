"""Diagnostic evaluation of the reconstructed IAM CRNN across data splits.

This script does not train or update the model. Candidate-A preprocessing is
used unchanged; the original training preprocessing remains unknown.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf

from test_iam_nested_reconstruction import (
    CHECKPOINT_PATH,
    VOCABULARY_PATH,
    build_nested_model,
    inspect_checkpoint,
    validate_vocabulary,
    verify_loaded_tensors,
)
from test_iam_real_samples import greedy_ctc_decode, levenshtein_distance, rebase_csv_image_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_ROOT = Path("E:/IAM_Processed_Dataset")
IMAGE_ROOT = Path("E:/IAM_Dataset_Extracted/iam_words/words")
TRAINING_LOG = Path("E:/handwriting/training_log.csv")
OUTPUT_CSV = PROJECT_ROOT / "reports" / "iam_model_diagnostic.csv"
SPLITS = {"train": 100, "validation": 100, "test": 500}
RANDOM_STATE = 42
BATCH_SIZE = 32
BLANK_HEAVY_THRESHOLD = 0.80
REPEATED_RUN_THRESHOLD = 3


def preprocess_candidate_a(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    image = cv2.resize(image, (256, 64), interpolation=cv2.INTER_AREA)
    return (image.astype(np.float32) / 255.0).reshape(1, 64, 256, 1)


def load_split_samples(split: str, count: int, allowed: set[str]) -> list[dict]:
    csv_path = ANNOTATION_ROOT / f"iam_{split}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {split} annotation CSV: {csv_path}")
    frame = pd.read_csv(csv_path)
    required = {"word_id", "image_path", "transcription"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{csv_path} missing required columns {sorted(required-frame.columns)}")
    if len(frame) < count:
        raise ValueError(f"{split}: requested {count} rows but found {len(frame)}")

    selected = frame.sample(n=count, random_state=RANDOM_STATE).reset_index()
    samples = []
    for sample_number, row in selected.iterrows():
        actual = str(row["transcription"])
        if not actual or not set(actual).issubset(allowed):
            raise ValueError(f"Unsupported vocabulary text for {row['word_id']}: {actual!r}")
        image_path = rebase_csv_image_path(
            str(row["image_path"]), csv_path, [IMAGE_ROOT]
        )
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image for {row['word_id']}: {image_path}")
        samples.append({
            "split": split,
            "sample_number": sample_number + 1,
            "source_row_index": int(row["index"]),
            "word_id": str(row["word_id"]),
            "image_path": image_path,
            "actual": actual,
        })
    return samples


def character_run_length(text: str) -> int:
    if not text:
        return 0
    longest = current = 1
    for previous, character in zip(text, text[1:]):
        current = current + 1 if character == previous else 1
        longest = max(longest, current)
    return longest


def raw_path_diagnostics(probabilities: np.ndarray) -> tuple[float, float]:
    path = np.argmax(probabilities, axis=-1)
    blank_fraction = float(np.mean(path == 0))
    repeated_adjacent = sum(
        int(left == right and left != 0)
        for left, right in zip(path, path[1:])
    )
    nonblank_frames = int(np.sum(path != 0))
    repeat_fraction = repeated_adjacent / max(1, nonblank_frames - 1)
    return blank_fraction, float(repeat_fraction)


def evaluate_split(model, vocabulary: dict, samples: list[dict]):
    start_time = time.perf_counter()
    sample_results = [None] * len(samples)
    inference_seconds = 0.0

    for start in range(0, len(samples), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(samples))
        batch_samples = samples[start:stop]
        try:
            batch = np.concatenate(
                [preprocess_candidate_a(sample["image_path"]) for sample in batch_samples],
                axis=0,
            )
            if batch.shape != (len(batch_samples), 64, 256, 1):
                raise ValueError(f"Unexpected model input batch shape: {batch.shape}")
            inference_start = time.perf_counter()
            outputs = model(batch, training=False).numpy()
            inference_seconds += time.perf_counter() - inference_start
            if outputs.shape != (len(batch_samples), 64, 77):
                raise ValueError(f"Unexpected output batch shape: {outputs.shape}")
            if not np.all(np.isfinite(outputs)):
                raise ValueError("Model returned NaN or infinity")

            for offset, probabilities in enumerate(outputs):
                predicted, invalid_ids = greedy_ctc_decode(
                    probabilities, vocabulary["num_to_char"]
                )
                blank_fraction, raw_repeat_fraction = raw_path_diagnostics(probabilities)
                actual = batch_samples[offset]["actual"]
                edits = levenshtein_distance(actual, predicted)
                sample_results[start + offset] = {
                    "predicted": predicted,
                    "invalid_ids": invalid_ids,
                    "error": None,
                    "edits": edits,
                    "exact": actual == predicted,
                    "blank_fraction": blank_fraction,
                    "raw_repeat_fraction": raw_repeat_fraction,
                    "decoded_repeat_run": character_run_length(predicted),
                }
        except Exception as batch_error:
            # Retry samples individually so errors are attributed per item.
            print(f"{samples[start]['split']} batch {start + 1}-{stop} error: {batch_error}")
            for offset, sample in enumerate(batch_samples):
                try:
                    item = preprocess_candidate_a(sample["image_path"])
                    inference_start = time.perf_counter()
                    output = model(item, training=False).numpy()
                    inference_seconds += time.perf_counter() - inference_start
                    if output.shape != (1, 64, 77) or not np.all(np.isfinite(output)):
                        raise ValueError(f"Invalid output shape/data: {output.shape}")
                    probabilities = output[0]
                    predicted, invalid_ids = greedy_ctc_decode(
                        probabilities, vocabulary["num_to_char"]
                    )
                    blank_fraction, raw_repeat_fraction = raw_path_diagnostics(probabilities)
                    actual = sample["actual"]
                    sample_results[start + offset] = {
                        "predicted": predicted,
                        "invalid_ids": invalid_ids,
                        "error": None,
                        "edits": levenshtein_distance(actual, predicted),
                        "exact": actual == predicted,
                        "blank_fraction": blank_fraction,
                        "raw_repeat_fraction": raw_repeat_fraction,
                        "decoded_repeat_run": character_run_length(predicted),
                    }
                except Exception as item_error:
                    sample_results[start + offset] = {
                        "predicted": "",
                        "invalid_ids": [],
                        "error": f"{type(item_error).__name__}: {item_error}",
                        "edits": len(sample["actual"]),
                        "exact": False,
                        "blank_fraction": None,
                        "raw_repeat_fraction": None,
                        "decoded_repeat_run": 0,
                    }

    wall_seconds = time.perf_counter() - start_time
    total_edits = sum(result["edits"] for result in sample_results)
    total_chars = sum(len(sample["actual"]) for sample in samples)
    exact_count = sum(int(result["exact"]) for result in sample_results)
    word_errors = len(samples) - exact_count
    predicted_lengths = [len(result["predicted"]) for result in sample_results]
    actual_lengths = [len(sample["actual"]) for sample in samples]
    valid_blank = [r["blank_fraction"] for r in sample_results if r["blank_fraction"] is not None]
    valid_repeat = [r["raw_repeat_fraction"] for r in sample_results if r["raw_repeat_fraction"] is not None]
    empty_count = sum(not result["predicted"] for result in sample_results)
    invalid_count = sum(bool(result["invalid_ids"]) for result in sample_results)
    failures = sum(result["error"] is not None for result in sample_results)
    blank_heavy_count = sum(value >= BLANK_HEAVY_THRESHOLD for value in valid_blank)
    repeated_count = sum(
        result["decoded_repeat_run"] >= REPEATED_RUN_THRESHOLD
        for result in sample_results
    )

    summary = {
        "samples": len(samples),
        "cer": total_edits / max(1, total_chars),
        "wer": word_errors / len(samples),
        "exact_word_accuracy": exact_count / len(samples),
        "average_actual_length": float(np.mean(actual_lengths)),
        "average_predicted_length": float(np.mean(predicted_lengths)),
        "empty_predictions": empty_count,
        "invalid_predictions": invalid_count,
        "inference_failures": failures,
        "mean_blank_frame_fraction": float(np.mean(valid_blank)) if valid_blank else None,
        "blank_heavy_count_ge_80pct": blank_heavy_count,
        "mean_raw_adjacent_repeat_fraction": float(np.mean(valid_repeat)) if valid_repeat else None,
        "decoded_outputs_with_run_ge_3": repeated_count,
        "mean_decoded_max_character_run": float(np.mean(
            [r["decoded_repeat_run"] for r in sample_results]
        )),
        "inference_seconds": inference_seconds,
        "wall_seconds": wall_seconds,
    }
    return sample_results, summary


def inspect_training_log() -> dict:
    if not TRAINING_LOG.is_file():
        return {"available": False}
    frame = pd.read_csv(TRAINING_LOG)
    result = {
        "available": True,
        "rows": len(frame),
        "columns": list(frame.columns),
        "epochs": sorted(frame["epoch"].unique().tolist()) if "epoch" in frame else [],
        "learning_rates": sorted(frame["learning_rate"].unique().tolist()) if "learning_rate" in frame else [],
        "duplicate_epoch_rows": int(frame["epoch"].duplicated(keep=False).sum()) if "epoch" in frame else 0,
    }
    if "val_loss" in frame:
        best_index = frame["val_loss"].idxmin()
        result["best_logged_val_loss"] = float(frame.loc[best_index, "val_loss"])
        result["best_logged_val_loss_epoch"] = int(frame.loc[best_index, "epoch"])
    result["final_logged_train_loss"] = float(frame.iloc[-1]["loss"]) if "loss" in frame else None
    result["final_logged_val_loss"] = float(frame.iloc[-1]["val_loss"]) if "val_loss" in frame else None
    return result


def inspect_checkpoint_metadata() -> dict:
    with h5py.File(CHECKPOINT_PATH, "r") as checkpoint:
        names = []
        checkpoint.visititems(lambda name, obj: names.append(name)
                              if isinstance(obj, h5py.Dataset) else None)
        return {
            "root_attributes": dict(checkpoint.attrs),
            "root_groups": list(checkpoint.keys()),
            "root_model_name": checkpoint.get("vars", {}).attrs.get("name") if "vars" in checkpoint else None,
            "nested_model_name": checkpoint.get("layers/functional/vars", {}).attrs.get("name")
            if "layers/functional/vars" in checkpoint else None,
            "has_serialized_model_config": any("model_config" in key.lower() for key in checkpoint.attrs),
            "lambda_group_present": "layers/lambda" in checkpoint,
            "tensor_dataset_count": len([name for name in names if name.startswith("layers/functional/layers/")]),
        }


def print_model_configuration(model: tf.keras.Model, checkpoint_metadata: dict) -> None:
    print("\nReconstructed candidate model configuration:")
    print("outer model:", model.name, "input:", model.input_shape, "output:", model.output_shape)
    inner = model.get_layer("functional")
    print("inner model:", inner.name, "input:", inner.input_shape, "output:", inner.output_shape)
    for layer in inner.layers:
        config = layer.get_config()
        if isinstance(layer, tf.keras.layers.Conv2D):
            print("Conv2D", layer.name, {
                "filters": config["filters"], "kernel_size": config["kernel_size"],
                "strides": config["strides"], "padding": config["padding"],
                "activation": config["activation"],
            })
        elif isinstance(layer, tf.keras.layers.MaxPooling2D):
            print("MaxPooling2D", layer.name, {
                "pool_size": config["pool_size"], "strides": config["strides"],
                "padding": config["padding"],
                "evidence": "candidate reconstruction setting; checkpoint stores no pool config",
            })
        elif isinstance(layer, tf.keras.layers.Permute):
            print("Permute", layer.name, "dims:", config["dims"])
        elif isinstance(layer, tf.keras.layers.Reshape):
            print("Reshape", layer.name, "target_shape:", config["target_shape"])
        elif isinstance(layer, tf.keras.layers.Bidirectional):
            rnn = layer.forward_layer
            rnn_config = rnn.get_config()
            print("Bidirectional LSTM", {
                "units_per_direction": rnn_config["units"],
                "return_sequences": rnn_config["return_sequences"],
                "activation": rnn_config["activation"],
                "recurrent_activation": rnn_config["recurrent_activation"],
                "merge_mode": config["merge_mode"],
            })
        elif isinstance(layer, tf.keras.layers.Dropout):
            print("Dropout", layer.name, "rate:", config["rate"],
                  "(candidate value; not encoded in checkpoint)")
        elif isinstance(layer, tf.keras.layers.Dense):
            print("Dense", layer.name, "units:", config["units"],
                  "activation:", config["activation"])
    print("checkpoint metadata:", checkpoint_metadata)
    print("CTC decoding: tf.nn.ctc_greedy_decoder, blank_index=0, merge_repeated=True")


def main() -> None:
    started = time.perf_counter()
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(IMAGE_ROOT)
    validate_vocabulary()
    vocabulary = json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))
    allowed = set(vocabulary["char_to_num"])
    split_samples = {
        split: load_split_samples(split, count, allowed)
        for split, count in SPLITS.items()
    }

    checkpoint_tensors = inspect_checkpoint()
    model = build_nested_model()
    model.load_weights(str(CHECKPOINT_PATH))
    tensor_count = verify_loaded_tensors(model, checkpoint_tensors)
    checkpoint_metadata = inspect_checkpoint_metadata()
    print_model_configuration(model, checkpoint_metadata)
    print(f"Strict checkpoint load verified {tensor_count} tensors")

    training_log = inspect_training_log()
    print("\nTraining log comparison:", training_log)
    if training_log.get("available"):
        print("Training log provides losses/LR only; it does not store OCR metrics or preprocessing.")

    all_sample_rows = []
    summaries = {}
    for split, samples in split_samples.items():
        print(f"\nEvaluating {split}: {len(samples)} deterministic samples, random_state={RANDOM_STATE}")
        results, summary = evaluate_split(model, vocabulary, samples)
        summaries[split] = summary
        print(
            f"{split}: CER={summary['cer']:.4f} WER={summary['wer']:.4f} "
            f"exact_word_accuracy={summary['exact_word_accuracy']:.4f}; "
            f"avg lengths actual={summary['average_actual_length']:.2f} "
            f"predicted={summary['average_predicted_length']:.2f}; "
            f"blank_frames_mean={summary['mean_blank_frame_fraction']:.3f} "
            f"blank-heavy(>=80%)={summary['blank_heavy_count_ge_80pct']}; "
            f"repeat-run(>=3)={summary['decoded_outputs_with_run_ge_3']}; "
            f"empty={summary['empty_predictions']} invalid={summary['invalid_predictions']} "
            f"failures={summary['inference_failures']}; "
            f"inference={summary['inference_seconds']:.2f}s wall={summary['wall_seconds']:.2f}s"
        )

        correct_indices = [i for i, result in enumerate(results) if result["exact"]]
        incorrect_indices = [i for i, result in enumerate(results) if not result["exact"]]
        examples = correct_indices[:5] + incorrect_indices[:5]
        if len(examples) < 10:
            seen = set(examples)
            examples.extend(i for i in range(len(samples)) if i not in seen)
        print(f"{split} prediction examples (correct then incorrect where available):")

        for i, (sample, result) in enumerate(zip(samples, results)):
            all_sample_rows.append({
                "record_type": "sample",
                "split": split,
                "sample_number": sample["sample_number"],
                "source_row_index": sample["source_row_index"],
                "word_id": sample["word_id"],
                "image_path": str(sample["image_path"]),
                "actual": sample["actual"],
                "predicted": result["predicted"],
                "sample_cer": result["edits"] / max(1, len(sample["actual"])),
                "sample_wer": int(not result["exact"]),
                "exact_match": int(result["exact"]),
                "actual_length": len(sample["actual"]),
                "predicted_length": len(result["predicted"]),
                "blank_frame_fraction": result["blank_fraction"],
                "raw_adjacent_repeat_fraction": result["raw_repeat_fraction"],
                "decoded_max_character_run": result["decoded_repeat_run"],
                "empty_prediction": int(not result["predicted"]),
                "invalid_prediction": int(bool(result["invalid_ids"])),
                "inference_failure": int(result["error"] is not None),
                "invalid_ids": repr(result["invalid_ids"]),
                "error": result["error"] or "",
                "split_inference_seconds": summary["inference_seconds"],
                "aggregate_cer": "",
                "aggregate_wer": "",
                "exact_word_accuracy": "",
            })
            if i in examples:
                print(
                    f"  {sample['word_id']} actual={sample['actual']!r} "
                    f"predicted={result['predicted']!r} "
                    f"blank={result['blank_fraction']} "
                    f"raw_repeat={result['raw_repeat_fraction']}"
                )

        all_sample_rows.append({
            "record_type": "aggregate",
            "split": split,
            "sample_number": "",
            "source_row_index": "",
            "word_id": "ALL",
            "image_path": "",
            "actual": "",
            "predicted": "",
            "sample_cer": "",
            "sample_wer": "",
            "exact_match": "",
            "actual_length": summary["average_actual_length"],
            "predicted_length": summary["average_predicted_length"],
            "blank_frame_fraction": summary["mean_blank_frame_fraction"],
            "raw_adjacent_repeat_fraction": summary["mean_raw_adjacent_repeat_fraction"],
            "decoded_max_character_run": summary["mean_decoded_max_character_run"],
            "empty_prediction": summary["empty_predictions"],
            "invalid_prediction": summary["invalid_predictions"],
            "inference_failure": summary["inference_failures"],
            "invalid_ids": "",
            "error": "",
            "split_inference_seconds": summary["inference_seconds"],
            "aggregate_cer": summary["cer"],
            "aggregate_wer": summary["wer"],
            "exact_word_accuracy": summary["exact_word_accuracy"],
        })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    columns = list(all_sample_rows[0])
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_sample_rows)

    print(f"\nResults saved to {OUTPUT_CSV}")
    print(f"Total diagnostic runtime: {time.perf_counter() - started:.2f}s")
    print(
        "Preprocessing note: grayscale, direct resize to 256x64 using INTER_AREA, "
        "float32 / 255, no inversion; original IAM training preprocessing remains unknown."
    )
    print(
        "Checkpoint note: the weights-only H5 confirms tensor values and hierarchy, "
        "but does not serialize full model config or preprocessing. Pooling, dropout, "
        "and activation settings printed above are candidate reconstruction settings "
        "unless independently recorded in source."
    )


if __name__ == "__main__":
    main()
