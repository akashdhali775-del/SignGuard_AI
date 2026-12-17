"""Evaluate IAM preprocessing candidates A and D on a seeded 500-word sample.

This experiment does not train or alter the model. The original training
preprocessing is unknown, so neither candidate is treated as authoritative.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from test_iam_nested_reconstruction import (
    CHECKPOINT_PATH,
    VOCABULARY_PATH,
    build_nested_model,
    inspect_checkpoint,
    validate_vocabulary,
    verify_loaded_tensors,
)
from test_iam_real_samples import (
    greedy_ctc_decode,
    levenshtein_distance,
    rebase_csv_image_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = Path("E:/IAM_Processed_Dataset/iam_test.csv")
IMAGES_ROOT = Path("E:/IAM_Dataset_Extracted/iam_words/words")
RESULTS_CSV = PROJECT_ROOT / "reports" / "iam_500_sample_evaluation.csv"
SAMPLE_COUNT = 500
RANDOM_STATE = 42
BATCH_SIZE = 32

CANDIDATES = {
    "A": "grayscale; direct resize 256x64 (INTER_AREA); float32 / 255; no inversion",
    "D": "grayscale; per-image min-max normalization to [0,255]; direct resize 256x64 (INTER_AREA); float32 / 255",
}


def prepare_image(path: Path, candidate: str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    if candidate == "D":
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    elif candidate != "A":
        raise ValueError(f"Unsupported candidate: {candidate}")
    image = cv2.resize(image, (256, 64), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    tensor = image.reshape(1, 64, 256, 1)
    if tensor.shape != (1, 64, 256, 1):
        raise ValueError(f"Unexpected model input shape: {tensor.shape}")
    return tensor


def sample_test_rows() -> list[dict]:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")
    if not IMAGES_ROOT.is_dir():
        raise FileNotFoundError(f"IAM image directory not found: {IMAGES_ROOT}")

    frame = pd.read_csv(TEST_CSV)
    if len(frame) < SAMPLE_COUNT:
        raise ValueError(f"Need {SAMPLE_COUNT} test rows, found {len(frame)}")
    required = {"word_id", "image_path", "transcription"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV is missing required columns: {sorted(required-frame.columns)}")

    selected = frame.sample(n=SAMPLE_COUNT, random_state=RANDOM_STATE).reset_index()
    allowed = set(json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))["char_to_num"])
    samples = []
    for sample_number, row in selected.iterrows():
        actual = str(row["transcription"])
        if not actual or not set(actual).issubset(allowed):
            raise ValueError(f"Invalid vocabulary characters for {row['word_id']}: {actual!r}")
        image_path = rebase_csv_image_path(
            str(row["image_path"]), TEST_CSV, [IMAGES_ROOT]
        )
        samples.append({
            "sample_number": sample_number + 1,
            "source_row_index": int(row["index"]),
            "word_id": str(row["word_id"]),
            "image_path": image_path,
            "actual": actual,
        })
    missing = [str(sample["image_path"]) for sample in samples
               if not sample["image_path"].is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} sampled image paths are missing; first: {missing[0]}"
        )
    return samples


def calculate_metrics(samples: list[dict], predictions: list[dict]) -> dict:
    total_edits = 0
    total_reference_chars = 0
    word_errors = 0
    exact_words = 0
    empty_predictions = 0
    invalid_predictions = 0
    inference_failures = 0

    for sample, result in zip(samples, predictions):
        actual = sample["actual"]
        predicted = result["predicted"]
        edits = levenshtein_distance(actual, predicted)
        total_edits += edits
        total_reference_chars += len(actual)
        exact = actual == predicted
        exact_words += int(exact)
        word_errors += int(not exact)
        empty_predictions += int(not predicted)
        invalid_predictions += int(result["invalid"])
        inference_failures += int(result["error"] is not None)

    return {
        "cer": total_edits / max(1, total_reference_chars),
        "wer": word_errors / len(samples),
        "exact_word_accuracy": exact_words / len(samples),
        "empty_predictions": empty_predictions,
        "invalid_predictions": invalid_predictions,
        "inference_failures": inference_failures,
        "samples": len(samples),
        "reference_characters": total_reference_chars,
        "character_edits": total_edits,
        "word_errors": word_errors,
    }


def predict_candidate(model, vocabulary: dict, samples: list[dict], candidate: str):
    predictions = [None] * len(samples)
    for start in range(0, len(samples), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(samples))
        batch_samples = samples[start:stop]
        try:
            batch = np.concatenate(
                [prepare_image(sample["image_path"], candidate)
                 for sample in batch_samples],
                axis=0,
            )
            if batch.shape != (len(batch_samples), 64, 256, 1):
                raise ValueError(f"Unexpected batch shape: {batch.shape}")
            output = model(batch, training=False).numpy()
            if output.shape != (len(batch_samples), 64, 77):
                raise ValueError(f"Unexpected model output shape: {output.shape}")
            if not np.all(np.isfinite(output)):
                raise ValueError("Model output contains NaN or infinity")

            for offset, output_row in enumerate(output):
                text, invalid_ids = greedy_ctc_decode(
                    output_row, vocabulary["num_to_char"]
                )
                predictions[start + offset] = {
                    "predicted": text,
                    "invalid": bool(invalid_ids),
                    "invalid_ids": invalid_ids,
                    "error": None,
                }
        except Exception as batch_error:
            # Retry individual rows so one bad item does not discard the batch.
            for offset, sample in enumerate(batch_samples):
                try:
                    item = prepare_image(sample["image_path"], candidate)
                    output = model(item, training=False).numpy()
                    if output.shape != (1, 64, 77) or not np.all(np.isfinite(output)):
                        raise ValueError(f"Invalid model output shape/data: {output.shape}")
                    text, invalid_ids = greedy_ctc_decode(
                        output[0], vocabulary["num_to_char"]
                    )
                    predictions[start + offset] = {
                        "predicted": text,
                        "invalid": bool(invalid_ids),
                        "invalid_ids": invalid_ids,
                        "error": None,
                    }
                except Exception as item_error:
                    predictions[start + offset] = {
                        "predicted": "",
                        "invalid": False,
                        "invalid_ids": [],
                        "error": f"{type(item_error).__name__}: {item_error}",
                    }
            print(
                f"Candidate {candidate} batch {start + 1}-{stop} needed "
                f"individual fallback after {type(batch_error).__name__}: {batch_error}"
            )
    return predictions


def main() -> None:
    started = time.perf_counter()
    samples = sample_test_rows()
    with VOCABULARY_PATH.open("r", encoding="utf-8") as source:
        vocabulary = json.load(source)
    validate_vocabulary()

    checkpoint_tensors = inspect_checkpoint()
    model = build_nested_model()
    model.load_weights(str(CHECKPOINT_PATH))
    tensor_count = verify_loaded_tensors(model, checkpoint_tensors)
    print(f"Strict checkpoint loading verified {tensor_count} tensors")
    print(
        f"Deterministic test sample: n={len(samples)}, pandas random_state={RANDOM_STATE}; "
        f"batches of {BATCH_SIZE}"
    )

    candidate_results = {}
    for candidate in CANDIDATES:
        candidate_started = time.perf_counter()
        predictions = predict_candidate(model, vocabulary, samples, candidate)
        candidate_duration = time.perf_counter() - candidate_started
        metrics = calculate_metrics(samples, predictions)
        metrics["duration_seconds"] = candidate_duration
        candidate_results[candidate] = (predictions, metrics)
        print(
            f"{candidate}: CER={metrics['cer']:.4f}, WER={metrics['wer']:.4f}, "
            f"exact_word_accuracy={metrics['exact_word_accuracy']:.4f}, "
            f"empty={metrics['empty_predictions']}, "
            f"invalid={metrics['invalid_predictions']}, "
            f"inference_failures={metrics['inference_failures']}, "
            f"duration={candidate_duration:.2f}s"
        )

    evaluation_duration = time.perf_counter() - started
    result_rows = []
    for candidate, (predictions, metrics) in candidate_results.items():
        for sample, prediction in zip(samples, predictions):
            actual = sample["actual"]
            predicted = prediction["predicted"]
            edits = levenshtein_distance(actual, predicted)
            result_rows.append({
                "record_type": "sample",
                "candidate": candidate,
                "sample_number": sample["sample_number"],
                "source_row_index": sample["source_row_index"],
                "word_id": sample["word_id"],
                "image_path": str(sample["image_path"]),
                "actual": actual,
                "predicted": predicted,
                "character_edits": edits,
                "sample_cer": edits / max(1, len(actual)),
                "word_error": int(actual != predicted),
                "exact_match": int(actual == predicted),
                "empty_prediction": int(not predicted),
                "invalid_prediction": int(prediction["invalid"]),
                "inference_failure": int(prediction["error"] is not None),
                "invalid_ids": repr(prediction["invalid_ids"]),
                "error": prediction["error"] or "",
                "aggregate_cer": "",
                "aggregate_wer": "",
                "exact_word_accuracy": "",
                "duration_seconds": metrics["duration_seconds"],
            })
        result_rows.append({
            "record_type": "aggregate",
            "candidate": candidate,
            "sample_number": "",
            "source_row_index": "",
            "word_id": "ALL_500",
            "image_path": "",
            "actual": "",
            "predicted": "",
            "character_edits": metrics["character_edits"],
            "sample_cer": "",
            "word_error": metrics["word_errors"],
            "exact_match": "",
            "empty_prediction": metrics["empty_predictions"],
            "invalid_prediction": metrics["invalid_predictions"],
            "inference_failure": metrics["inference_failures"],
            "invalid_ids": "",
            "error": "",
            "aggregate_cer": metrics["cer"],
            "aggregate_wer": metrics["wer"],
            "exact_word_accuracy": metrics["exact_word_accuracy"],
            "duration_seconds": metrics["duration_seconds"],
        })

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    columns = list(result_rows[0])
    with RESULTS_CSV.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(result_rows)

    print(f"Total evaluation duration (sampling, load, inference, metrics): {evaluation_duration:.2f}s")
    print(f"Sample-level results and aggregate metrics saved to: {RESULTS_CSV}")

    rows_a = candidate_results["A"][0]
    correct = [i for i, (sample, result) in enumerate(zip(samples, rows_a))
               if sample["actual"] == result["predicted"]]
    incorrect = [i for i, (sample, result) in enumerate(zip(samples, rows_a))
                 if sample["actual"] != result["predicted"]]
    representative = correct[:15] + incorrect[:15]
    if len(representative) < 30:
        seen = set(representative)
        representative.extend(i for i in range(len(samples)) if i not in seen)
        representative = representative[:30]

    print("\n30 representative examples (15 A-correct then 15 A-incorrect where available):")
    for i in representative:
        sample = samples[i]
        pred_a = candidate_results["A"][0][i]["predicted"]
        pred_d = candidate_results["D"][0][i]["predicted"]
        print(
            f"{sample['sample_number']:03d} {sample['word_id']} "
            f"actual={sample['actual']!r} A={pred_a!r} D={pred_d!r}"
        )


if __name__ == "__main__":
    main()
