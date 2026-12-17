"""Compare experimental preprocessing variants on the same 20 IAM test words.

This is an analysis script only. All preprocessing variants are hypotheses;
the original IAM training preprocessing remains unverified. No model training
or production API code is used or changed.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from test_iam_nested_reconstruction import (
    CHECKPOINT_PATH,
    VOCABULARY_PATH,
    build_nested_model,
    inspect_checkpoint,
    validate_vocabulary,
    verify_loaded_tensors,
)
from test_iam_real_samples import greedy_ctc_decode, levenshtein_distance, load_csv_samples


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = Path("E:/IAM_Processed_Dataset/iam_test.csv")
IMAGES_ROOT = Path("E:/IAM_Dataset_Extracted/iam_words/words")
OUTPUT_CSV = PROJECT_ROOT / "reports" / "iam_preprocessing_comparison.csv"
SAMPLE_LIMIT = 20


def resize_direct(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (256, 64), interpolation=cv2.INTER_AREA)


def resize_preserving_aspect(
    image: np.ndarray,
    pad_value: int,
) -> np.ndarray:
    height, width = image.shape
    scale = min(256 / width, 64 / height)
    resized_width = max(1, min(256, int(round(width * scale))))
    resized_height = max(1, min(64, int(round(height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas = np.full((64, 256), pad_value, dtype=np.uint8)
    left = (256 - resized_width) // 2
    top = (64 - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


def preprocess(image_path: Path, candidate: str) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")

    if candidate == "A":
        prepared = resize_direct(image)
    elif candidate == "B":
        prepared = resize_preserving_aspect(image, pad_value=255)
    elif candidate == "C":
        prepared = resize_direct(255 - image)
    elif candidate == "D":
        contrasted = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        prepared = resize_direct(contrasted)
    elif candidate == "E":
        padded = resize_preserving_aspect(image, pad_value=255)
        prepared = 255 - padded
    else:
        raise ValueError(f"Unknown preprocessing candidate: {candidate}")

    tensor = prepared.astype(np.float32) / 255.0
    result = tensor.reshape(1, 64, 256, 1)
    if result.shape != (1, 64, 256, 1):
        raise ValueError(f"Unexpected model input shape: {result.shape}")
    return result


def candidate_descriptions() -> dict[str, str]:
    return {
        "A": "grayscale; direct resize 256x64 (INTER_AREA); float32 / 255; no inversion",
        "B": "grayscale; aspect-preserving fit in 256x64; centered white padding; /255",
        "C": "grayscale; invert as 255-image; direct resize 256x64 (INTER_AREA); /255",
        "D": "grayscale; per-image min-max contrast normalization to [0,255]; direct resize; /255",
        "E": "grayscale; aspect-preserving fit; centered white padding then invert (black pad); /255",
    }


def main() -> None:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test annotation CSV not found: {TEST_CSV}")
    if not IMAGES_ROOT.is_dir():
        raise FileNotFoundError(f"IAM word-image directory not found: {IMAGES_ROOT}")

    with VOCABULARY_PATH.open("r", encoding="utf-8") as source:
        vocabulary = json.load(source)
    validate_vocabulary()
    allowed = set(vocabulary["char_to_num"])
    samples = load_csv_samples(TEST_CSV, [IMAGES_ROOT], allowed)
    if len(samples) != SAMPLE_LIMIT:
        raise ValueError(
            f"Expected {SAMPLE_LIMIT} resolvable first test samples, found {len(samples)}"
        )

    checkpoint_tensors = inspect_checkpoint()
    model = build_nested_model()
    model.load_weights(str(CHECKPOINT_PATH))  # strict load; no partial options
    count = verify_loaded_tensors(model, checkpoint_tensors)
    print(f"Strict checkpoint load verified: {count} tensors")

    descriptions = candidate_descriptions()
    candidate_outputs: dict[str, list[str]] = {}
    candidate_metrics: dict[str, dict[str, float]] = {}
    detail_rows = []

    for candidate, description in descriptions.items():
        batch = np.concatenate(
            [preprocess(image_path, candidate) for image_path, _, _ in samples],
            axis=0,
        )
        if batch.shape != (SAMPLE_LIMIT, 64, 256, 1):
            raise ValueError(f"Candidate {candidate} batch has shape {batch.shape}")

        output = model(batch, training=False).numpy()
        if output.shape != (SAMPLE_LIMIT, 64, 77):
            raise ValueError(f"Candidate {candidate} output has shape {output.shape}")
        if not np.all(np.isfinite(output)):
            raise ValueError(f"Candidate {candidate} output contains NaN or infinity")

        predictions = []
        total_edits = 0
        total_reference_chars = 0
        word_errors = 0
        for sample_index, (image_path, actual, word_id) in enumerate(samples):
            predicted, invalid_ids = greedy_ctc_decode(
                output[sample_index], vocabulary["num_to_char"]
            )
            if invalid_ids:
                raise ValueError(
                    f"Candidate {candidate} emitted invalid CTC ids for "
                    f"{word_id}: {invalid_ids}"
                )
            edits = levenshtein_distance(actual, predicted)
            exact = actual == predicted
            total_edits += edits
            total_reference_chars += len(actual)
            word_errors += int(not exact)
            predictions.append(predicted)
            detail_rows.append({
                "record_type": "sample",
                "candidate": candidate,
                "word_id": word_id,
                "actual": actual,
                "predicted": predicted,
                "sample_cer": edits / max(1, len(actual)),
                "sample_wer": int(not exact),
                "exact_match": int(exact),
                "aggregate_cer": "",
                "aggregate_wer": "",
                "exact_word_accuracy": "",
                "preprocessing": description,
            })

        cer = total_edits / max(1, total_reference_chars)
        wer = word_errors / SAMPLE_LIMIT
        exact_accuracy = 1.0 - wer
        candidate_outputs[candidate] = predictions
        candidate_metrics[candidate] = {
            "cer": cer,
            "wer": wer,
            "exact_word_accuracy": exact_accuracy,
        }
        detail_rows.append({
            "record_type": "summary",
            "candidate": candidate,
            "word_id": "ALL_20",
            "actual": "",
            "predicted": "",
            "sample_cer": "",
            "sample_wer": "",
            "exact_match": "",
            "aggregate_cer": cer,
            "aggregate_wer": wer,
            "exact_word_accuracy": exact_accuracy,
            "preprocessing": description,
        })

    fields = [
        "record_type", "candidate", "word_id", "actual", "predicted",
        "sample_cer", "sample_wer", "exact_match", "aggregate_cer",
        "aggregate_wer", "exact_word_accuracy", "preprocessing",
    ]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    print("\nPreprocessing assumptions (all candidates experimental):")
    for candidate, description in descriptions.items():
        print(f"{candidate}. {description}")

    print("\nAggregate comparison on the same first 20 IAM test samples:")
    for candidate, metrics in candidate_metrics.items():
        print(
            f"{candidate}: CER={metrics['cer']:.4f} "
            f"WER={metrics['wer']:.4f} "
            f"exact_word_accuracy={metrics['exact_word_accuracy']:.4f}"
        )

    print("\nSample predictions (actual followed by candidates A–E):")
    for index, (_, actual, word_id) in enumerate(samples):
        predictions = " | ".join(
            f"{candidate}={candidate_outputs[candidate][index]!r}"
            for candidate in descriptions
        )
        print(f"{index + 1:02d}. {word_id} actual={actual!r} | {predictions}")

    best_candidate = min(
        candidate_metrics,
        key=lambda candidate: (
            candidate_metrics[candidate]["cer"],
            candidate_metrics[candidate]["wer"],
        ),
    )
    print(
        f"\nBest experimental result on this 20-sample comparison: "
        f"{best_candidate} (CER={candidate_metrics[best_candidate]['cer']:.4f}, "
        f"WER={candidate_metrics[best_candidate]['wer']:.4f}, "
        f"exact word accuracy="
        f"{candidate_metrics[best_candidate]['exact_word_accuracy']:.4f})."
    )
    print("Do not select a production preprocessing method from this small sample.")
    print(f"Detailed results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
