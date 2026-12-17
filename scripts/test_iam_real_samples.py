"""Evaluate the restored IAM CRNN on up to 20 labeled IAM word images.

Usage:
    python scripts/test_iam_real_samples.py [--dataset-root PATH]

The repository and recovered backup currently contain no IAM images/labels.
If unavailable, the script reports that evaluation was not run. Its fallback
image preparation is explicitly experimental because the original IAM training
preprocessing was not recovered: grayscale, direct resize to 256x64, float32
scaling by 1/255, no binarization, and no polarity inversion.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKUP_ROOT = Path("E:/SignGuard_AI_Backup (1) (Unzipped Files)")
DEFAULT_ANNOTATION_ROOT = Path("E:/IAM_Processed_Dataset")
DEFAULT_IMAGES_ROOT = Path("E:/IAM_Dataset_Extracted/iam_words/words")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_iam_nested_reconstruction import (  # noqa: E402
    CHECKPOINT_PATH,
    VOCABULARY_PATH,
    build_nested_model,
    inspect_checkpoint,
    validate_vocabulary,
    verify_loaded_tensors,
)


SAMPLE_LIMIT = 20


def levenshtein_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def image_roots(dataset_root: Path) -> list[Path]:
    roots = [dataset_root]
    roots.extend(path for path in dataset_root.rglob("words") if path.is_dir())
    roots.extend(path for path in dataset_root.rglob("iam_words") if path.is_dir())
    normalized = []
    for root in roots:
        if root.name.lower() == "iam_words":
            root = root / "words"
        if root.is_dir() and root not in normalized:
            normalized.append(root)
    return normalized


def resolve_iam_word_image(word_id: str, roots: list[Path]) -> Path | None:
    filename = f"{word_id}.png"
    for root in roots:
        candidates = [
            root / word_id[0] / word_id[:3] / filename,
            root / word_id[:3] / filename,
            root / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return None


def load_words_txt(annotation: Path, roots: list[Path], allowed: set[str]):
    samples = []
    with annotation.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            # Standard IAM words.txt: id, status, metadata..., transcription.
            if len(fields) < 9 or fields[1] != "ok":
                continue
            word_id, label = fields[0], fields[-1].replace("|", " ")
            if not label or not set(label).issubset(allowed):
                continue
            image_path = resolve_iam_word_image(word_id, roots)
            if image_path is not None:
                samples.append((image_path, label, word_id))
            if len(samples) == SAMPLE_LIMIT:
                break
    return samples


def rebase_csv_image_path(raw_value: str, csv_path: Path, roots: list[Path]) -> Path:
    """Resolve Kaggle annotation paths against locally supplied IAM roots."""
    normalized = raw_value.replace("\\", "/")
    marker = "iam_words/words/"
    if marker in normalized:
        relative_image_path = Path(normalized.split(marker, 1)[1])
        for root in roots:
            candidate = root / relative_image_path
            if candidate.is_file():
                return candidate

    raw_path = Path(raw_value)
    candidates = [raw_path] if raw_path.is_absolute() else [csv_path.parent / raw_path]
    candidates.extend(root / raw_path for root in roots)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_csv_samples(csv_path: Path, roots: list[Path], allowed: set[str]):
    """Read common path/text column names in an IAM evaluation CSV."""
    image_columns = ("image_path", "image", "path", "filename", "file")
    label_columns = ("transcription", "text", "label", "word", "ground_truth")
    samples = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            return samples
        columns = {name.lower(): name for name in reader.fieldnames}
        image_column = next((columns[name] for name in image_columns if name in columns), None)
        label_column = next((columns[name] for name in label_columns if name in columns), None)
        if image_column is None or label_column is None:
            return samples

        for row in reader:
            image_path = rebase_csv_image_path(row[image_column], csv_path, roots)
            label = (row[label_column] or "").strip()
            if image_path.is_file() and label and set(label).issubset(allowed):
                samples.append((image_path, label, image_path.stem))
            if len(samples) == SAMPLE_LIMIT:
                break
    return samples


def find_labeled_samples(
    dataset_roots: list[Path],
    vocabulary: dict,
    additional_image_roots: list[Path] | None = None,
):
    allowed = set(vocabulary["char_to_num"])
    for dataset_root in dataset_roots:
        if not dataset_root.is_dir():
            continue
        roots = image_roots(dataset_root)
        for image_root in additional_image_roots or []:
            if image_root.is_dir() and image_root not in roots:
                roots.insert(0, image_root)
        for annotation in dataset_root.rglob("words.txt"):
            samples = load_words_txt(annotation, roots, allowed)
            if len(samples) >= SAMPLE_LIMIT:
                print(f"Using IAM annotation: {annotation}")
                return samples
        for csv_path in dataset_root.rglob("iam_test.csv"):
            samples = load_csv_samples(csv_path, roots, allowed)
            if len(samples) >= SAMPLE_LIMIT:
                print(f"Using IAM evaluation CSV: {csv_path}")
                return samples
    return []


def preprocess_experimental(image_path: Path) -> np.ndarray:
    """Candidate preprocessing only; original IAM preprocessing is unknown."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode IAM sample: {image_path}")
    image = cv2.resize(image, (256, 64), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image.reshape(1, 64, 256, 1)


def greedy_ctc_decode(probabilities: np.ndarray, num_to_char: dict) -> tuple[str, list[object]]:
    # Decoder API takes [time, batch, classes]; use log-probabilities as logits.
    clipped = np.clip(probabilities, 1e-7, 1.0)
    log_probabilities = tf.math.log(tf.convert_to_tensor(clipped, tf.float32))
    # ``probabilities`` is one sample shaped (time, classes); restore batch axis.
    batch_major = log_probabilities[tf.newaxis, ...]
    time_major = tf.transpose(batch_major, (1, 0, 2))
    decoded, _ = tf.nn.ctc_greedy_decoder(
        time_major,
        sequence_length=tf.constant([probabilities.shape[0]], dtype=tf.int32),
        merge_repeated=True,
        blank_index=0,
    )
    token_ids = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()[0]
    decoded_characters = []
    invalid_ids = []
    for token_id in token_ids:
        if token_id < 0:
            continue
        if token_id == 0:
            invalid_ids.append(int(token_id))
            continue
        character = num_to_char.get(str(int(token_id)))
        if character is None:
            invalid_ids.append(int(token_id))
        else:
            decoded_characters.append(character)
    return "".join(decoded_characters), invalid_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_ANNOTATION_ROOT,
        help="Local annotation root containing words.txt or iam_test.csv",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=DEFAULT_IMAGES_ROOT,
        help="Local IAM word-image directory (the extracted words folder)",
    )
    args = parser.parse_args()

    with VOCABULARY_PATH.open("r", encoding="utf-8") as source:
        vocabulary = json.load(source)

    dataset_roots = [args.dataset_root, PROJECT_ROOT, BACKUP_ROOT]
    env_root = os.environ.get("IAM_ROOT")
    if env_root:
        dataset_roots.insert(0, Path(env_root))
    dataset_roots = list(dict.fromkeys(path.resolve() for path in dataset_roots))
    image_roots_to_search = [args.images_root.resolve()]

    samples = find_labeled_samples(dataset_roots, vocabulary, image_roots_to_search)
    if len(samples) < SAMPLE_LIMIT:
        print(
            f"Evaluation not run: found {len(samples)} labeled IAM word images; "
            f"need {SAMPLE_LIMIT}. Checked: "
            + ", ".join(str(root) for root in [*dataset_roots, *image_roots_to_search])
        )
        print(
            "Supply a local annotation root and IAM words image directory, "
            "then rerun with --dataset-root and --images-root."
        )
        return 2

    validate_vocabulary()
    checkpoint_tensors = inspect_checkpoint()
    model = build_nested_model()
    model.load_weights(str(CHECKPOINT_PATH))  # strict load; no partial options
    loaded_count = verify_loaded_tensors(model, checkpoint_tensors)
    print(f"Restored model loaded strictly; verified {loaded_count} tensors")

    print(
        "Experimental preprocessing: grayscale, direct resize to 256x64, "
        "float32 / 255.0, no thresholding or polarity inversion. This was not "
        "verified as the original IAM training preprocessing."
    )
    num_to_char = vocabulary["num_to_char"]
    total_char_errors = 0
    total_reference_chars = 0
    word_errors = 0
    empty_predictions = 0
    invalid_predictions = 0
    evaluation_errors = 0

    for index, (image_path, actual, word_id) in enumerate(samples, start=1):
        try:
            model_input = preprocess_experimental(image_path)
            probabilities = model(model_input, training=False).numpy()[0]
            predicted, invalid_ids = greedy_ctc_decode(probabilities, num_to_char)
        except Exception as error:
            evaluation_errors += 1
            predicted = ""
            invalid_ids = [f"error:{type(error).__name__}"]
            print(f"{index:02d}. {word_id} | ERROR: {error}")

        if not predicted:
            empty_predictions += 1
        if invalid_ids:
            invalid_predictions += 1
        errors = levenshtein_distance(actual, predicted)
        total_char_errors += errors
        total_reference_chars += len(actual)
        word_errors += int(actual != predicted)
        cer = errors / max(1, len(actual))
        wer = int(actual != predicted)
        print(
            f"{index:02d}. {word_id} | actual={actual!r} | "
            f"predicted={predicted!r} | CER={cer:.4f} | WER={wer:.4f}"
            + (f" | invalid={invalid_ids!r}" if invalid_ids else "")
        )

    overall_cer = total_char_errors / max(1, total_reference_chars)
    overall_wer = word_errors / len(samples)
    print(f"Overall CER: {overall_cer:.4f}")
    print(f"Overall WER: {overall_wer:.4f}")
    print(f"Empty predictions: {empty_predictions}/{len(samples)}")
    print(f"Invalid predictions: {invalid_predictions}/{len(samples)}")
    print(f"Inference/preprocessing errors: {evaluation_errors}/{len(samples)}")
    print("These experimental-preprocessing metrics are not the model's reported accuracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
