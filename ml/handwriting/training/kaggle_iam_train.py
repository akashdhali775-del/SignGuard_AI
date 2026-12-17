"""Train a new IAM word-level CRNN in Kaggle and export a downloadable ZIP.

Example (run in a Kaggle notebook after attaching the images, CSVs and vocabulary):
  !python /kaggle/input/signguard-code/kaggle_iam_train.py --train \
    --images-dir /kaggle/input/iam-handwriting-word-database/iam_words/words \
    --train-csv /kaggle/input/iam-processed-dataset/iam_train.csv \
    --validation-csv /kaggle/input/iam-processed-dataset/iam_validation.csv \
    --test-csv /kaggle/input/iam-processed-dataset/iam_test.csv \
    --vocabulary /kaggle/input/iam-processed-dataset/iam_vocabulary.json

The exact /kaggle/input subdirectory names depend on the datasets attached to the
notebook. Pass those paths explicitly; input datasets are read-only. Outputs are
written under /kaggle/working and the final export ZIP is outside the artifact
directory so it is not included recursively in itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras


HEIGHT = 64
WIDTH_MULTIPLE = 4
CONV_FILTERS = (32, 64, 128)
POOL_SIZE = (2, 2)
LSTM_UNITS = 128
NUM_CLASSES = 77
BLANK_INDEX = 0
BUCKET_BOUNDARIES = (128, 256, 384, 512, 768, 1024, 1536)
DEFAULT_LR = 3e-4
DEFAULT_EPOCHS = 50
DEFAULT_EARLY_STOPPING = 8
DEFAULT_LR_PATIENCE = 3
MIN_LR = 1e-5
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Explicitly start full training.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Local Kaggle path to IAM words/.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to a unique folder in /kaggle/working.")
    parser.add_argument("--export-zip", type=Path, default=None, help="Defaults to /kaggle/working/iam_crnn_export.zip.")
    parser.add_argument("--batch-size", type=int, default=None, help="Default: 8 with GPU, 2 with CPU.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--early-stopping-patience", type=int, default=DEFAULT_EARLY_STOPPING)
    args = parser.parse_args()
    if not args.train:
        parser.error("No work was started. Pass --train explicitly to run the Kaggle training job.")
    for name in ("images_dir", "train_csv", "validation_csv", "test_csv", "vocabulary"):
        path = getattr(args, name)
        if not path.exists():
            parser.error(f"Input path does not exist: {path}")
    return args


def map_image_path(source: str, image_root: Path, row: dict[str, str]) -> Path:
    """Map old Kaggle or relative CSV paths to the configured local words/ root."""
    source = source.replace("\\", "/")
    direct = Path(source)
    if direct.is_file():
        return direct
    marker = "/iam_words/words/"
    if marker in source:
        relative = source.split(marker, 1)[1]
    elif "/words/" in source:
        relative = source.split("/words/", 1)[1]
    else:
        relative = source.lstrip("/")
    candidates = [image_root.joinpath(*Path(relative).parts)]
    word_id = row.get("word_id", "")
    writer_id = row.get("writer_id", "")
    form_id = row.get("form_id", "")
    if word_id and writer_id and form_id:
        candidates.append(image_root / writer_id / form_id / f"{word_id}.png")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not map CSV image path to {image_root}: {source}")


def read_split(csv_path: Path, image_root: Path, vocabulary: dict[str, Any]) -> list[dict[str, Any]]:
    required = {"word_id", "writer_id", "image_path", "transcription"}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} must contain columns {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Annotation file has no samples: {csv_path}")
    char_to_num = vocabulary["char_to_num"]
    for row in rows:
        path = map_image_path(row["image_path"], image_root, row)
        text = row["transcription"]
        unknown = sorted(set(text) - set(char_to_num))
        if unknown:
            raise ValueError(f"Unknown vocabulary characters for {row['word_id']}: {unknown}")
        row["_image_path"] = str(path)
        row["_label"] = [int(char_to_num[character]) for character in text]
    return rows


def verify_splits(train: list[dict[str, Any]], validation: list[dict[str, Any]], test: list[dict[str, Any]]) -> None:
    for field in ("writer_id", "word_id"):
        sets = [{row[field] for row in split} for split in (train, validation, test)]
        names = ("train", "validation", "test")
        for left in range(3):
            for right in range(left + 1, 3):
                overlap = sets[left] & sets[right]
                if overlap:
                    raise ValueError(
                        f"{field} leakage between {names[left]} and {names[right]}: "
                        f"{len(overlap)} overlapping values"
                    )


def prepare_image(path: str) -> np.ndarray:
    """Grayscale, preserve aspect at 64px high, pad right in batches, scale to [0,1]."""
    with Image.open(path) as source:
        image = source.convert("L")
        width, source_height = image.size
        resized_width = max(WIDTH_MULTIPLE, int(round(width * HEIGHT / max(1, source_height))))
        resized_width = int(math.ceil(resized_width / WIDTH_MULTIPLE) * WIDTH_MULTIPLE)
        image = image.resize((resized_width, HEIGHT), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32)[..., None] / 255.0


def make_dataset(rows: list[dict[str, Any]], batch_size: int, training: bool, seed: int) -> tf.data.Dataset:
    epoch_counter = {"value": 0}

    def generator():
        order = list(range(len(rows)))
        if training:
            random.Random(seed + epoch_counter["value"]).shuffle(order)
            epoch_counter["value"] += 1
        for i in order:
            row = rows[i]
            image = prepare_image(row["_image_path"])
            label = np.asarray(row["_label"], dtype=np.int32)
            input_length = image.shape[1] // WIDTH_MULTIPLE
            min_steps = len(label) + sum(a == b for a, b in zip(label, label[1:]))
            if input_length < min_steps:
                raise ValueError(
                    f"CTC sequence too short for {row['word_id']}: "
                    f"{input_length} time steps, {min_steps} required"
                )
            yield image, label, np.int32(input_length)

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec((HEIGHT, None, 1), tf.float32),
            tf.TensorSpec((None,), tf.int32),
            tf.TensorSpec((), tf.int32),
        ),
    )
    dataset = dataset.bucket_by_sequence_length(
        element_length_func=lambda image, _label, _length: tf.shape(image)[1],
        bucket_boundaries=list(BUCKET_BOUNDARIES),
        bucket_batch_sizes=[batch_size] * (len(BUCKET_BOUNDARIES) + 1),
        padded_shapes=(tf.TensorShape([HEIGHT, None, 1]), tf.TensorShape([None]), tf.TensorShape([])),
        padding_values=(tf.constant(1.0, tf.float32), tf.constant(0, tf.int32), tf.constant(0, tf.int32)),
        drop_remainder=False,
        pad_to_bucket_boundary=False,
    )

    def add_ctc_lengths(images: tf.Tensor, labels: tf.Tensor, input_lengths: tf.Tensor):
        label_lengths = tf.math.count_nonzero(labels, axis=1, dtype=tf.int32)
        tf.debugging.assert_less_equal(label_lengths, input_lengths)
        return {"images": images, "labels": labels, "label_lengths": label_lengths,
                "input_lengths": input_lengths}, labels

    return dataset.map(add_ctc_lengths, num_parallel_calls=1).prefetch(1)


def build_network() -> keras.Model:
    image = keras.Input(shape=(HEIGHT, None, 1), name="image")
    value = image
    for index, filters in enumerate(CONV_FILTERS, start=1):
        value = keras.layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv_{index}")(value)
        if index in (1, 2):
            value = keras.layers.MaxPooling2D(POOL_SIZE, strides=POOL_SIZE, padding="valid", name=f"pool_{index}")(value)
    value = keras.layers.Permute((2, 1, 3), name="width_as_time")(value)
    value = keras.layers.Reshape((-1, 16 * CONV_FILTERS[-1]), name="sequence_features")(value)
    value = keras.layers.Bidirectional(
        keras.layers.LSTM(LSTM_UNITS, return_sequences=True, name="sequence_lstm"),
        merge_mode="concat", name="bidirectional_lstm",
    )(value)
    logits = keras.layers.Dense(NUM_CLASSES, name="class_logits")(value)
    return keras.Model(image, logits, name="iam_crnn")


class CTCTrainer(keras.Model):
    def __init__(self, network: keras.Model):
        super().__init__(name="ctc_trainer")
        self.network = network
        self.loss_tracker = keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def train_step(self, data):
        batch = data[0]
        with tf.GradientTape() as tape:
            logits = self.network(batch["images"], training=True)
            losses = tf.nn.ctc_loss(
                labels=batch["labels"], logits=logits,
                label_length=batch["label_lengths"], logit_length=batch["input_lengths"],
                logits_time_major=False, blank_index=BLANK_INDEX,
            )
            loss = tf.reduce_mean(losses)
        variables = self.network.trainable_variables
        gradients = tape.gradient(loss, variables)
        pairs = [(g, v) for g, v in zip(gradients, variables) if g is not None]
        if not pairs:
            raise RuntimeError("No gradients were produced by the CTC training step")
        clipped, variables = zip(*pairs)
        clipped, _ = tf.clip_by_global_norm(clipped, 5.0)
        self.optimizer.apply_gradients(zip(clipped, variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        batch = data[0]
        logits = self.network(batch["images"], training=False)
        losses = tf.nn.ctc_loss(
            labels=batch["labels"], logits=logits,
            label_length=batch["label_lengths"], logit_length=batch["input_lengths"],
            logits_time_major=False, blank_index=BLANK_INDEX,
        )
        self.loss_tracker.update_state(tf.reduce_mean(losses))
        return {"loss": self.loss_tracker.result()}


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def greedy_decode(logits: tf.Tensor, lengths: tf.Tensor, vocabulary: dict[str, Any]) -> list[str]:
    # ctc_greedy_decoder uses the last class as blank. Move class 0 there first.
    reordered = tf.concat([logits[:, :, 1:], logits[:, :, :1]], axis=-1)
    time_major = tf.transpose(tf.nn.log_softmax(reordered, axis=-1), [1, 0, 2])
    decoded, _ = tf.nn.ctc_greedy_decoder(time_major, lengths, merge_repeated=True)
    dense = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
    inverse = vocabulary["num_to_char"]
    return ["".join(inverse[str(int(token) + 1)] for token in row if token >= 0) for row in dense]


def score_dataset(network: keras.Model, dataset: tf.data.Dataset,
                  rows: list[dict[str, Any]], vocabulary: dict[str, Any]) -> dict[str, float]:
    total_distance = 0
    total_characters = 0
    word_errors = 0
    exact_words = 0
    seen = 0
    for batch, _ in dataset:
        logits = network(batch["images"], training=False)
        predictions = greedy_decode(logits, batch["input_lengths"], vocabulary)
        labels = batch["labels"].numpy()
        lengths = batch["label_lengths"].numpy()
        for predicted, encoded, length in zip(predictions, labels, lengths):
            reference = "".join(vocabulary["num_to_char"][str(int(value))]
                                for value in encoded[:int(length)])
            total_distance += edit_distance(reference, predicted)
            total_characters += len(reference)
            word_errors += predicted != reference
            exact_words += predicted == reference
            seen += 1
    if seen != len(rows):
        raise RuntimeError(f"Scored {seen} rows, expected {len(rows)}")
    return {
        "cer": total_distance / max(1, total_characters),
        "wer": word_errors / max(1, seen),
        "exact_word_accuracy": exact_words / max(1, seen),
        "samples": seen,
    }


class ValidationCERCheckpoint(keras.callbacks.Callback):
    def __init__(self, network, validation_dataset, validation_rows, vocabulary, artifact_dir):
        super().__init__()
        self.network = network
        self.dataset = validation_dataset
        self.rows = validation_rows
        self.vocabulary = vocabulary
        self.artifact_dir = artifact_dir
        self.best_cer = float("inf")
        self.best_model = artifact_dir / "model" / "iam_crnn_best.keras"
        self.best_weights = artifact_dir / "model" / "iam_crnn_best.weights.h5"
        self.best_metadata = artifact_dir / "history" / "best_checkpoint.json"

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        scores = score_dataset(self.network, self.dataset, self.rows, self.vocabulary)
        logs["val_cer"] = scores["cer"]
        logs["val_wer"] = scores["wer"]
        logs["val_exact_word_accuracy"] = scores["exact_word_accuracy"]
        print(f"\nval_cer={scores['cer']:.5f} val_wer={scores['wer']:.5f} "
              f"val_exact_word_accuracy={scores['exact_word_accuracy']:.5f}")
        if scores["cer"] < self.best_cer:
            self.best_cer = scores["cer"]
            self.network.save(self.best_model)
            self.network.save_weights(self.best_weights)
            metadata = {"epoch": epoch + 1, **scores, "model": self.best_model.name}
            self.best_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def on_train_end(self, logs=None):
        if self.best_weights.is_file():
            self.network.load_weights(self.best_weights)


def make_output_dir(requested: Path | None) -> Path:
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
        requested = Path("/kaggle/working") / f"iam_crnn_run_{stamp}"
    requested.mkdir(parents=True, exist_ok=False)
    (requested / "model").mkdir()
    (requested / "history").mkdir()
    (requested / "vocabulary").mkdir()
    (requested / "config").mkdir()
    return requested


def create_export_zip(artifact_dir: Path, requested_zip: Path | None) -> Path:
    archive_path = requested_zip or Path("/kaggle/working/iam_crnn_export.zip")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
        archive_path = archive_path.with_name(f"{archive_path.stem}_{stamp}{archive_path.suffix}")
    files = sorted(path for path in artifact_dir.rglob("*") if path.is_file())
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(artifact_dir).as_posix())
    return archive_path


def main() -> None:
    args = parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    batch_size = args.batch_size if args.batch_size is not None else (8 if gpus else 2)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    print(f"TensorFlow {tf.__version__}; GPUs={gpus}; batch_size={batch_size}")

    with args.vocabulary.open("r", encoding="utf-8") as handle:
        vocabulary = json.load(handle)
    if vocabulary.get("blank_index") != BLANK_INDEX or vocabulary.get("num_classes") != NUM_CLASSES:
        raise ValueError("Vocabulary blank index/classes do not match CTC configuration")

    image_root = args.images_dir
    train_rows = read_split(args.train_csv, image_root, vocabulary)
    validation_rows = read_split(args.validation_csv, image_root, vocabulary)
    test_rows = read_split(args.test_csv, image_root, vocabulary)
    verify_splits(train_rows, validation_rows, test_rows)
    print(f"Samples: train={len(train_rows)} validation={len(validation_rows)} test={len(test_rows)}")

    train_ds = make_dataset(train_rows, batch_size, training=True, seed=args.seed)
    validation_ds = make_dataset(validation_rows, batch_size, training=False, seed=args.seed)
    test_ds = make_dataset(test_rows, batch_size, training=False, seed=args.seed)
    network = build_network()
    trainer = CTCTrainer(network)
    trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate))

    artifact_dir = make_output_dir(args.output_dir)
    shutil.copy2(args.vocabulary, artifact_dir / "vocabulary" / "iam_vocabulary.json")
    resolved_config = {
        "images_dir": str(image_root), "train_csv": str(args.train_csv),
        "validation_csv": str(args.validation_csv), "test_csv": str(args.test_csv),
        "vocabulary_source": str(args.vocabulary), "seed": args.seed,
        "height": HEIGHT, "width_multiple": WIDTH_MULTIPLE,
        "width_bucket_boundaries": list(BUCKET_BOUNDARIES), "batch_size": batch_size,
        "conv_filters": list(CONV_FILTERS), "pool_size": list(POOL_SIZE),
        "bilstm_units_per_direction": LSTM_UNITS, "num_classes": NUM_CLASSES,
        "ctc_blank_index": BLANK_INDEX, "optimizer": "Adam",
        "learning_rate": args.learning_rate, "max_epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "reduce_lr_patience": DEFAULT_LR_PATIENCE, "minimum_learning_rate": MIN_LR,
        "device": "GPU" if gpus else "CPU", "tensorflow_version": tf.__version__,
        "preprocessing": "grayscale; aspect-preserving resize to height 64; right pad in batches; float32 /255",
    }
    (artifact_dir / "config" / "training_config.json").write_text(
        json.dumps(resolved_config, indent=2), encoding="utf-8"
    )

    cer_callback = ValidationCERCheckpoint(
        network, validation_ds, validation_rows, vocabulary, artifact_dir
    )
    callbacks = [
        cer_callback,
        keras.callbacks.CSVLogger(str(artifact_dir / "history" / "training_history.csv")),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_cer", mode="min", factor=0.5, patience=DEFAULT_LR_PATIENCE,
            min_lr=MIN_LR, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_cer", mode="min", patience=args.early_stopping_patience,
            restore_best_weights=False, verbose=1,
        ),
    ]
    trainer.fit(train_ds, validation_data=validation_ds, epochs=args.epochs, callbacks=callbacks)

    if not cer_callback.best_weights.is_file():
        raise RuntimeError("Training ended without a saved best validation-CER checkpoint")
    test_scores = score_dataset(network, test_ds, test_rows, vocabulary)
    (artifact_dir / "history" / "test_metrics.json").write_text(
        json.dumps(test_scores, indent=2), encoding="utf-8"
    )
    (artifact_dir / "README.txt").write_text(
        "New IAM CRNN training export.\n"
        "Best model was selected by minimum corpus CER on the validation split.\n"
        "The test split was evaluated once after model selection.\n"
        "See config/training_config.json and history/ for run details.\n",
        encoding="utf-8",
    )
    archive = create_export_zip(artifact_dir, args.export_zip)
    print(f"Final test scores: {test_scores}")
    print(f"Training artifacts: {artifact_dir}")
    print(f"Downloadable ZIP: {archive}")


if __name__ == "__main__":
    main()
