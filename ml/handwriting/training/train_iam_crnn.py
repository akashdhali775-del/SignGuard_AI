"""Train a new IAM word-level CRNN. Full training requires the explicit --train flag.

The --smoke-test mode performs exactly one optimizer update on one real batch and
does not write model weights or training history. It is intended as a preflight.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import tensorflow as tf
from PIL import Image
from tensorflow import keras


ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "ml" / "handwriting" / "config" / "iam_training.json"
OUTPUT_DIR = ROOT / "ml" / "handwriting" / "checkpoints" / "new_iam_model"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for key in ("train_csv", "validation_csv", "test_csv", "image_root", "vocabulary"):
        value = Path(config[key])
        if not value.is_absolute():
            config[key] = str(ROOT / value)
    return config


def load_rows(
    csv_path: str, image_root: Path, vocabulary: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, Any]]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"word_id", "writer_id", "image_path", "transcription", "width", "height"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{csv_path} is empty or missing required columns {sorted(required)}")

    char_to_num = vocabulary["char_to_num"]
    resolved: list[dict[str, Any]] = []
    marker = "/iam_words/words/"
    for row in rows:
        source_path = row["image_path"].replace("\\", "/")
        if marker not in source_path:
            raise ValueError(f"Cannot map annotation path to local IAM tree: {row['image_path']}")
        relative = source_path.split(marker, 1)[1]
        image_path = image_root.joinpath(*relative.split("/"))
        if not image_path.is_file():
            raise FileNotFoundError(f"Annotated image is missing: {image_path}")
        text = row["transcription"]
        unknown = sorted(set(text) - set(char_to_num))
        if unknown:
            raise ValueError(f"Unsupported characters in {row['word_id']}: {unknown}")
        resized_width = calculate_target_width(
            int(row["width"]), int(row["height"]), int(config["height"]),
            int(config["width_multiple"]),
        )
        minimum_ctc_steps = len(text) + sum(a == b for a, b in zip(text, text[1:]))
        if resized_width // 4 < minimum_ctc_steps:
            raise ValueError(
                f"CTC sequence too short for {row['word_id']}: "
                f"{resized_width // 4} steps for {minimum_ctc_steps} required"
            )
        row["_local_image"] = str(image_path)
        row["_encoded_label"] = [int(char_to_num[char]) for char in text]
        resolved.append(row)
    return resolved


def calculate_target_width(source_width: int, source_height: int, height: int, width_multiple: int) -> int:
    resized = max(width_multiple, int(round(source_width * height / max(1, source_height))))
    return int(math.ceil(resized / width_multiple) * width_multiple)


def load_word_image(path: str, height: int, width_multiple: int) -> np.ndarray:
    """Grayscale, aspect-preserving resize to height, right-pad with white, scale to [0,1]."""
    with Image.open(path) as source:
        image = source.convert("L")
        width, source_height = image.size
        target_width = calculate_target_width(width, source_height, height, width_multiple)
        image = image.resize((target_width, height), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels[..., np.newaxis]


def make_dataset(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    training: bool,
) -> tf.data.Dataset:
    height = int(config["height"])
    batch_size = int(config["batch_size"])
    seed = int(config["seed"])
    epoch_number = {"value": 0}

    def generator():
        order = list(range(len(rows)))
        if training:
            random.Random(seed + epoch_number["value"]).shuffle(order)
            epoch_number["value"] += 1
        for index in order:
            row = rows[index]
            image = load_word_image(row["_local_image"], height, int(config["width_multiple"]))
            label = np.asarray(row["_encoded_label"], dtype=np.int32)
            sequence_length = np.int32(image.shape[1] // 4)
            minimum_ctc_steps = len(label) + sum(
                left == right for left, right in zip(label, label[1:])
            )
            if sequence_length < minimum_ctc_steps:
                raise ValueError(
                    f"Loaded image is too narrow for CTC target {row['word_id']}: "
                    f"{sequence_length} steps for {minimum_ctc_steps} required"
                )
            yield image, label, sequence_length

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(height, None, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.int32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    boundaries = [int(value) for value in config["width_bucket_boundaries"]]
    dataset = dataset.bucket_by_sequence_length(
        element_length_func=lambda image, _label, _sequence_length: tf.shape(image)[1],
        bucket_boundaries=boundaries,
        bucket_batch_sizes=[batch_size] * (len(boundaries) + 1),
        padded_shapes=(
            tf.TensorShape([height, None, 1]),
            tf.TensorShape([None]),
            tf.TensorShape([]),
        ),
        padding_values=(
            tf.constant(1.0, tf.float32), tf.constant(0, tf.int32), tf.constant(0, tf.int32)
        ),
        drop_remainder=False,
        pad_to_bucket_boundary=False,
    )

    def attach_lengths(images: tf.Tensor, labels: tf.Tensor, input_lengths: tf.Tensor):
        label_lengths = tf.math.count_nonzero(labels, axis=1, dtype=tf.int32)
        tf.debugging.assert_less_equal(label_lengths, input_lengths)
        return (
            {
                "images": images,
                "labels": labels,
                "label_lengths": label_lengths,
                "input_lengths": input_lengths,
            },
            labels,
        )

    return dataset.map(attach_lengths, num_parallel_calls=1).prefetch(1)


def build_network(config: dict[str, Any]) -> keras.Model:
    height = int(config["height"])
    image = keras.Input(shape=(height, None, 1), name="image")
    value = image
    for index, filters in enumerate(config["conv_filters"], start=1):
        value = keras.layers.Conv2D(
            int(filters), 3, padding="same", activation="relu", name=f"conv_{index}"
        )(value)
        if index in (1, 2):
            value = keras.layers.MaxPooling2D(
                pool_size=tuple(config["pool_size"]),
                strides=tuple(config["pool_size"]),
                padding="valid",
                name=f"pool_{index}",
            )(value)

    value = keras.layers.Permute((2, 1, 3), name="width_as_time")(value)
    value = keras.layers.Reshape((-1, 16 * int(config["conv_filters"][-1])), name="sequence_features")(value)
    value = keras.layers.Bidirectional(
        keras.layers.LSTM(
            int(config["bilstm_units_per_direction"]),
            return_sequences=True,
            name="sequence_lstm",
        ),
        merge_mode="concat",
        name="bidirectional_lstm",
    )(value)
    logits = keras.layers.Dense(int(config["classes"]), name="class_logits")(value)
    return keras.Model(image, logits, name="new_iam_crnn")


class CTCTrainer(keras.Model):
    """Keras wrapper that trains a logits network with TensorFlow CTC loss."""

    def __init__(self, network: keras.Model, blank_index: int = 0, **kwargs: Any):
        super().__init__(**kwargs)
        self.network = network
        self.blank_index = blank_index
    def call(self, images: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.network(images, training=training)

    def _loss_for(self, batch: dict[str, tf.Tensor], training: bool) -> tf.Tensor:
        logits = self.network(batch["images"], training=training)
        losses = tf.nn.ctc_loss(
            labels=batch["labels"],
            logits=logits,
            label_length=batch["label_lengths"],
            logit_length=batch["input_lengths"],
            logits_time_major=False,
            blank_index=self.blank_index,
        )
        return tf.reduce_mean(losses)

    def train_step(self, data):
        batch = data[0]
        with tf.GradientTape() as tape:
            loss = self._loss_for(batch, training=True)
        gradients = tape.gradient(loss, self.network.trainable_variables)
        pairs = [(gradient, variable) for gradient, variable in zip(gradients, self.network.trainable_variables) if gradient is not None]
        clipped, variables = zip(*pairs)
        clipped, _ = tf.clip_by_global_norm(clipped, 5.0)
        self.optimizer.apply_gradients(zip(clipped, variables))
        return {"loss": loss}

    def test_step(self, data):
        return {"loss": self._loss_for(data[0], training=False)}


def edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def greedy_decode(logits: tf.Tensor, lengths: tf.Tensor, vocabulary: dict[str, Any]) -> list[str]:
    # TensorFlow's greedy decoder uses the final class as blank. Move class 0 to
    # the final position for decoding, then map decoded IDs back to 1..76.
    decoder_logits = tf.concat([logits[:, :, 1:], logits[:, :, :1]], axis=-1)
    time_major = tf.transpose(tf.nn.log_softmax(decoder_logits, axis=-1), [1, 0, 2])
    decoded, _ = tf.nn.ctc_greedy_decoder(time_major, lengths, merge_repeated=True)
    dense = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
    inverse = vocabulary["num_to_char"]
    predictions = []
    for row in dense:
        predictions.append("".join(inverse[str(int(token) + 1)] for token in row if token >= 0))
    return predictions


class ValidationCERCheckpoint(keras.callbacks.Callback):
    def __init__(self, network: keras.Model, validation_dataset: tf.data.Dataset,
                 validation_rows: list[dict[str, Any]], vocabulary: dict[str, Any], output_dir: Path):
        super().__init__()
        self.network = network
        self.validation_dataset = validation_dataset
        self.validation_rows = validation_rows
        self.vocabulary = vocabulary
        self.output_dir = output_dir
        self.best_cer = float("inf")
        self.best_path = output_dir / "new_iam_crnn_best.weights.h5"
        self.row_cursor = 0

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        logs = logs if logs is not None else {}
        self.row_cursor = 0
        distance = 0
        reference_chars = 0
        word_errors = 0
        exact_words = 0
        for batch, _ in self.validation_dataset:
            logits = self.network(batch["images"], training=False)
            predictions = greedy_decode(logits, batch["input_lengths"], self.vocabulary)
            labels = batch["labels"].numpy()
            label_lengths = batch["label_lengths"].numpy()
            for prediction, encoded, label_length in zip(predictions, labels, label_lengths):
                reference = "".join(
                    self.vocabulary["num_to_char"][str(int(token))]
                    for token in encoded[:int(label_length)]
                )
                distance += edit_distance(reference, prediction)
                reference_chars += len(reference)
                word_errors += prediction != reference
                exact_words += prediction == reference
                self.row_cursor += 1
        cer = distance / max(1, reference_chars)
        wer = word_errors / max(1, len(self.validation_rows))
        accuracy = exact_words / max(1, len(self.validation_rows))
        logs["val_cer"] = cer
        logs["val_wer"] = wer
        logs["val_exact_word_accuracy"] = accuracy
        print(f"\nval_cer={cer:.5f} val_wer={wer:.5f} val_exact_word_accuracy={accuracy:.5f}")
        if cer < self.best_cer:
            self.best_cer = cer
            self.network.save_weights(self.best_path)
            metadata = {
                "epoch": epoch + 1,
                "val_cer": cer,
                "val_wer": wer,
                "val_exact_word_accuracy": accuracy,
                "checkpoint": self.best_path.name,
            }
            (self.output_dir / "best_checkpoint.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    def on_train_end(self, logs: dict[str, Any] | None = None):
        if self.best_path.exists():
            self.network.load_weights(self.best_path)


def print_preflight() -> float:
    memory = psutil.virtual_memory()
    available_gb = memory.available / (1024 ** 3)
    print(
        f"RAM: {memory.available / 1e9:.2f} GB available / {memory.total / 1e9:.2f} GB total; "
        f"TensorFlow GPUs: {tf.config.list_physical_devices('GPU')}"
    )
    return available_gb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Run one optimizer update only; write no artifacts.")
    mode.add_argument("--train", action="store_true", help="Run the full configured training job.")
    args = parser.parse_args()

    config = load_config()
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    tf.random.set_seed(int(config["seed"]))
    available_gb = print_preflight()

    if args.train and available_gb < float(config["minimum_available_ram_gb_for_full_training"]):
        print(
            "Full training blocked: available RAM is below the configured "
            f"{config['minimum_available_ram_gb_for_full_training']:.1f} GB safety threshold."
        )
        return 2

    image_root = Path(config["image_root"])
    with open(config["vocabulary"], "r", encoding="utf-8") as handle:
        vocabulary = json.load(handle)
    if vocabulary["blank_index"] != int(config["ctc_blank_index"]):
        raise ValueError("Configured CTC blank index does not match the vocabulary.")
    if vocabulary["num_classes"] != int(config["classes"]):
        raise ValueError("Configured output classes do not match the vocabulary.")

    train_rows = load_rows(config["train_csv"], image_root, vocabulary, config)
    train_dataset = make_dataset(train_rows, config, training=True)
    network = build_network(config)
    trainer = CTCTrainer(network, blank_index=int(config["ctc_blank_index"]), name="ctc_trainer")
    trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=float(config["learning_rate"])))

    if args.smoke_test:
        batch, _ = next(iter(train_dataset.take(1)))
        with tf.GradientTape() as tape:
            loss = trainer._loss_for(batch, training=True)
        gradients = tape.gradient(loss, network.trainable_variables)
        if not bool(tf.math.is_finite(loss).numpy()):
            raise RuntimeError(f"Smoke-test CTC loss is not finite: {loss.numpy()}")
        if not gradients or any(
            not bool(tf.reduce_all(tf.math.is_finite(g)).numpy())
            for g in gradients if g is not None
        ):
            raise RuntimeError("Smoke-test produced a missing or non-finite gradient.")
        trainer.optimizer.apply_gradients(
            (g, v) for g, v in zip(gradients, network.trainable_variables) if g is not None
        )
        print(
            "SMOKE TEST PASSED: one CTC optimizer update completed; "
            f"batch_shape={tuple(batch['images'].shape)} labels_shape={tuple(batch['labels'].shape)} "
            f"loss={float(loss.numpy()):.6f}. No files were saved."
        )
        return 0

    validation_rows = load_rows(config["validation_csv"], image_root, vocabulary, config)
    validation_dataset = make_dataset(validation_rows, config, training=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "architecture.json").write_text(
        json.dumps({"model": network.to_json(), "config": config}, indent=2), encoding="utf-8"
    )
    cer_callback = ValidationCERCheckpoint(
        network, validation_dataset, validation_rows, vocabulary, OUTPUT_DIR
    )
    csv_logger = keras.callbacks.CSVLogger(str(OUTPUT_DIR / "training_history.csv"), append=False)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_cer", mode="min", patience=int(config["early_stopping_patience"]),
        restore_best_weights=False,
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_cer", mode="min", factor=0.5,
        patience=int(config["reduce_lr_patience"]),
        min_lr=float(config["minimum_learning_rate"]), verbose=1,
    )
    trainer.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=int(config["max_epochs"]),
        callbacks=[cer_callback, csv_logger, reduce_lr, early_stop],
    )
    print(f"Training complete. Best weights: {cer_callback.best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
