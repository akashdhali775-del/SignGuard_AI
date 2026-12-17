"""IAM word-level CRNN inference using the restored weights-only checkpoint.

The nested Functional reconstruction strictly loads the existing 14 tensors.
Some unweighted graph settings are inferred from tensor dimensions, so this
service is experimental and does not imply production validation.
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT_DIR / "artifacts" / "handwriting" / "iam_crnn_restored.weights.h5"
VOCABULARY_PATH = ROOT_DIR / "artifacts" / "handwriting" / "iam_vocabulary.json"
EXPECTED_WEIGHT_TENSORS = 14


def build_nested_model() -> tf.keras.Model:
    """Reproduce the previously strictly loaded outer->inner model structure."""
    inner_input = tf.keras.Input(shape=(64, 256, 1), name="image")

    x = tf.keras.layers.Conv2D(
        32, (3, 3), padding="same", activation="relu", name="conv2d"
    )(inner_input)
    x = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), name="max_pooling2d"
    )(x)

    x = tf.keras.layers.Conv2D(
        64, (3, 3), padding="same", activation="relu", name="conv2d_1"
    )(x)
    x = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2), name="max_pooling2d_1"
    )(x)

    x = tf.keras.layers.Conv2D(
        128, (3, 3), padding="same", activation="relu", name="conv2d_2"
    )(x)
    x = tf.keras.layers.Permute((2, 1, 3), name="permute")(x)
    x = tf.keras.layers.Reshape((64, 2048), name="reshape")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True), name="bidirectional"
    )(x)
    x = tf.keras.layers.Dropout(0.5, name="dropout")(x)
    inner_output = tf.keras.layers.Dense(
        77, activation="softmax", name="dense"
    )(x)

    functional_model = tf.keras.Model(inner_input, inner_output, name="functional")
    outer_input = tf.keras.Input(shape=(64, 256, 1), name="training_image")
    outer_output = functional_model(outer_input)
    return tf.keras.Model(outer_input, outer_output, name="iam_training_model")


class IAMHandwritingRecognizer:
    """Load the existing IAM checkpoint and return experimental greedy CTC text."""

    def __init__(self) -> None:
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(f"IAM checkpoint not found: {CHECKPOINT_PATH}")
        if not VOCABULARY_PATH.is_file():
            raise FileNotFoundError(f"IAM vocabulary not found: {VOCABULARY_PATH}")

        with VOCABULARY_PATH.open("r", encoding="utf-8") as source:
            self.vocabulary = json.load(source)
        self._validate_vocabulary()

        self.model = build_nested_model()
        self.model.load_weights(str(CHECKPOINT_PATH))

        if tuple(self.model.input_shape) != (None, 64, 256, 1):
            raise ValueError(f"Unexpected IAM model input shape: {self.model.input_shape}")
        if tuple(self.model.output_shape) != (None, 64, 77):
            raise ValueError(f"Unexpected IAM model output shape: {self.model.output_shape}")
        if len(self.model.weights) != EXPECTED_WEIGHT_TENSORS:
            raise ValueError(
                f"Expected {EXPECTED_WEIGHT_TENSORS} loaded tensors, got {len(self.model.weights)}"
            )

    def _validate_vocabulary(self) -> None:
        char_to_num = self.vocabulary.get("char_to_num", {})
        num_to_char = self.vocabulary.get("num_to_char", {})
        if self.vocabulary.get("blank_index") != 0 or self.vocabulary.get("num_classes") != 77:
            raise ValueError("IAM vocabulary must use blank index 0 and 77 classes")
        if len(char_to_num) != 76 or set(char_to_num.values()) != set(range(1, 77)):
            raise ValueError("IAM vocabulary must map 76 characters to indices 1 through 76")
        if any(num_to_char.get(str(index)) != char for char, index in char_to_num.items()):
            raise ValueError("IAM vocabulary maps are not inverses")

    def predict(self, image_batch: np.ndarray) -> dict[str, object]:
        image_batch = np.asarray(image_batch, dtype=np.float32)
        if image_batch.shape != (1, 64, 256, 1):
            raise ValueError("Expected IAM image batch shape (1, 64, 256, 1)")
        if not np.all(np.isfinite(image_batch)):
            raise ValueError("IAM image contains non-finite pixel values")

        probabilities = np.asarray(self.model(image_batch, training=False))[0]
        if probabilities.shape != (64, 77) or not np.all(np.isfinite(probabilities)):
            raise RuntimeError("IAM model returned invalid output values or shape")

        # Match the experimental evaluator: log probabilities, time-major input,
        # greedy CTC decoding, repeated-token merge, and blank index 0.
        clipped = np.clip(probabilities, 1e-7, 1.0)
        log_probabilities = tf.math.log(tf.convert_to_tensor(clipped, tf.float32))
        batch_major = log_probabilities[tf.newaxis, ...]
        time_major = tf.transpose(batch_major, (1, 0, 2))
        decoded, _ = tf.nn.ctc_greedy_decoder(
            time_major,
            sequence_length=tf.constant([64], dtype=tf.int32),
            merge_repeated=True,
            blank_index=0,
        )
        token_ids = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()[0]
        characters = []
        for token_id in token_ids:
            if token_id < 0:
                continue
            character = self.vocabulary["num_to_char"].get(str(int(token_id)))
            if int(token_id) == 0 or character is None:
                raise RuntimeError(f"IAM CTC decoder returned invalid character index {token_id}")
            characters.append(character)

        transcription = "".join(characters)
        return {
            "transcription": transcription,
            "character_count": len(transcription),
            "preprocessing_status": "experimental",
            "accuracy_status": "not production-validated",
        }
