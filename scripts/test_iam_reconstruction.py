"""Strict checkpoint compatibility smoke test for the IAM CRNN candidate.

This script performs no training and does not modify the checkpoint or
vocabulary. The convolution/pooling arrangement is a candidate chosen to
produce the reported (64, 512) CNN sequence features; the weights-only file
does not record pooling configuration.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = (
    PROJECT_ROOT / "backend" / "artifacts" / "handwriting"
    / "iam_crnn_restored.weights.h5"
)
VOCABULARY_PATH = (
    PROJECT_ROOT / "backend" / "artifacts" / "handwriting"
    / "iam_vocabulary.json"
)


EXPECTED_CHECKPOINT_SHAPES = {
    "conv2d": [(3, 3, 1, 32), (32,)],
    "conv2d_1": [(3, 3, 32, 64), (64,)],
    "conv2d_2": [(3, 3, 64, 128), (128,)],
    "bidirectional/forward_layer/cell": [
        (2048, 512), (128, 512), (512,),
    ],
    "bidirectional/backward_layer/cell": [
        (2048, 512), (128, 512), (512,),
    ],
    "dense": [(256, 77), (77,)],
}


def inspect_checkpoint() -> dict[str, list[np.ndarray]]:
    """Print checkpoint tensors and stop on unexpected names or shapes."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    tensors: dict[str, list[np.ndarray]] = {}
    with h5py.File(CHECKPOINT_PATH, "r") as checkpoint:
        layer_root = checkpoint["layers/functional/layers"]
        print("Checkpoint weighted layer groups and tensor shapes:")

        for layer_name in sorted(layer_root.keys()):
            layer_group = layer_root[layer_name]
            datasets: list[tuple[str, np.ndarray]] = []

            def collect(name, item):
                if isinstance(item, h5py.Dataset):
                    datasets.append((name, item[()]))

            layer_group.visititems(collect)
            if not datasets:
                continue

            datasets.sort(key=lambda item: item[0])
            for relative_name, value in datasets:
                print(f"  {layer_name}/{relative_name}: {value.shape}")
                if layer_name == "bidirectional":
                    direction = relative_name.split("/cell/vars/")[0]
                    key = f"bidirectional/{direction}/cell"
                else:
                    key = layer_name
                tensors.setdefault(key, []).append(value)

    observed = {key: [tuple(value.shape) for value in values]
                for key, values in tensors.items()}
    expected_keys = set(EXPECTED_CHECKPOINT_SHAPES)
    if set(observed) != expected_keys:
        raise ValueError(
            "Checkpoint weighted-layer mismatch: "
            f"missing={sorted(expected_keys - set(observed))}, "
            f"unexpected={sorted(set(observed) - expected_keys)}"
        )
    for key, expected_shapes in EXPECTED_CHECKPOINT_SHAPES.items():
        if observed[key] != expected_shapes:
            raise ValueError(
                f"Checkpoint tensor mismatch for {key}: "
                f"expected {expected_shapes}, found {observed[key]}"
            )
    return tensors


def build_candidate_crnn() -> tf.keras.Model:
    """Build a candidate graph with the reported input/output dimensions."""
    image = tf.keras.Input(shape=(64, 256, 1), name="training_image")

    x = tf.keras.layers.Conv2D(
        32, (3, 3), padding="same", activation="relu", name="conv2d"
    )(image)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Conv2D(
        64, (3, 3), padding="same", activation="relu", name="conv2d_1"
    )(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Conv2D(
        128, (3, 3), padding="same", activation="relu", name="conv2d_2"
    )(x)
    # Produces height 4, width 64, channels 128: 64 steps of 512 features.
    x = tf.keras.layers.MaxPooling2D(pool_size=(4, 1))(x)
    x = tf.keras.layers.Reshape((64, 512), name="sequence_features")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True),
        name="bidirectional",
    )(x)
    output = tf.keras.layers.Dense(
        77, activation="softmax", name="dense"
    )(x)
    return tf.keras.Model(image, output, name="iam_training_model")


def validate_vocabulary() -> None:
    if not VOCABULARY_PATH.is_file():
        raise FileNotFoundError(f"Vocabulary not found: {VOCABULARY_PATH}")

    with VOCABULARY_PATH.open("r", encoding="utf-8") as vocabulary_file:
        vocabulary = json.load(vocabulary_file)

    char_to_num = vocabulary.get("char_to_num", {})
    num_to_char = vocabulary.get("num_to_char", {})
    blank_index = vocabulary.get("blank_index")
    num_classes = vocabulary.get("num_classes")

    if blank_index != 0 or num_classes != 77:
        raise ValueError(
            f"Expected blank_index=0 and num_classes=77; got "
            f"{blank_index=} {num_classes=}"
        )
    if len(char_to_num) != 76 or len(num_to_char) != 76:
        raise ValueError("Expected exactly 76 non-blank vocabulary characters")
    if set(char_to_num.values()) != set(range(1, 77)):
        raise ValueError("char_to_num must map each class index 1 through 76 once")
    if any(num_to_char.get(str(index)) != character
           for character, index in char_to_num.items()):
        raise ValueError("char_to_num and num_to_char are not inverse mappings")

    print("Vocabulary valid: 76 characters, indices 1–76, CTC blank 0, 77 classes")


def verify_checkpoint_loaded(
    model: tf.keras.Model,
    checkpoint_tensors: dict[str, list[np.ndarray]],
) -> None:
    """Compare every loaded model variable to its stored checkpoint tensor."""
    layer_pairs = {
        "conv2d": model.get_layer("conv2d"),
        "conv2d_1": model.get_layer("conv2d_1"),
        "conv2d_2": model.get_layer("conv2d_2"),
        "bidirectional/forward_layer/cell": (
            model.get_layer("bidirectional").forward_layer
        ),
        "bidirectional/backward_layer/cell": (
            model.get_layer("bidirectional").backward_layer
        ),
        "dense": model.get_layer("dense"),
    }

    expected_variable_count = sum(len(layer.get_weights()) for layer in layer_pairs.values())
    stored_variable_count = sum(len(values) for values in checkpoint_tensors.values())
    if expected_variable_count != stored_variable_count:
        raise ValueError(
            f"Weight count mismatch: model has {expected_variable_count}, "
            f"checkpoint has {stored_variable_count}"
        )

    for checkpoint_layer, model_layer in layer_pairs.items():
        loaded_values = model_layer.get_weights()
        stored_values = checkpoint_tensors[checkpoint_layer]
        if len(loaded_values) != len(stored_values):
            raise ValueError(f"Loaded tensor count mismatch for {checkpoint_layer}")
        for index, (loaded, stored) in enumerate(zip(loaded_values, stored_values)):
            if loaded.shape != stored.shape or not np.array_equal(loaded, stored):
                raise ValueError(
                    f"Checkpoint tensor was not loaded exactly: "
                    f"{checkpoint_layer} tensor {index}; "
                    f"loaded {loaded.shape}, stored {stored.shape}"
                )

    print(f"Strict checkpoint load verified: {stored_variable_count} tensors matched exactly")


def main() -> None:
    # Inspect every checkpoint layer and tensor before constructing the graph.
    checkpoint_tensors = inspect_checkpoint()
    validate_vocabulary()

    model = build_candidate_crnn()
    print("Candidate model input shape:", model.input_shape)
    print("Candidate model output shape:", model.output_shape)

    # skip_mismatch=False is explicit; any incompatible checkpoint aborts here.
    model.load_weights(str(CHECKPOINT_PATH), skip_mismatch=False)
    verify_checkpoint_loaded(model, checkpoint_tensors)

    random_input = np.random.default_rng(0).random(
        (1, 64, 256, 1), dtype=np.float32
    )
    output = model(random_input, training=False).numpy()
    print("Forward-pass output shape:", output.shape)

    if output.shape != (1, 64, 77):
        raise ValueError(f"Expected output shape (1, 64, 77), got {output.shape}")
    if not np.all(np.isfinite(output)):
        raise ValueError("Forward pass returned NaN or infinity values")

    print("Forward pass passed: all output values are finite")
    print(
        "Note: this validates candidate loading and inference only; it does not "
        "verify historical architecture details, preprocessing, or OCR accuracy."
    )


if __name__ == "__main__":
    main()
