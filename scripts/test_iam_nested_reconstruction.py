"""Strict nested-model reconstruction test for the IAM CRNN checkpoint.

No training or permissive weight loading is performed. Pooling dimensions,
activation settings, and dropout rate are not encoded in this weights-only
checkpoint. The pooling schedule below is an explicit candidate that satisfies
the known input, sequence, and LSTM feature dimensions; it is not asserted to
be the original training configuration.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "backend" / "artifacts" / "handwriting"
CHECKPOINT_PATH = ARTIFACT_DIR / "iam_crnn_restored.weights.h5"
VOCABULARY_PATH = ARTIFACT_DIR / "iam_vocabulary.json"

EXPECTED_TENSOR_SHAPES = {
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
    """Read and validate all expected saved tensors before model construction."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    tensors: dict[str, list[np.ndarray]] = {}
    with h5py.File(CHECKPOINT_PATH, "r") as checkpoint:
        root = checkpoint["layers/functional/layers"]
        print("Checkpoint weighted groups:")
        for layer_name in sorted(root.keys()):
            layer_group = root[layer_name]
            items: list[tuple[str, np.ndarray]] = []
            layer_group.visititems(
                lambda name, obj: items.append((name, obj[()]))
                if isinstance(obj, h5py.Dataset) else None
            )
            items.sort(key=lambda pair: pair[0])
            for relative_path, value in items:
                print(f"  {layer_name}/{relative_path}: {value.shape}")
                if layer_name == "bidirectional":
                    direction = relative_path.split("/cell/vars/")[0]
                    tensor_key = f"bidirectional/{direction}/cell"
                else:
                    tensor_key = layer_name
                tensors.setdefault(tensor_key, []).append(value)

    observed_shapes = {
        name: [tuple(value.shape) for value in values]
        for name, values in tensors.items()
    }
    if observed_shapes != EXPECTED_TENSOR_SHAPES:
        raise ValueError(
            "Checkpoint tensor inventory differs from expected hierarchy. "
            f"Observed: {observed_shapes}"
        )
    return tensors


def build_nested_model() -> tf.keras.Model:
    """Build outer iam_training_model -> inner Functional named functional."""
    inner_input = tf.keras.Input(shape=(64, 256, 1), name="image")

    x = tf.keras.layers.Conv2D(
        32, (3, 3), padding="same", activation="relu", name="conv2d"
    )(inner_input)
    # Candidate inferred from dimensions: two (2, 2) pools yield 16 × 64.
    # The HDF5 file records two pooling layers, but not their pool sizes.
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d")(x)

    x = tf.keras.layers.Conv2D(
        64, (3, 3), padding="same", activation="relu", name="conv2d_1"
    )(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_1")(x)

    x = tf.keras.layers.Conv2D(
        128, (3, 3), padding="same", activation="relu", name="conv2d_2"
    )(x)
    # (batch, 16, 64, 128) -> (batch, 64, 16, 128) -> (batch, 64, 2048).
    x = tf.keras.layers.Permute((2, 1, 3), name="permute")(x)
    x = tf.keras.layers.Reshape((64, 2048), name="reshape")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True),
        name="bidirectional",
    )(x)
    x = tf.keras.layers.Dropout(0.5, name="dropout")(x)
    inner_output = tf.keras.layers.Dense(
        77, activation="softmax", name="dense"
    )(x)

    functional_model = tf.keras.Model(
        inner_input, inner_output, name="functional"
    )

    outer_input = tf.keras.Input(shape=(64, 256, 1), name="training_image")
    outer_output = functional_model(outer_input)
    return tf.keras.Model(
        outer_input, outer_output, name="iam_training_model"
    )


def verify_loaded_tensors(
    model: tf.keras.Model,
    checkpoint_tensors: dict[str, list[np.ndarray]],
) -> int:
    """Verify every model variable equals the corresponding saved tensor."""
    functional = model.get_layer("functional")
    bidirectional = functional.get_layer("bidirectional")
    layer_map = {
        "conv2d": functional.get_layer("conv2d"),
        "conv2d_1": functional.get_layer("conv2d_1"),
        "conv2d_2": functional.get_layer("conv2d_2"),
        "bidirectional/forward_layer/cell": bidirectional.forward_layer,
        "bidirectional/backward_layer/cell": bidirectional.backward_layer,
        "dense": functional.get_layer("dense"),
    }

    count = 0
    for key, layer in layer_map.items():
        loaded_values = layer.get_weights()
        saved_values = checkpoint_tensors[key]
        if len(loaded_values) != len(saved_values):
            raise ValueError(
                f"Tensor count mismatch for {key}: model={len(loaded_values)}, "
                f"checkpoint={len(saved_values)}"
            )
        for index, (loaded, saved) in enumerate(zip(loaded_values, saved_values)):
            if loaded.shape != saved.shape or not np.array_equal(loaded, saved):
                raise ValueError(
                    f"Tensor mismatch after strict load: {key}[{index}], "
                    f"model shape={loaded.shape}, checkpoint shape={saved.shape}"
                )
            count += 1

    if count != 14:
        raise ValueError(f"Expected 14 loaded tensors, verified {count}")
    return count


def validate_vocabulary() -> None:
    with VOCABULARY_PATH.open("r", encoding="utf-8") as vocabulary_file:
        vocabulary = json.load(vocabulary_file)

    char_to_num = vocabulary.get("char_to_num", {})
    num_to_char = vocabulary.get("num_to_char", {})
    if vocabulary.get("blank_index") != 0 or vocabulary.get("num_classes") != 77:
        raise ValueError("Vocabulary must have blank_index 0 and num_classes 77")
    if len(char_to_num) != 76 or len(num_to_char) != 76:
        raise ValueError("Vocabulary must contain 76 non-blank characters")
    if set(char_to_num.values()) != set(range(1, 77)):
        raise ValueError("Vocabulary character indices must cover 1 through 76")
    if any(num_to_char.get(str(index)) != char
           for char, index in char_to_num.items()):
        raise ValueError("Vocabulary maps are not inverses")
    print("Vocabulary compatibility passed: 76 symbols, blank 0, 77 classes")


def main() -> None:
    # Checkpoint inspection precedes construction, as a guard against loading
    # into an unverified candidate.
    checkpoint_tensors = inspect_checkpoint()
    model = build_nested_model()
    print("Nested candidate input:", model.input_shape)
    print("Nested candidate output:", model.output_shape)

    # Strict loading only. Any mismatch aborts before vocabulary/forward checks.
    try:
        model.load_weights(str(CHECKPOINT_PATH))
    except Exception as error:
        print(f"STRICT WEIGHT LOAD FAILED: {type(error).__name__}: {error}")
        raise SystemExit(1) from error

    tensor_count = verify_loaded_tensors(model, checkpoint_tensors)
    print(f"Strict weight load passed; verified all {tensor_count} tensors exactly")

    validate_vocabulary()

    sample = np.random.default_rng(0).random(
        (1, 64, 256, 1), dtype=np.float32
    )
    output = model(sample, training=False).numpy()
    print("Forward output shape:", output.shape)
    if output.shape != (1, 64, 77):
        raise ValueError(f"Expected (1, 64, 77), received {output.shape}")
    if not np.all(np.isfinite(output)):
        raise ValueError("Forward output contains NaN or infinity")
    print("Forward pass passed; all values are finite")
    print("Random-input forward pass does not establish OCR accuracy.")


if __name__ == "__main__":
    main()
