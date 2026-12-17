"""Read-only comparison of IAM checkpoint and candidate Keras hierarchies.

This diagnostic prints HDF5 groups, attributes, and every tensor shape, then
prints the candidate model's layer tree. It deliberately does not load weights.
"""

from pathlib import Path

import h5py
import tensorflow as tf

from test_iam_reconstruction import build_candidate_crnn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = (
    PROJECT_ROOT / "backend" / "artifacts" / "handwriting"
    / "iam_crnn_restored.weights.h5"
)


def format_attrs(attributes) -> str:
    return repr({
        key: value.decode("utf-8") if isinstance(value, bytes) else value
        for key, value in attributes.items()
    })


def print_hdf5_hierarchy() -> None:
    print(f"HDF5 hierarchy: {CHECKPOINT_PATH}")
    with h5py.File(CHECKPOINT_PATH, "r") as checkpoint:
        print("/ [root]", format_attrs(checkpoint.attrs))

        def visit(name, item):
            path = f"/{name}"
            if isinstance(item, h5py.Group):
                print(f"{path}/ [group] attrs={format_attrs(item.attrs)}")
            else:
                print(
                    f"{path} [dataset] shape={item.shape} "
                    f"dtype={item.dtype} attrs={format_attrs(item.attrs)}"
                )

        checkpoint.visititems(visit)


def print_candidate_hierarchy(model: tf.keras.Model) -> None:
    print("\nCandidate model hierarchy (no weights loaded):")
    print(f"model={model.name} input={model.input_shape} output={model.output_shape}")

    def visit(parent: tf.keras.layers.Layer, path: str) -> None:
        for layer in getattr(parent, "layers", []):
            layer_path = f"{path}/{layer.name}"
            weights = [tuple(weight.shape) for weight in layer.weights]
            try:
                input_shape = tuple(layer.input.shape) if hasattr(layer, "input") else None
            except (AttributeError, ValueError):
                input_shape = None
            try:
                output_shape = tuple(layer.output.shape) if hasattr(layer, "output") else None
            except (AttributeError, ValueError):
                output_shape = None
            print(
                f"{layer_path}: {layer.__class__.__name__} "
                f"input={input_shape} output={output_shape} weights={weights}"
            )
            if isinstance(layer, tf.keras.Model):
                visit(layer, layer_path)

    visit(model, model.name)


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print_hdf5_hierarchy()
    candidate = build_candidate_crnn()
    print_candidate_hierarchy(candidate)

    print(
        "\nComparison: checkpoint weights are nested under "
        "layers/functional/layers/... while the current candidate places its "
        "weighted layers at the top-level model. The checkpoint also stores "
        "only two MaxPooling2D groups and includes Permute, Reshape, and Dropout "
        "groups; the candidate currently has three pools and no Permute or "
        "Dropout layer. No weight loading was attempted."
    )
    print(
        "Smallest hierarchy adjustment: represent the root model as "
        "iam_training_model with its training_image input and a nested "
        "Functional submodel named functional containing the CRNN layers. "
        "Matching only the wrapper is not enough to prove exact architecture "
        "or weight compatibility; the nested layer configuration still needs "
        "to be recovered or validated with a later strict load."
    )


if __name__ == "__main__":
    main()
