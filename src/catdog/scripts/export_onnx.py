"""Convert the trained Keras model to ONNX for the web service.

The web service runs the model with onnxruntime instead of TensorFlow, because
TensorFlow's official builds crash with "illegal instruction" on CPUs without
AVX (common in NAS devices). This script needs the "train" dependency group.
"""
import sys

import numpy as np
import onnxruntime as ort
from tensorflow import keras

from catdog.constants import IMG_SIZE, MODEL_PATH, ONNX_MODEL_PATH

# Largest allowed difference between Keras and ONNX predictions (0-1 scale)
MAX_ALLOWED_DIFF = 1e-4


def main():
    print(f"Loading Keras model from {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)

    # Keras refuses to export a model that has never been called
    sample_shape = (1, *IMG_SIZE, 3)
    model(np.zeros(sample_shape, dtype="float32"))

    print(f"Exporting ONNX model to {ONNX_MODEL_PATH}")
    model.export(str(ONNX_MODEL_PATH), format="onnx")

    # Make sure the converted model predicts the same as the original
    rng = np.random.default_rng(0)
    batch = rng.random((16, *IMG_SIZE, 3), dtype=np.float32)
    keras_pred = model.predict(batch, verbose=0)

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    onnx_pred = session.run(None, {session.get_inputs()[0].name: batch})[0]

    diff = float(np.abs(keras_pred - onnx_pred).max())
    print(f"Max difference between Keras and ONNX predictions: {diff:.2e}")
    if diff > MAX_ALLOWED_DIFF:
        ONNX_MODEL_PATH.unlink(missing_ok=True)
        sys.exit(f"ONNX model does not match the Keras model (diff {diff} > {MAX_ALLOWED_DIFF})")


if __name__ == "__main__":
    main()
