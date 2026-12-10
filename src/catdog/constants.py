from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT_DIR / 'dataset' / 'train'
VAL_DIR = ROOT_DIR / 'dataset' / 'validation'
# Kept outside of Flask's static folder so uploads are only reachable through
# the one-time-view route in app.py, which deletes them after serving.
UPLOAD_FOLDER = ROOT_DIR / 'uploads'
# Extensions the model's training pipeline (flow_from_directory) supports that
# browsers can also display on the result page, mapped to Pillow's format name.
ALLOWED_IMAGE_FORMATS = {
    'jpg': 'JPEG',
    'jpeg': 'JPEG',
    'png': 'PNG',
    'bmp': 'BMP',
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
# Uploads that are never viewed are removed after this many seconds.
UPLOAD_TTL_SECONDS = 10 * 60
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_PATH = ROOT_DIR / 'models' / "cat_dog_model.keras"
# Generated from MODEL_PATH by `uv run export-onnx`; used by the web service
ONNX_MODEL_PATH = ROOT_DIR / 'models' / "cat_dog_model.onnx"