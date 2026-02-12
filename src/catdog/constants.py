from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT_DIR / 'dataset' / 'train'
VAL_DIR = ROOT_DIR / 'dataset' / 'validation'
UPLOAD_FOLDER = ROOT_DIR / 'src' / 'catdog' / 'scripts' / 'static' / 'uploads'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_PATH = ROOT_DIR / 'models' / "cat_dog_model.keras"