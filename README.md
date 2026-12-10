# CatDog

CatDog is a small web app that tells you whether a photo shows a cat or a dog. You upload an image, and a convolutional neural network (CNN) predicts which one it is, with a confidence score for each.

The model is trained with TensorFlow/Keras, converted to ONNX, and served by a Flask app that ships as a Docker image, ready to self-host (for example on a NAS with Dockge).

## How it works

1. **Train**: `train.py` trains a CNN on labelled cat and dog photos and saves it as `models/cat_dog_model.keras`.
2. **Convert**: `export_onnx.py` converts the Keras model to ONNX (`models/cat_dog_model.onnx`) and checks that both versions give the same predictions.
3. **Serve**: the Flask app loads the ONNX model with ONNX Runtime. Uploaded photos are resized to 224×224, scaled to 0–1 and scored. A score of 0.5 or higher means dog, lower means cat.

The web service doesn't use TensorFlow at all. The official TensorFlow builds need a CPU with AVX instructions, which many NAS processors (such as Intel Celeron J-series) lack. ONNX Runtime has no such requirement. It also makes the Docker image about 7× smaller (about 520 MB instead of 3.6 GB).

## Tools used

| Tool | What it's used for |
|---|---|
| [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) | Building and training the CNN |
| [SciPy](https://scipy.org/) | Image augmentation during training (used by Keras) |
| [tf2onnx](https://github.com/onnx/tensorflow-onnx) / [ONNX](https://onnx.ai/) | Converting the trained Keras model to the ONNX format |
| [ONNX Runtime](https://onnxruntime.ai/) | Running the model in the web service |
| [Flask](https://flask.palletsprojects.com/) | The web app: upload page, prediction, result page |
| [Gunicorn](https://gunicorn.org/) | Production web server inside the container |
| [Pillow](https://python-pillow.org/) / [NumPy](https://numpy.org/) | Checking, loading and preparing uploaded images |
| [uv](https://docs.astral.sh/uv/) | Python dependency management (`pyproject.toml`, `uv.lock`) |
| [Docker](https://www.docker.com/) | Multi-stage image build (export → build → runtime) |
| [GitHub Container Registry](https://ghcr.io) | Hosting the published image, `ghcr.io/richbustamante/catdog` |
| [Docker Compose](https://docs.docker.com/compose/) / [Dockge](https://github.com/louislam/dockge) | Running the service, e.g. on a NAS |
| [Git LFS](https://git-lfs.com/) | Storing the trained model files in the repo |
| [Ruff](https://docs.astral.sh/ruff/) | Linting |

## The model

A compact CNN built with Keras:

- Input: 224×224 RGB image, pixel values scaled to 0–1
- 3 convolution blocks (32, 64 and 128 filters, 3×3 kernels, ReLU), each followed by max pooling
- Flatten → dense layer of 128 units (ReLU) → 50% dropout
- One sigmoid output: the probability that the image is a dog

It is trained for 10 epochs with batch size 32, using the Adam optimizer and binary cross-entropy loss. To help the model generalise, training images are randomly rotated (up to 20°), zoomed (up to 20%) and flipped horizontally.

## Training data

The model was trained on the [Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset/data) from Kaggle. Its labelled cat and dog photos were used both to train the model and to measure its accuracy on a held-out validation set.

The dataset is not included in this repository. To retrain, download it and arrange it as:

```
dataset/
├── train/
│   ├── cats/
│   └── dogs/
└── validation/
    ├── cats/
    └── dogs/
```

Keras assigns labels by folder name in alphabetical order, so the cat folder must sort before the dog folder (cat = 0, dog = 1).

## Running locally

You need Python 3.11–3.13 (TensorFlow doesn't support 3.14 yet), [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/). Without Git LFS, the model files are only small placeholders.

```sh
git lfs install
git clone https://github.com/RichBustamante/CatDog.git
cd CatDog
uv sync                  # installs everything, including TensorFlow
uv run export-onnx       # creates models/cat_dog_model.onnx from the Keras model
uv run web               # starts the app at http://127.0.0.1:5000
```

To retrain the model on the dataset, run `uv run train` and then `uv run export-onnx` again.

`uv run web` uses Flask's development server in debug mode, which is meant for local use only. Use the Docker image to host the app.

## Running with Docker

The published image is built for x86-64 and contains everything it needs, including the ONNX model:

```sh
docker compose up -d
```

This uses [`compose.yaml`](compose.yaml) to start CatDog on port 8000 in its own `catdog` network. To use it with Dockge, create a new stack and paste in the contents of `compose.yaml`.

| Variable | Default | Purpose |
|---|---|---|
| `CATDOG_PORT` | `8000` | Port on the host |
| `CATDOG_MEMORY_LIMIT` | `512m` | Memory cap for the container (it uses about 130 MB) |

To build the image yourself instead of pulling it:

```sh
docker build -t ghcr.io/richbustamante/catdog:latest .
```

The build converts the model to ONNX in its own stage, using TensorFlow on the build machine, and stops if the converted model doesn't match the original. The final image contains only the web service's dependencies and the `.onnx` model.

## Uploads and privacy

- Only `.jpg`, `.jpeg`, `.png` and `.bmp` images up to 10 MB are accepted. The file's contents are checked, not just its name.
- Uploaded photos are given random names and deleted as soon as the result page has shown them. Photos that are never viewed are deleted after 10 minutes.
- In the Docker setup, uploads are kept in memory and never written to disk.
- The container runs as a non-root user on a read-only filesystem, with all extra Linux privileges dropped.

## Project layout

```
src/catdog/
├── constants.py          # paths, image size, upload limits, training settings
└── scripts/
    ├── app.py            # Flask web app (uses the ONNX model)
    ├── train.py          # trains the Keras model
    ├── export_onnx.py    # converts the Keras model to ONNX
    ├── predict.py        # predicts a single image with the Keras model
    └── templates/        # HTML pages
models/                   # trained models (Git LFS)
Dockerfile                # multi-stage image build
compose.yaml              # Docker Compose / Dockge stack
```

## License

[MIT](LICENSE)
