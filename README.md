# Cataract Detection

A prototype that classifies an eye image as **cataract** or **normal** using a
ResNet18 model fine-tuned with PyTorch, with a Streamlit web interface.

> For demonstration and prototype use only. This is not a medical diagnosis.

## Project structure

```
Cataract_Detection_System/
├── app.py                  Streamlit web app
├── configs/config.yaml     Paths, image size, training settings
├── checkpoints/            Trained model is saved here (created by training)
├── data/processed_images/  Your dataset (not included)
│   ├── train/cataract/  train/normal/
│   └── test/cataract/   test/normal/
└── src/
    ├── config.py           Loads config.yaml
    ├── dataset.py          Transforms and data loaders
    ├── models.py           ResNet18 model definition and loading
    ├── train.py            Training
    ├── evaluate.py         Accuracy on the test set
    └── predict.py          Prediction for a single image
```

## 1. Setup

Use Python 3.9 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Run every command from the project root (the folder containing `app.py`).

## 2. Add the dataset

Copy your images into the folders below. The folder names must match exactly
(`cataract` and `normal`, lowercase):

```
data/processed_images/train/cataract/   (cataract images for training)
data/processed_images/train/normal/     (normal images for training)
data/processed_images/test/cataract/    (held-out cataract images for testing)
data/processed_images/test/normal/      (held-out normal images for testing)
```

The `test` folder is used only for the final evaluation. Part of `train` is
used as the validation set during training.

## 3. Train the model

```bash
python -m src.train
```

This fine-tunes ResNet18 and saves the best model to `checkpoints/cataract_model.pth`.
The first run downloads the ImageNet pretrained weights (internet needed once).
Without internet, use `python -m src.train --no-pretrained`. Accuracy is usually lower
in that case.

Useful options:

```bash
python -m src.train --epochs 5          # fewer epochs for a quick test
python -m src.train --config my.yaml    # use another config file
```

Training speed: on CPU, a few thousand images can take a long time per epoch. A GPU is much faster.

## 4. Evaluate on the test set

```bash
python -m src.evaluate
```

Prints test accuracy, a confusion matrix, and per-class recall.

## 5. Predict one image from the command line

```bash
python -m src.predict path/to/eye_image.jpg
```

## 6. Run the web app

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (usually http://localhost:8501).
Upload a jpg or png to see the prediction. The app needs the trained
`checkpoints/cataract_model.pth`. If it is missing, the app shows an error
telling you to run training first.

## Configuration

All settings are in `configs/config.yaml`:

| Key | Meaning |
|---|---|
| `paths.data_dir` | Dataset folder |
| `paths.checkpoint` | Where the trained model is saved and loaded from |
| `model.image_size` | Input size (224 for ResNet18) |
| `model.pretrained` | Start from ImageNet weights |
| `training.epochs`, `batch_size`, `learning_rate`, `val_split`, `seed` | Training settings |

## Troubleshooting

- **"No trained model found"**: run `python -m src.train` first.
- **"must contain exactly the class folders"**: check the folder names. They must be `cataract` and `normal` in both `train` and `test`.
- **"No training images found"**: the `train` folders are empty.
- **Module not found, `src`**: run commands from the project root, using `python -m ...`.

## Model

ResNet18 (torchvision), pretrained on ImageNet, with the final layer replaced by a
2-class output (cataract, normal).

## License

MIT. See `LICENSE`.
