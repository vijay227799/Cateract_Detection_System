import argparse

import torch
from PIL import Image

from src.config import load_config
from src.dataset import build_transforms
from src.models import CLASS_NAMES, load_model


def predict_image(image, model, image_size, device="cpu"):
    """Takes a PIL image and returns {class_name: probability}."""
    tensor = build_transforms(image_size, train=False)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    return dict(zip(CLASS_NAMES, probs))


def main():
    parser = argparse.ArgumentParser(description="Predict cataract vs normal for one image.")
    parser.add_argument("image", help="Path to an image file (jpg/png)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = load_model(cfg["paths"]["checkpoint"])
    probs = predict_image(Image.open(args.image), model, cfg["model"]["image_size"])
    label = max(probs, key=probs.get)

    print(f"Prediction: {label}")
    for name, p in probs.items():
        print(f"  {name:>10}: {100 * p:.2f}%")


if __name__ == "__main__":
    main()
