import argparse

import torch

from src.config import load_config
from src.dataset import get_test_loader
from src.models import CLASS_NAMES, load_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained model on the test set.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader, n_test = get_test_loader(cfg["paths"]["data_dir"], cfg["model"]["image_size"],
                                     cfg["training"]["batch_size"], cfg["training"]["num_workers"])
    model = load_model(cfg["paths"]["checkpoint"], device)

    k = len(CLASS_NAMES)
    confusion = torch.zeros(k, k, dtype=torch.long)  # rows = actual, columns = predicted
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(1).cpu()
            for actual, predicted in zip(labels, preds):
                confusion[actual, predicted] += 1

    total = confusion.sum().item()
    correct = confusion.diag().sum().item()
    print(f"Test images: {total}")
    print(f"Test accuracy: {100 * correct / total:.2f}%\n")

    print("Confusion matrix (rows = actual, columns = predicted):")
    print(" " * 12 + "".join(f"{name:>12}" for name in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:>12}" + "".join(f"{confusion[i, j].item():>12}" for j in range(k)))

    print()
    for i, name in enumerate(CLASS_NAMES):
        row_total = confusion[i].sum().item()
        recall = confusion[i, i].item() / row_total if row_total else 0.0
        print(f"Recall for {name}: {100 * recall:.2f}%")


if __name__ == "__main__":
    main()
