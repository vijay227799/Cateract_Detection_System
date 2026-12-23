import argparse
import random

import torch
import torch.nn as nn
import torch.optim as optim

from src.config import load_config
from src.dataset import get_train_val_loaders
from src.models import build_model


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += images.size(0)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser(description="Train the cataract classifier (ResNet18).")
    parser.add_argument("--config", default=None, help="Path to a config file")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs in config")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Train from random weights (no internet download needed)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg, mcfg = cfg["training"], cfg["model"]
    epochs = args.epochs or tcfg["epochs"]
    pretrained = mcfg["pretrained"] and not args.no_pretrained
    checkpoint_path = cfg["paths"]["checkpoint"]

    set_seed(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, n_train, n_val = get_train_val_loaders(
        cfg["paths"]["data_dir"], mcfg["image_size"], tcfg["batch_size"],
        tcfg["val_split"], tcfg["seed"], tcfg["num_workers"],
    )
    if n_train == 0:
        raise SystemExit(f"No training images found in {cfg['paths']['data_dir']}/train. "
                         "Add images to the cataract and normal folders first.")
    print(f"Training images: {n_train} | Validation images: {n_val}")

    model = build_model(pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=tcfg["learning_rate"])

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        if n_val > 0:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, False)
        else:
            val_loss, val_acc = train_loss, train_acc  # no validation split available

        print(f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")

        # Keep the weights from the epoch with the best validation accuracy
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  saved best model -> {checkpoint_path}")

    print(f"Training finished. Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
