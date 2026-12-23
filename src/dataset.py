from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.models import CLASS_NAMES, MEAN, STD


def build_transforms(image_size, train):
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def _check_classes(dataset, split_name):
    if dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"The '{split_name}' folder must contain exactly the class folders "
            f"{CLASS_NAMES}, but found {dataset.classes}."
        )


def get_train_val_loaders(data_dir, image_size, batch_size, val_split, seed, num_workers=0):
    """Splits data_dir/train into a training part and a validation part.
    The test folder is never touched here."""
    train_root = Path(data_dir) / "train"
    # Two views of the same folder: augmented for training, plain for validation
    train_full = datasets.ImageFolder(train_root, build_transforms(image_size, train=True))
    val_full = datasets.ImageFolder(train_root, build_transforms(image_size, train=False))
    _check_classes(train_full, "train")

    n = len(train_full)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_val = int(n * val_split)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, len(train_idx), len(val_idx)


def get_test_loader(data_dir, image_size, batch_size, num_workers=0):
    test_root = Path(data_dir) / "test"
    test_ds = datasets.ImageFolder(test_root, build_transforms(image_size, train=False))
    _check_classes(test_ds, "test")
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader, len(test_ds)
