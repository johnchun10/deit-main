import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def train_transforms(img_size):

    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean = (0.5071, 0.4867, 0.4408), std = (0.2675, 0.2565, 0.2761)),
            transforms.RandomErasing(p=0.25)
        ]
    )


def val_transforms(img_size):

    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean = (0.5071, 0.4867, 0.4408), std = (0.2675, 0.2565, 0.2761)),
        ]
    )


def load_datasets(
    data_dir,
    img_size = 128,
    download = True,
):
    """
    Returns (train_set, val_set)
    """

    train_set = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=download,
        transform=train_transforms(img_size),
    )
    val_set = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=download,
        transform=val_transforms(img_size),
    )
    return train_set, val_set


def create_dataloaders(
    data_dir,
    batch_size,
    img_size = 128,
    num_workers = 0,
    pin_memory = None,
    download = True,
):
    """
    Returns (train_loader, val_loader, train_set, val_set)
    """
    train_set, val_set = load_datasets(
        data_dir,
        img_size=img_size,
        download=download,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, train_set, val_set