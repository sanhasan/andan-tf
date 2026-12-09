import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10


class ImageSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), label


def channel_statistics(images, indices):
    channel_sum = np.zeros(3)
    channel_square_sum = np.zeros(3)

    for start in range(0, len(indices), 512):
        pixels = images[indices[start:start + 512]].astype(np.float64) / 255
        channel_sum += pixels.sum(axis=(0, 1, 2))
        channel_square_sum += (pixels ** 2).sum(axis=(0, 1, 2))

    pixel_count = len(indices) * images.shape[1] * images.shape[2]
    mean = channel_sum / pixel_count
    std = np.sqrt(channel_square_sum / pixel_count - mean ** 2)
    return mean.tolist(), std.tolist()


def prepare_data(root="dataset", seed=42, train_size=None):
    source = CIFAR10(root, train=True, download=True)
    labels = np.array(source.targets)
    train_indices, val_indices = train_test_split(
        np.arange(len(source)), test_size=5000, random_state=seed, stratify=labels,
    )

    if train_size is not None and train_size < len(train_indices):
        train_indices, _ = train_test_split(
            train_indices, train_size=train_size, random_state=seed,
            stratify=labels[train_indices],
        )

    mean, std = channel_statistics(source.data, train_indices)
    normalize = transforms.Normalize(mean, std)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    return {
        "train": ImageSubset(source, train_indices, train_transform),
        "val": ImageSubset(source, val_indices, eval_transform),
        "test": CIFAR10(root, train=False, transform=eval_transform),
        "classes": source.classes,
        "mean": mean,
        "std": std,
    }


def make_loaders(data, batch_size=128, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(data["train"], batch_size, shuffle=True, generator=generator),
        "val": DataLoader(data["val"], batch_size),
        "test": DataLoader(data["test"], batch_size),
    }
