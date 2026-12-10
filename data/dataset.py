import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10


DEFAULT_DATA_FRACTION = 1


class ImageSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        self.targets = np.asarray(dataset.targets)[indices]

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


def evaluation_transform(mean, std):
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

# если хотим взять часть датасета
def first_per_class(indices, labels, fraction):
    targets = np.asarray(labels)[indices]
    keep = np.zeros(len(indices), dtype=bool)
    for label in np.unique(targets):
        positions = np.flatnonzero(targets == label)
        count = int(len(positions) * fraction)
        keep[positions[:count]] = True
    return indices[keep]


def prepare_data(root="dataset", seed=24422442, train_size=None, data_fraction=1.0):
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

    test = CIFAR10(root, train=False)
    train_indices = first_per_class(train_indices, labels, data_fraction)
    val_indices = first_per_class(val_indices, labels, data_fraction)
    test_indices = first_per_class(np.arange(len(test)), test.targets, data_fraction)

    mean, std = channel_statistics(source.data, train_indices)
    normalize = transforms.Normalize(mean, std)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = evaluation_transform(mean, std)

    return {
        "train": ImageSubset(source, train_indices, train_transform),
        "val": ImageSubset(source, val_indices, eval_transform),
        "test": ImageSubset(test, test_indices, eval_transform),
        "classes": source.classes,
        "mean": mean,
        "std": std,
    }


def make_loaders(data, batch_size=128, seed=24422442):
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(data["train"], batch_size, shuffle=True, generator=generator),
        "val": DataLoader(data["val"], batch_size),
        "test": DataLoader(data["test"], batch_size),
    }
