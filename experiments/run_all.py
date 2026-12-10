import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from algorithms.cnn import PlainCNN, ResidualCNN
from algorithms.training import run_epoch
from algorithms.vit import VisionTransformer
from data.dataset import DEFAULT_DATA_FRACTION, make_loaders, prepare_data


DEFAULT_RUN_DIR = Path("results/subset")
MODEL_LABELS = {
    "vit": "Базовый ViT",
    "conv_vit": "ViT со свёртками",
    "plain_cnn": "Обычная CNN",
    "residual_cnn": "Остаточная CNN",
}
HISTORY_FIELDS = (
    "model", "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    "train_seconds", "cumulative_train_seconds",
)


def make_model(name):
    if name in ("vit", "conv_vit"):
        return VisionTransformer(conv_stem=name == "conv_vit")
    return {"plain_cnn": PlainCNN, "residual_cnn": ResidualCNN}[name]()


def train_models(data, config, run_dir):
    device = torch.device(config["device"])
    criterion = nn.CrossEntropyLoss()
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()

        for name in MODEL_LABELS:
            torch.manual_seed(config["seed"])
            model = make_model(name).to(device, memory_format=torch.channels_last)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
            )
            # Порядок батчей и случайные аугментации стартуют одинаково у всех моделей.
            torch.manual_seed(config["seed"])
            loaders = make_loaders(data, config["batch_size"], config["seed"])
            train_loader = loaders["train"]
            batches_per_epoch = len(train_loader)
            total_batches = batches_per_epoch * config["epochs"]
            label = MODEL_LABELS[name]
            print(f"{label} | обучение 0% | 0/{total_batches} батчей", flush=True)
            best_accuracy = -1
            cumulative = 0

            for epoch in range(1, config["epochs"] + 1):
                start = perf_counter()
                progress = (label, (epoch - 1) * batches_per_epoch, total_batches)
                train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer, progress)
                train_seconds = perf_counter() - start
                cumulative += train_seconds

                val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device)
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    torch.save(model.state_dict(), run_dir / "best" / f"{name}.pt")

                writer.writerow(dict(
                    model=name, epoch=epoch, train_loss=train_loss, train_accuracy=train_accuracy,
                    val_loss=val_loss, val_accuracy=val_accuracy, train_seconds=train_seconds,
                    cumulative_train_seconds=cumulative,
                ))
                file.flush()
                print(f"{label} | эпоха {epoch}/{config['epochs']} | val accuracy {val_accuracy:.2%} | {train_seconds:.1f} с", flush=True)


def run_experiment(data, seed, batch_size, data_fraction, epochs=6, threads=4, run_dir=DEFAULT_RUN_DIR):
    torch.set_num_threads(threads)
    config = dict(
        seed=seed, epochs=epochs, batch_size=batch_size, threads=threads,
        data_fraction=data_fraction, train_size=len(data["train"]),
        val_size=len(data["val"]), test_size=len(data["test"]),
        device="cpu", image_size=32, memory_format="channels_last",
        optimizer="AdamW", learning_rate=3e-4, weight_decay=0.01,
        mean=data["mean"], std=data["std"],
    )
    (run_dir / "best").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    np.savez(run_dir / "split.npz", train=data["train"].indices,
             val=data["val"].indices, test=data["test"].indices)
    train_models(data, config, run_dir)
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR, type=Path)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--data-fraction", default=DEFAULT_DATA_FRACTION, type=float)
    size.add_argument("--train-size", type=int)
    parser.add_argument("--epochs", default=6, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--seed", default=24422442, type=int)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()

    fraction = 1.0 if args.train_size is not None else args.data_fraction
    data = prepare_data(seed=args.seed, train_size=args.train_size, data_fraction=fraction)
    run_experiment(data, args.seed, args.batch_size, fraction, args.epochs, args.threads, args.run_dir)


if __name__ == "__main__":
    main()
