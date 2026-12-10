import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from data.dataset import evaluation_transform
from experiments.run_all import DEFAULT_RUN_DIR, MODEL_LABELS, make_model
from plots.comparison import plot_comparison


def test_metrics(model, loader, device):
    labels = []
    predictions = []
    model.eval()
    with torch.inference_mode():
        for images, target in loader:
            images = images.to(device, memory_format=torch.channels_last)
            predictions.extend(model(images).argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
    return accuracy_score(labels, predictions), f1_score(
        labels, predictions, labels=range(10), average="macro", zero_division=0,
    )


def evaluate_experiment(run_dir=DEFAULT_RUN_DIR, full_test=False):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    device = torch.device("cpu")
    test = CIFAR10("dataset", train=False, transform=evaluation_transform(config["mean"], config["std"]))
    if not full_test:
        with np.load(run_dir / "split.npz") as split:
            indices = split["test"] if "test" in split else range(config["test_size"])
        test = Subset(test, indices)
    loader = DataLoader(test, config["batch_size"])

    history = {name: [] for name in MODEL_LABELS}
    with (run_dir / "history.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            history[row["model"]].append(row)

    summary = []
    for name in MODEL_LABELS:
        model = make_model(name).to(device, memory_format=torch.channels_last)
        model.load_state_dict(torch.load(run_dir / "best" / f"{name}.pt", map_location=device, weights_only=True))
        accuracy, macro_f1 = test_metrics(model, loader, device)
        # max сохраняет первую эпоху, если несколько дали одинаковую точность.
        best = max(history[name], key=lambda row: float(row["val_accuracy"]))
        summary.append(dict(
            model=name, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            best_epoch=int(best["epoch"]), val_accuracy=float(best["val_accuracy"]),
            test_accuracy=accuracy, test_macro_f1=macro_f1,
            train_seconds=float(history[name][-1]["cumulative_train_seconds"]),
        ))

    filename = "summary_full_test.csv" if full_test else "summary.csv"
    with (run_dir / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    plot_comparison(history, MODEL_LABELS, Path("images") / run_dir.name)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR, type=Path)
    parser.add_argument("--full-test", action="store_true", help="Оценить весь официальный test CIFAR-10")
    args = parser.parse_args()
    evaluate_experiment(args.run_dir, args.full_test)


if __name__ == "__main__":
    main()
