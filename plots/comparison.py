import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_comparison(history, labels, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, panels = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    metrics = [
        ("train_loss", "Ошибка на train", 1), ("val_loss", "Ошибка на validation", 1),
        ("train_accuracy", "Точность на train, %", 100),
        ("val_accuracy", "Точность на validation, %", 100),
    ]
    for panel, (metric, title, scale) in zip(panels.flat, metrics):
        for name, rows in history.items():
            panel.plot([int(row["epoch"]) for row in rows],
                       [float(row[metric]) * scale for row in rows], marker=".", label=labels[name])
        panel.set(title=title, xlabel="Эпоха")
        panel.xaxis.set_major_locator(MaxNLocator(integer=True))
        panel.grid(alpha=0.25)
    panels[0, 0].legend(fontsize=8)
    figure.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(figure)

    figure, panel = plt.subplots(figsize=(8, 4), layout="constrained")
    for name, rows in history.items():
        panel.plot([float(row["cumulative_train_seconds"]) / 60 for row in rows],
                   [float(row["val_accuracy"]) * 100 for row in rows], marker=".", label=labels[name])
    panel.set(xlabel="Накопленное время обучения, мин", ylabel="Точность на validation, %")
    panel.grid(alpha=0.25)
    panel.legend()
    figure.savefig(output_dir / "validation_time.png", dpi=150)
    plt.close(figure)
