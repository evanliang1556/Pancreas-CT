"""Train and evaluate the 3D classifier on two cohorts of volumes."""

import argparse
from pathlib import Path

from .data import CLASS_NAMES, load_dataset
from .model import build_model


def plot_history(history):
    import matplotlib.pyplot as plt

    for metric in ("accuracy", "loss"):
        _, axes = plt.subplots()
        axes.plot(history.history[metric], label="Training")
        axes.plot(history.history[f"val_{metric}"], label="Validation")
        axes.set(title=f"Model {metric}", xlabel="Epoch", ylabel=metric)
        axes.legend()
    plt.show()


def train(cancer_dir, control_dir, *, epochs, batch_size, show_plots):
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from tensorflow import keras

    volumes, labels = load_dataset(cancer_dir, control_dir)
    train_data, test_data, train_labels, test_labels = train_test_split(
        volumes, labels, test_size=0.3, random_state=42
    )
    model = build_model()
    history = model.fit(
        train_data,
        train_labels,
        validation_split=0.3,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
    )

    class_ids = list(range(len(CLASS_NAMES)))
    actual = np.argmax(test_labels, axis=1)
    predicted = np.argmax(model.predict(test_data, batch_size=batch_size), axis=1)
    print(classification_report(
        actual, predicted, labels=class_ids, target_names=CLASS_NAMES, zero_division=0
    ))
    print("Confusion matrix (normalized by predicted class):")
    print(confusion_matrix(actual, predicted, labels=class_ids, normalize="pred"))

    if show_plots:
        plot_history(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cancer-dir", type=Path, required=True)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    train(
        args.cancer_dir,
        args.control_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        show_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
