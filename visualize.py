"""Visualize saved training history and predictions from a saved model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nn import forward
from preprocess import load_split


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "mnist.npz"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model.npz"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "training_history.npz"


def load_npz(path: Path, required_keys: tuple[str, ...], kind: str):
    try:
        with np.load(path) as data:
            missing = [key for key in required_keys if key not in data]
            if missing:
                raise SystemExit(f"{kind}缺少字段：{', '.join(missing)}")
            return {key: data[key].copy() for key in required_keys}
    except FileNotFoundError as exc:
        raise SystemExit(
            f"找不到{kind}：{path}\n请先运行：python train.py"
        ) from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"无法读取{kind}：{path}\n原因：{exc}\n"
            "请重新运行：python train.py"
        ) from exc


def load_test_data(path: Path):
    try:
        _, (X_test, _, y_test) = load_split(path)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"找不到数据缓存：{path}\n请先运行：python preprocess.py"
        ) from exc
    return np.asarray(X_test), np.asarray(y_test, dtype=np.int64).reshape(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制已保存的训练曲线和预测样本")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="图片输出目录",
    )
    parser.add_argument("--seed", type=int, default=42, help="预测样本随机种子")
    parser.add_argument("--no-show", action="store_true", help="只保存图片，不打开窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = load_npz(
        args.history,
        ("epochs", "train_loss", "test_loss", "test_accuracy"),
        "训练记录",
    )
    model = load_npz(args.model, ("W1", "b1", "W2", "b2"), "模型")
    X_test, y_test = load_test_data(args.data)

    epochs = history["epochs"]
    if not (
        len(epochs)
        == len(history["train_loss"])
        == len(history["test_loss"])
        == len(history["test_accuracy"])
    ):
        raise SystemExit("训练记录中的数组长度不一致，请重新运行：python train.py")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, history["train_loss"], "b-o", label="train")
    axes[0].plot(epochs, history["test_loss"], "r-o", label="test")
    axes[0].set_title("Cross-entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["test_accuracy"] * 100, "g-o")
    axes[1].axhline(y=95, color="r", linestyle="--", label="95% goal")
    axes[1].set_title("Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True)
    figure.tight_layout()
    curves_path = output_dir / "training_curves.png"
    figure.savefig(curves_path, dpi=150)

    rng = np.random.default_rng(args.seed)
    sample_count = min(9, X_test.shape[0])
    indices = rng.choice(X_test.shape[0], size=sample_count, replace=False)

    parameters = (model["W1"], model["b1"], model["W2"], model["b2"])
    prediction_figure, prediction_axes = plt.subplots(3, 3, figsize=(10, 10))
    prediction_axes = prediction_axes.reshape(-1)
    for axis in prediction_axes:
        axis.axis("off")

    for axis, index in zip(prediction_axes, indices):
        probabilities = forward(X_test[index : index + 1], *parameters)[3][0]
        predicted = int(np.argmax(probabilities))
        true_label = int(y_test[index])
        axis.imshow(X_test[index].reshape(28, 28), cmap="gray")
        axis.set_title(
            f"True: {true_label}  Pred: {predicted}",
            color="green" if predicted == true_label else "red",
            fontsize=12,
        )

    prediction_figure.suptitle("9 Random Test Samples", fontsize=16)
    prediction_figure.tight_layout()
    predictions_path = output_dir / "predictions.png"
    prediction_figure.savefig(predictions_path, dpi=150)

    if not args.no_show:
        plt.show()
    else:
        plt.close(figure)
        plt.close(prediction_figure)

    print(f"训练曲线已保存：{curves_path.resolve()}")
    print(f"预测样本图已保存：{predictions_path.resolve()}")


if __name__ == "__main__":
    main()
