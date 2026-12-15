"""Train the two-layer NumPy network on the cached MNIST split."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from nn import backward, cross_entropy_loss, forward, init_params
from preprocess import load_split


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "mnist.npz"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model.npz"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "training_history.npz"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的整数")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的浮点数")
    return number


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Write a complete .npz file before replacing the previous version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=".npz",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "wb") as file:
            np.savez_compressed(file, **arrays)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_cached_split(path: Path):
    try:
        return load_split(path)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"找不到数据缓存：{path}\n"
            "请先运行：python preprocess.py"
        ) from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"无法读取数据缓存：{path}\n"
            f"原因：{exc}\n"
            "请重新运行：python preprocess.py"
        ) from exc


def validate_split(split, name: str):
    X, Y, y = split
    X = np.asarray(X)
    Y = np.asarray(Y)
    y = np.asarray(y, dtype=np.int64).reshape(-1)

    if X.ndim != 2 or Y.ndim != 2:
        raise SystemExit(f"{name} 的 X/Y 维度不正确：X{X.shape}, Y{Y.shape}")
    if X.shape[0] != Y.shape[0] or X.shape[0] != y.shape[0]:
        raise SystemExit(
            f"{name} 的样本数不一致：X{X.shape[0]}, Y{Y.shape[0]}, y{y.shape[0]}"
        )
    if Y.shape[1] != 10:
        raise SystemExit(f"{name} 的 one-hot 标签应有 10 类，实际为 {Y.shape[1]}")
    if np.any(y < 0) or np.any(y > 9):
        raise SystemExit(f"{name} 的整数标签超出 0~9 范围")
    return X, Y, y


def evaluate(X: np.ndarray, Y: np.ndarray, y: np.ndarray, parameters, batch_size: int):
    W1, b1, W2, b2 = parameters
    loss_sum = 0.0
    correct = 0

    for start in range(0, X.shape[0], batch_size):
        stop = min(start + batch_size, X.shape[0])
        probabilities = forward(X[start:stop], W1, b1, W2, b2)[3]
        count = stop - start
        loss_sum += cross_entropy_loss(Y[start:stop], probabilities) * count
        correct += np.count_nonzero(
            np.argmax(probabilities, axis=1) == y[start:stop]
        )

    sample_count = X.shape[0]
    return loss_sum / sample_count, correct / sample_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 MNIST 两层 NumPy 神经网络")
    parser.add_argument("--epochs", type=positive_int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=positive_int, default=64, help="批大小")
    parser.add_argument("--lr", type=positive_float, default=0.1, help="学习率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="数据缓存路径")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="模型输出路径")
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help="训练记录输出路径",
    )
    parser.add_argument(
        "--limit-train",
        type=positive_int,
        help="只使用前 N 个训练样本，用于快速冒烟测试",
    )
    parser.add_argument(
        "--limit-test",
        type=positive_int,
        help="只使用前 N 个测试样本，用于快速冒烟测试",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    (X_train, Y_train, y_train), (X_test, Y_test, y_test) = load_cached_split(args.data)
    X_train, Y_train, y_train = validate_split(
        (X_train, Y_train, y_train), "训练集"
    )
    X_test, Y_test, y_test = validate_split((X_test, Y_test, y_test), "测试集")

    if args.limit_train is not None:
        X_train = X_train[: args.limit_train]
        Y_train = Y_train[: args.limit_train]
        y_train = y_train[: args.limit_train]
    if args.limit_test is not None:
        X_test = X_test[: args.limit_test]
        Y_test = Y_test[: args.limit_test]
        y_test = y_test[: args.limit_test]

    if X_train.shape[1] != X_test.shape[1]:
        raise SystemExit(
            f"训练集和测试集的特征数不一致：{X_train.shape[1]} != {X_test.shape[1]}"
        )

    rng = np.random.default_rng(args.seed)
    W1, b1, W2, b2 = init_params(input_size=X_train.shape[1], rng=rng)

    epoch_history = np.empty(args.epochs, dtype=np.int32)
    train_loss_history = np.empty(args.epochs, dtype=np.float64)
    test_loss_history = np.empty(args.epochs, dtype=np.float64)
    test_accuracy_history = np.empty(args.epochs, dtype=np.float64)

    print(f"训练集：{X_train.shape}，测试集：{X_test.shape}")
    print(
        f"超参数：epochs={args.epochs}, batch_size={args.batch_size}, "
        f"lr={args.lr}, seed={args.seed}"
    )

    for epoch in range(args.epochs):
        order = rng.permutation(X_train.shape[0])

        for start in range(0, X_train.shape[0], args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            X_batch = X_train[batch_indices]
            Y_batch = Y_train[batch_indices]

            Z1, A1, _, A2 = forward(X_batch, W1, b1, W2, b2)
            dW1, db1, dW2, db2 = backward(
                X_batch, Y_batch, Z1, A1, A2, W2
            )

            W1 -= args.lr * dW1
            b1 -= args.lr * db1
            W2 -= args.lr * dW2
            b2 -= args.lr * db2

        parameters = (W1, b1, W2, b2)
        train_loss, _ = evaluate(
            X_train, Y_train, y_train, parameters, args.batch_size
        )
        test_loss, test_accuracy = evaluate(
            X_test, Y_test, y_test, parameters, args.batch_size
        )

        epoch_history[epoch] = epoch + 1
        train_loss_history[epoch] = train_loss
        test_loss_history[epoch] = test_loss
        test_accuracy_history[epoch] = test_accuracy

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs:02d} | "
            f"train loss {train_loss:.4f} | "
            f"test loss {test_loss:.4f} | "
            f"test acc {test_accuracy * 100:.2f}%"
        )

    save_npz_atomic(
        Path(args.model),
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
    )
    save_npz_atomic(
        Path(args.history),
        epochs=epoch_history,
        train_loss=train_loss_history,
        test_loss=test_loss_history,
        test_accuracy=test_accuracy_history,
    )

    print(f"模型已保存：{Path(args.model).resolve()}")
    print(f"训练记录已保存：{Path(args.history).resolve()}")


if __name__ == "__main__":
    main()
