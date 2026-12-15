"""Load the trained MNIST model and inspect nine random test digits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nn import forward
from preprocess import load_split


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "mnist.npz"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "model.npz"


def load_test_data(path: Path):
    try:
        _, test_split = load_split(path)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"找不到数据缓存：{path}\n请先运行：python preprocess.py"
        ) from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"无法读取数据缓存：{path}\n原因：{exc}\n"
            "请重新运行：python preprocess.py"
        ) from exc

    X_test, _, y_test = test_split
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test, dtype=np.int64).reshape(-1)
    if X_test.ndim != 2 or X_test.shape[0] != y_test.shape[0]:
        raise SystemExit("测试集缓存格式不正确，请重新运行：python preprocess.py")
    return X_test, y_test


def load_model(path: Path):
    try:
        with np.load(path) as model:
            parameters = (
                model["W1"],
                model["b1"],
                model["W2"],
                model["b2"],
            )
    except FileNotFoundError as exc:
        raise SystemExit(
            f"找不到模型：{path}\n请先运行：python train.py"
        ) from exc
    except (KeyError, OSError, ValueError) as exc:
        raise SystemExit(
            f"无法读取模型：{path}\n原因：{exc}\n"
            "请重新运行：python train.py"
        ) from exc
    return parameters


def validate_model(parameters, input_size: int) -> None:
    W1, b1, W2, b2 = parameters
    if W1.ndim != 2:
        raise SystemExit("模型 W1 应为二维数组，请重新运行：python train.py")
    hidden_size = W1.shape[1]
    expected = (
        (input_size, hidden_size),
        (hidden_size,),
        (hidden_size, 10),
        (10,),
    )
    actual = (W1.shape, b1.shape, W2.shape, b2.shape)
    if actual != expected:
        raise SystemExit(
            f"模型维度与数据不匹配：{actual}，期望：{expected}\n"
            "请重新运行：python train.py"
        )


def predict(X: np.ndarray, parameters) -> tuple[int, float]:
    probabilities = forward(X, *parameters)[3][0]
    predicted = int(np.argmax(probabilities))
    return predicted, float(probabilities[predicted])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="加载已训练模型进行 MNIST 识别")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="数据缓存路径")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="模型路径")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="不打开图像窗口，直接打印九张样本的预测结果",
    )
    return parser.parse_args()


def run_non_interactive(indices, X_test, y_test, parameters) -> None:
    print("编号  真实值  预测值  置信度  结果")
    for number, index in enumerate(indices, start=1):
        predicted, confidence = predict(X_test[index : index + 1], parameters)
        true_label = int(y_test[index])
        result = "正确" if predicted == true_label else "错误"
        print(
            f"{number:>4}  {true_label:>6}  {predicted:>6}  "
            f"{confidence * 100:>6.2f}%  {result}"
        )


def run_interactive(indices, X_test, y_test, parameters) -> None:
    import matplotlib.pyplot as plt

    while True:
        figure, axes = plt.subplots(3, 3, figsize=(9, 9))
        axes = axes.reshape(-1)

        for number, (axis, index) in enumerate(zip(axes, indices), start=1):
            axis.imshow(X_test[index].reshape(28, 28), cmap="gray")
            axis.set_title(str(number), fontsize=14)
            axis.axis("off")

        figure.suptitle("选择 1~9 中的一个数字", fontsize=16)
        figure.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)

        try:
            choice = input("输入编号 1~9（q 退出）：").strip().lower()
        finally:
            plt.close(figure)

        if choice == "q":
            print("已退出。")
            return
        if not choice.isdigit() or not 1 <= int(choice) <= 9:
            print("输入无效，请输入 1~9 或 q。")
            continue

        selected_index = indices[int(choice) - 1]
        predicted, confidence = predict(
            X_test[selected_index : selected_index + 1], parameters
        )
        true_label = int(y_test[selected_index])
        print(f"预测：{predicted}（置信度 {confidence * 100:.2f}%）")
        print(f"真实标签：{true_label}")
        print("结果：正确" if predicted == true_label else "结果：错误")


def main() -> None:
    args = parse_args()
    X_test, y_test = load_test_data(args.data)
    parameters = load_model(args.model)
    validate_model(parameters, X_test.shape[1])

    sample_count = min(9, X_test.shape[0])
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(X_test.shape[0], size=sample_count, replace=False)

    print(f"模型：{args.model.resolve()}")
    print(f"测试样本：{X_test.shape[0]} 张")
    if args.non_interactive:
        run_non_interactive(indices, X_test, y_test, parameters)
    else:
        run_interactive(indices, X_test, y_test, parameters)


if __name__ == "__main__":
    main()
