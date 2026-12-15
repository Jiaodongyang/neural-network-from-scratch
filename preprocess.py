"""MNIST 数据下载与预处理。

运行本文件会把处理好的数据缓存到 data/mnist.npz；
训练脚本用 load_split() 读取，不必每次重新下载和重新打乱。

用法：
    python preprocess.py
"""
from pathlib import Path

import numpy as np
# 缓存文件位置（相对本文件，与当前工作目录无关）
DATA_PATH = Path(__file__).parent / "data" / "mnist.npz"


# ==================== 1. 下载 / 加载数据 ====================
def load_mnist():
    """下载（首次）或读取本地缓存的 MNIST，返回归一化后的 X 和整数标签 y。"""
    # 只在真正需要下载原始数据时才导入 sklearn。
    # 训练、推理和可视化读取 data/mnist.npz 时不再依赖 sklearn/pandas。
    from sklearn.datasets import fetch_openml

    print("正在加载 MNIST...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)

    X = mnist.data.astype(np.float32)   # 图片像素 (70000, 784)
    y = mnist.target.astype(int)        # 标签 (70000,)，转成整数

    # 归一化：像素 0~255 -> 0~1
    #   - 数值小，计算稳定，不会溢出
    #   - 梯度更新更均匀，训练更快更稳
    X = X / 255.0

    print("归一化完成！X 范围:", X.min(), "到", X.max())
    return X, y


# ==================== 2. one-hot 编码 ====================
def one_hot(y, num_classes=10):
    """
    把标签变成 one-hot 向量
    例如：标签5 → [0,0,0,0,0,1,0,0,0,0]
    为什么？输出层有10个神经元，每个代表一个数字的概率，
    标签也要变成10维向量才能和输出对齐计算损失。
    """
    m = y.shape[0]
    one_hot_matrix = np.zeros((m, num_classes), dtype=np.float32)
    one_hot_matrix[np.arange(m), y] = 1
    return one_hot_matrix


# ==================== 3. 打乱并切分 ====================
def make_split(seed=42, n_train=60000):
    """打乱并切分数据。

    返回 (训练集, 测试集)，每个是三元组 (X, Y, y)。

    固定 seed 保证每次切分完全一致 —— 否则两次训练的准确率差异
    分不清是模型改动带来的，还是数据顺序带来的。
    """
    X, y = load_mnist()
    Y = one_hot(y)

    # 打乱：防止同类数据扎堆，训练时梯度不稳定
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    X, Y, y = X[perm], Y[perm], y[perm]

    train = (X[:n_train], Y[:n_train], y[:n_train])
    test = (X[n_train:], Y[n_train:], y[n_train:])
    return train, test


# ==================== 4. 预处理并保存 ====================
def prepare(path=DATA_PATH, seed=42):
    """跑一遍完整预处理，并把结果写到磁盘。"""
    (Xtr, Ytr, ytr), (Xte, Yte, yte) = make_split(seed=seed)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, Xtr=Xtr, Ytr=Ytr, ytr=ytr,
                              Xte=Xte, Yte=Yte, yte=yte)

    print("\n========== 数据划分完成 ==========")
    print("X_train 形状:", Xtr.shape)   # (60000, 784)
    print("Y_train 形状:", Ytr.shape)   # (60000, 10)
    print("X_test  形状:", Xte.shape)   # (10000, 784)
    print("Y_test  形状:", Yte.shape)   # (10000, 10)
    print("已保存到:", path)


def load_split(path=DATA_PATH):
    """从缓存读取切分好的数据（训练脚本用这个）。"""
    d = np.load(path)
    return (d['Xtr'], d['Ytr'], d['ytr']), (d['Xte'], d['Yte'], d['yte'])


if __name__ == "__main__":
    prepare()
