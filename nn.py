"""两层全连接神经网络的核心实现（纯 NumPy）。

网络结构：784 (输入) -> 128 (ReLU) -> 10 (Softmax)
本文件只放函数定义，不放演示代码；测试放在 test_*.py 中。
"""
import numpy as np


# ==================== 参数初始化 ====================
def init_params(input_size=784, hidden_size=128, output_size=10, rng=None):
    """
    初始化权重和偏置

    参数：
        rng: numpy 随机数生成器。传 None 时用固定种子新建，
             保证每次运行结果完全一致。

    返回：W1, b1, W2, b2
    """
    if rng is None:
        rng = np.random.default_rng(0)   # 固定种子 -> 结果可复现

    # He初始化：乘以 sqrt(2/n)，让训练更稳
    W1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(2.0 / input_size)
    b1 = np.zeros(hidden_size)

    W2 = rng.standard_normal((hidden_size, output_size)) * np.sqrt(2.0 / hidden_size)
    b2 = np.zeros(output_size)

    return W1, b1, W2, b2


# ==================== 激活函数 ====================
def relu(Z):
    """ReLU：负数变0，正数不变"""
    return np.maximum(0, Z)


def relu_derivative(Z):
    """ReLU的导数：x>0时为1，x<=0时为0"""
    return (Z > 0).astype(float)


def softmax(Z):
    """Softmax：把分数翻译成概率"""
    Z_stable = Z - np.max(Z, axis=1, keepdims=True)
    expZ = np.exp(Z_stable)
    return expZ / np.sum(expZ, axis=1, keepdims=True)


# ==================== 损失函数 ====================
def cross_entropy_loss(Y, A2, epsilon=1e-12):
    """交叉熵损失：衡量预测与真实的差距"""
    m = Y.shape[0]
    A2_clipped = np.clip(A2, epsilon, 1.0)
    loss = -np.sum(Y * np.log(A2_clipped)) / m
    return loss


# ==================== 前向传播 ====================
def forward(X, W1, b1, W2, b2):
    """
    前向传播：数据从输入层流向输出层
    参数：
        X:输入(m,784)
        W1,b1,W2,b2:网络参数
    返回：
        Z1,A1,Z2,A2(中间结果，反向传播用)
    """
    Z1 = X @ W1 + b1       # (m,784) @ (784,128) = (m,128)
    A1 = relu(Z1)          # ReLU激活 (m,128)
    Z2 = A1 @ W2 + b2      # (m,128) @ (128,10) = (m,10)
    A2 = softmax(Z2)       # softmax输出概率(m,10)
    return Z1, A1, Z2, A2

# ==================== 反向传播 ====================
def backward(X, Y, Z1, A1, A2, W2):
    """
    反向传播：计算每个参数的梯度
    参数：
        X: 输入 (m, 784)
        Y: 真实标签 one-hot (m, 10)
        Z1, A1, A2: 前向传播保存的中间结果
        W2: 第二层权重 (128, 10)
    返回：
        dW1, db1, dW2, db2
    """
    m = X.shape[0]  # 样本数

    dZ2 = A2 - Y  # ① 输出层误差 (m, 10)
    dW2 = A1.T @ dZ2 / m  # ② W2的梯度 (128, 10)
    db2 = np.sum(dZ2, axis=0) / m  # ③ b2的梯度 (10,)

    dA1 = dZ2 @ W2.T  # ④ 误差传回隐藏层 (m, 128)
    dZ1 = dA1 * relu_derivative(Z1)  # ⑤ 过ReLU导数 (m, 128)
    dW1 = X.T @ dZ1 / m  # ⑥ W1的梯度 (784, 128)
    db1 = np.sum(dZ1, axis=0) / m  # ⑦ b1的梯度 (128,)

    return dW1, db1, dW2, db2

