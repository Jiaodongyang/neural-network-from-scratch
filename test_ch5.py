"""第五章测试：激活函数与损失函数。

推荐用 pytest 运行：
    python -m pytest test_ch5.py -v

没装 pytest 时，直接运行本文件也会把每个测试跑一遍：
    python test_ch5.py
"""
import numpy as np

from nn import relu, relu_derivative, softmax, cross_entropy_loss


# ==================== ReLU ====================
def test_relu_basic():
    assert relu(-3.0) == 0.0
    assert relu(5.0) == 5.0
    assert np.allclose(relu(np.array([-1.0, 0.0, 2.0])), [0.0, 0.0, 2.0])


def test_relu_derivative():
    Z = np.array([[-1.0, 0.0, 2.0]])
    assert np.allclose(relu_derivative(Z), [[0.0, 0.0, 1.0]])


# ==================== Softmax ====================
def test_softmax_sums_to_one():
    Z2 = np.array([[2.0, 1.0, 0.1, 0.5, 8.0, 0.3, 0.2, 1.5, 0.7, 0.9],
                   [0.5, 0.2, 9.0, 0.1, 0.4, 0.6, 0.3, 0.8, 1.0, 0.2],
                   [0.1, 0.3, 0.2, 0.5, 0.4, 0.9, 8.5, 0.2, 0.1, 0.7]])
    A2 = softmax(Z2)
    assert np.allclose(A2.sum(axis=1), 1.0)                   # 每行概率和为 1
    assert np.all(A2 > 0)                                     # 概率恒大于 0
    assert np.array_equal(np.argmax(A2, axis=1), [4, 2, 6])   # 最大值位置正确


def test_softmax_does_not_overflow():
    """关键测试：验证"减最大值"那一行确实在防溢出。

    如果去掉它，np.exp(1000) 会变成 inf，inf / inf 得到 nan。
    """
    A2 = softmax(np.array([[1000.0, 1000.0]]))
    assert np.all(np.isfinite(A2))
    assert np.allclose(A2, [[0.5, 0.5]])   # 两个分数相同 -> 各占一半


# ==================== 交叉熵 ====================
def test_cross_entropy_perfect_prediction():
    Y = np.array([[0, 0, 1]])
    A2 = np.array([[0.0, 0.0, 1.0]])       # 预测完全正确
    assert cross_entropy_loss(Y, A2) < 1e-9


def test_cross_entropy_larger_when_wrong():
    Y = np.array([[0, 0, 1]])
    good = cross_entropy_loss(Y, np.array([[0.05, 0.05, 0.90]]))
    bad = cross_entropy_loss(Y, np.array([[0.45, 0.45, 0.10]]))
    assert good > 0
    assert bad > good                      # 预测越错，损失越大


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"\n{len(tests)} 个测试全部通过")
