"""第六章测试：参数初始化与前向传播。

推荐用 pytest 运行：
    python -m pytest test_ch6.py -v

没装 pytest 时，直接运行本文件也会把每个测试跑一遍：
    python test_ch6.py
"""
import numpy as np

from nn import init_params, forward


def test_init_params_shapes():
    W1, b1, W2, b2 = init_params()
    assert W1.shape == (784, 128)
    assert b1.shape == (128,)
    assert W2.shape == (128, 10)
    assert b2.shape == (10,)


def test_init_params_is_reproducible():
    """同样的种子 -> 同样的权重。这是实验结果可复现的前提。"""
    W1a, _, _, _ = init_params(rng=np.random.default_rng(42))
    W1b, _, _, _ = init_params(rng=np.random.default_rng(42))
    assert np.array_equal(W1a, W1b)


def test_init_params_is_finite():
    for p in init_params():
        assert np.all(np.isfinite(p))


def test_forward_shapes():
    W1, b1, W2, b2 = init_params()
    X = np.random.default_rng(0).standard_normal((3, 784))   # 假装有 3 张图片
    Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)
    assert Z1.shape == (3, 128)
    assert A1.shape == (3, 128)
    assert Z2.shape == (3, 10)
    assert A2.shape == (3, 10)


def test_forward_output_is_probability_distribution():
    W1, b1, W2, b2 = init_params()
    X = np.random.default_rng(0).standard_normal((3, 784))
    _, _, _, A2 = forward(X, W1, b1, W2, b2)
    assert np.allclose(A2.sum(axis=1), 1.0)   # 每行概率和为 1
    assert np.all(A2 >= 0)


def test_forward_relu_output_non_negative():
    W1, b1, W2, b2 = init_params()
    X = np.random.default_rng(0).standard_normal((3, 784))
    _, A1, _, _ = forward(X, W1, b1, W2, b2)
    assert np.all(A1 >= 0)                    # ReLU 的输出不可能为负


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"\n{len(tests)} 个测试全部通过")
