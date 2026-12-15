from nn import init_params, forward, cross_entropy_loss, backward
import numpy as np

# 用很小的假数据（5个样本，方便算）
np.random.seed(42)   # 固定随机数，结果可复现
X = np.random.randn(5, 784)
y = np.array([3, 7, 1, 5, 9])

# one-hot 编码
Y = np.zeros((5, 10))
Y[np.arange(5), y] = 1

W1, b1, W2, b2 = init_params()

# 前向 + 反向
Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)
dW1, db1, dW2, db2 = backward(X, Y, Z1, A1, A2, W2)

# ============ 数值梯度检查 W2[0,0] ============
epsilon = 1e-5

# 1. 权重加一点点，算损失
W2_plus = W2.copy()
W2_plus[0, 0] += epsilon
loss_plus = cross_entropy_loss(Y, forward(X, W1, b1, W2_plus, b2)[3])

# 2. 权重减一点点，算损失
W2_minus = W2.copy()
W2_minus[0, 0] -= epsilon
loss_minus = cross_entropy_loss(Y, forward(X, W1, b1, W2_minus, b2)[3])

# 3. 数值梯度
numeric_grad = (loss_plus - loss_minus) / (2 * epsilon)

# 4. 和解析梯度对比
analytic_grad = dW2[0, 0]

print("数值梯度:", numeric_grad)
print("解析梯度:", analytic_grad)
print("差值:", abs(numeric_grad - analytic_grad))

if abs(numeric_grad - analytic_grad) < 1e-5:
    print("[PASS] 梯度检查通过！反向传播正确")
else:
    print("[FAIL] 梯度不对，检查backward")
