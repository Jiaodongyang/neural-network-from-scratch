from nn import init_params, forward, backward
import numpy as np

# 用假数据测试（3个样本）
X = np.random.randn(3, 784)
Y = np.array([[0,0,0,0,0,1,0,0,0,0],   # 真实标签5
              [0,0,1,0,0,0,0,0,0,0],   # 真实标签2
              [0,0,0,0,0,0,0,1,0,0]])  # 真实标签7

W1, b1, W2, b2 = init_params()

# 前向传播
Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)

# 反向传播
dW1, db1, dW2, db2 = backward(X, Y, Z1, A1, A2, W2)

print("dW1形状:", dW1.shape, " 应该=(784, 128)")
print("db1形状:", db1.shape, " 应该=(128,)")
print("dW2形状:", dW2.shape, " 应该=(128, 10)")
print("db2形状:", db2.shape, " 应该=(10,)")