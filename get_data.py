from sklearn.datasets import fetch_openml
import numpy as np

# 下载 MNIST（第一次运行会从网上下载，需要等一会儿）
print("正在下载 MNIST 数据集（第一次较慢，请耐心等待）...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)

X = mnist.data      # 图片数据 (70000, 784)
y = mnist.target    # 标签 (70000,)

print("下载完成！")
print("X 的形状:", X.shape)
print("y 的形状:", y.shape)
print("标签范围:", np.unique(y))