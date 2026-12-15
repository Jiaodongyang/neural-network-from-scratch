# 神经网络从零实现（纯 NumPy · MNIST）

> 不用 PyTorch / TensorFlow，只用 NumPy 从零写出一个 `784 → 128 (ReLU) → 10 (Softmax)` 的全连接网络：
> He 初始化、前向传播、反向传播、交叉熵损失、小批量梯度下降，全部自己实现。
> 训练 20 个 epoch，测试集准确率 **97.69%**（把学习率调到 0.5 可达 98.23%），核心网络 `nn.py` 只有 100 行。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NumPy only](https://img.shields.io/badge/NumPy-only-013243)
![License](https://img.shields.io/badge/license-MIT-green)

![训练曲线](training_curves.png)

![预测结果](predictions.png)

## 这个项目有什么

- **纯 NumPy 手写**：不依赖任何自动微分框架，`forward` / `backward` 的每一步都是自己写的矩阵运算
- **配套推导笔记**：`learning-notes.md` 记录了每一步梯度是怎么推出来的，以及踩过的坑
- **数值梯度校验**：`check_gradient.py` 用有限差分核对解析梯度，验证反向传播没写错
- **单元测试**：ReLU、Softmax、交叉熵、参数初始化、前向传播、反向传播维度都有测试
- **完全可复现**：数据划分、参数初始化、每轮打乱共用 `seed=42`
- **全流程脚本**：下载预处理 → 训练 → 保存/加载 → 可视化，一条命令一步

## 结果

| 指标 | 数值 |
|---|---|
| 测试集准确率 | **97.69%** |
| 最终训练损失 | 0.0207 |
| 最终测试损失 | 0.0707 |
| 网络结构 | 784 → 128 (ReLU) → 10 (Softmax) |
| 参数量 | 101,770 |
| 训练配置 | epochs=20, batch_size=64, lr=0.1, 小批量 SGD, seed=42 |
| 数据划分 | 60000 训练 / 10000 测试（固定 seed=42） |

## 对照实验
固定 `seed=42`，每次只改一个参数，其余与默认配置（20 epoch、batch 64、lr 0.1）相同：

| 配置 | 测试准确率 | 现象 |
|---|---|---|
| **默认（基线）** | **97.69%** | — |
| `--lr 0.01` | 94.87% | 步子太小：20 轮后训练损失还在下降（0.156），明显没收敛完 |
| `--lr 0.5` | **98.23%** | 全程最好：第 4 轮就到 97.6%，训练损失降到 0.0011（略微过拟合） |
| `--batch-size 256` | 96.83% | 每轮参数更新次数只有原来的 1/4，训练明显变慢 |
| `--epochs 5` | 96.43% | 只训练 5 轮，还没收敛 |

结论：**对这个小网络来说，学习率是最敏感的超参数**——从 0.1 调到 0.5 直接把准确率从 97.69% 抬到 98.23%，而调小到 0.01 则 20 轮都追不上。

复现任意一行：

```bash
python train.py --lr 0.5 --model exp/lr05.npz --history exp/lr05_hist.npz
```

## 它是怎么工作的

**前向传播**

```text
输入 X            (batch, 784)
  ↓  W1 (784×128) + b1
Z1 = X·W1 + b1    (batch, 128)
  ↓  ReLU
A1 = relu(Z1)     (batch, 128)
  ↓  W2 (128×10) + b2
Z2 = A1·W2 + b2   (batch, 10)
  ↓  Softmax
A2 = softmax(Z2)  (batch, 10)   → 10 个数字各自的概率
```

**反向传播**

```text
dZ2 = A2 − Y                  输出层误差
dW2 = A1ᵀ·dZ2 / m
db2 = mean(dZ2, axis=0)
dA1 = dZ2·W2ᵀ
dZ1 = dA1 ⊙ relu'(Z1)
dW1 = Xᵀ·dZ1 / m
db1 = mean(dZ1, axis=0)
```

**参数更新**（普通小批量 SGD）

```text
W ← W − lr · dW
b ← b − lr · db
```

**初始化**：He 初始化 `W ~ N(0, 2/n)`，偏置初始化为 0。

更细的推导过程、每个公式为什么长这样，见 [`learning-notes.md`](learning-notes.md)；开发过程中的实验记录见 [`实验日志.md`](实验日志.md)。

## 快速开始

环境要求：Python 3.10 或更高版本（64 位）

```bash
python -m pip install -r requirements.txt
```

```bash
# 1. 下载 MNIST，归一化、one-hot、按固定种子切分，缓存到 data/mnist.npz
python preprocess.py

# 2. 训练 20 轮，保存 model.npz 与 training_history.npz
python train.py

# 3. 单元测试与梯度检查
python test_ch5.py
python test_ch6.py
python check_ch7.py
python check_gradient.py

# 4. 读取保存的历史，画训练曲线和预测图
python visualize.py
```

常用参数：

```bash
# 自定义超参数
python train.py --epochs 5 --batch-size 64 --lr 0.1 --seed 42

# 用小数据快速走通整条链路
python train.py --epochs 1 --limit-train 512 --limit-test 128 \
    --model smoke_model.npz --history smoke_history.npz

# 把图写到别的目录且不打开窗口
python visualize.py --output-dir output --no-show
```

`visualize.py` 不会重新训练，默认从脚本所在目录读取 `data/mnist.npz`、`model.npz` 和 `training_history.npz`，所以从任何工作目录启动都可以。

## 文件说明

| 文件                   | 作用                                                              |
|------------------------|-------------------------------------------------------------------|
| `nn.py`                | 参数初始化、激活函数、交叉熵、前向与反向传播（核心，100 行）      |
| `preprocess.py`        | MNIST 下载、归一化、one-hot、固定种子切分和缓存                   |
| `train.py`             | 从缓存训练、逐轮评估、原子保存模型与训练记录                      |
| `visualize.py`         | 加载历史和模型，生成训练曲线与预测图                              |
| `test_ch5.py`          | ReLU、Softmax、交叉熵单元测试                                     |
| `test_ch6.py`          | 参数初始化与前向传播单元测试                                      |
| `check_ch7.py`         | 反向传播张量维度检查                                              |
| `check_gradient.py`    | 用数值梯度核对解析梯度                                            |
| `get_data.py`          | 单独下载并检查原始 MNIST 的辅助脚本                               |
| `data/mnist.npz`       | 预处理后的训练集与测试集缓存（不入库，运行 `preprocess.py` 生成） |
| `model.npz`            | 训练得到的 `W1 / b1 / W2 / b2`                                    |
| `training_history.npz` | 每轮训练损失、测试损失、测试准确率                                |
| `learning-notes.md`    | 学习笔记：推导过程、疑问与理解                                    |
| `实验日志.md`          | 开发过程与实验结果记录                                            |

## 关于依赖

| 依赖 | 用途 |
|---|---|
| `numpy` | **唯一的计算依赖**，网络实现只用到它 |
| `scikit-learn` | 只在 `preprocess.py` 里用 `fetch_openml` 下载 MNIST，不参与网络实现 |
| `pandas` | `fetch_openml` 的内部依赖，不直接使用 |
| `matplotlib` | 只用于 `visualize.py` 画图 |
| `pytest` | 跑单元测试 |

训练、推理和可视化读取 `data/mnist.npz` 时不再需要 scikit-learn / pandas。

## Windows 提示

如果仓库里的 `.venv` 提示「基解释器不存在」，删掉重建即可：

```powershell
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 可以继续做的事

- [ ] 加动量 / Adam，对比收敛速度
- [ ] 加深网络（两个隐藏层），看准确率还能提多少
- [ ] 加 dropout、L2 正则，观察过拟合
- [ ] 换成卷积网络 CNN
- [ ] 把 `nn.py` 改成支持任意层数的类，写一个 mini autograd

## License

[MIT](LICENSE) © 2026 Jiaodongyang