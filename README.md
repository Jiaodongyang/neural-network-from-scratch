# 神经网络从零实现（MNIST 手写数字识别）

本项目不依赖 PyTorch 或 TensorFlow，只用 NumPy 实现
`784 → 128 (ReLU) → 10 (Softmax)` 两层全连接网络，并完成 MNIST
数据预处理、训练、评估、模型保存、加载推理和结果可视化。

当前模型使用 `data/mnist.npz` 中固定的 60000/10000 划分重新训练，
训练参数为 `seed=42`、`epochs=20`、`batch_size=64`、`lr=0.1`。
最终训练损失为 **0.0207**，测试损失为 **0.0707**，测试准确率为
**97.69%**。实验日志中的 `97.55%` 是旧随机划分下的历史结果，不与当前
固定划分结果混用。

## 环境

- Python 3.10 或更高版本，64 位
- NumPy、scikit-learn、pandas、Matplotlib、pytest

安装依赖：

```bash
python -m pip install -r requirements.txt
```

先确认当前终端中的 Python 可直接运行：

```bash
python --version
python -c "import numpy, sklearn, matplotlib; print('dependencies ok')"
```

如果仓库内 `.venv` 提示基解释器不存在，应删除并基于当前可用的 Python
重新创建虚拟环境：

```powershell
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 运行顺序

```bash
# 1. 下载、归一化、打乱并缓存数据；已有 data/mnist.npz 时会重新生成
python preprocess.py

# 2. 训练并保存 model.npz 与 training_history.npz
python train.py

# 3. 章节测试与梯度检查
python test_ch5.py
python test_ch6.py
python check_ch7.py
python check_gradient.py

# 4. 加载已训练模型，可选一张测试图片查看预测和真实标签
python play.py

# 5. 读取已保存的历史和模型，绘制曲线及预测图
python visualize.py
```

`play.py` 和 `visualize.py` 都不会重新训练。它们默认从脚本所在目录读取
`data/mnist.npz`、`model.npz` 和 `training_history.npz`，因此在其他工作目录
启动也可以正常工作。

常用训练参数：

```bash
python train.py --epochs 5 --batch-size 64 --lr 0.1 --seed 42
```

用较小数据快速检查完整训练链路：

```bash
python train.py --epochs 1 --limit-train 512 --limit-test 128 \
  --model smoke_model.npz --history smoke_history.npz
```

无窗口检查模型推理：

```bash
python play.py --non-interactive
```

将可视化结果写到其他目录且不打开窗口：

```bash
python visualize.py --output-dir output --no-show
```

## 文件说明

| 文件 | 作用 |
|---|---|
| `nn.py` | 参数初始化、激活函数、交叉熵、前向和反向传播 |
| `preprocess.py` | MNIST 下载、归一化、one-hot、固定种子切分和缓存 |
| `train.py` | 从缓存训练、逐轮评估、原子保存模型与训练记录 |
| `play.py` | 加载模型，从测试集随机抽取 9 张图片进行交互识别 |
| `visualize.py` | 加载历史和模型，生成训练曲线与预测图 |
| `test_ch5.py` | ReLU、Softmax、交叉熵单元测试 |
| `test_ch6.py` | 参数初始化和前向传播单元测试 |
| `check_ch7.py` | 反向传播张量维度检查 |
| `check_gradient.py` | 用数值梯度核对解析梯度 |
| `get_data.py` | 单独下载并检查原始 MNIST 数据的辅助脚本 |
| `data/mnist.npz` | 预处理后的训练集和测试集缓存 |
| `model.npz` | 训练得到的 `W1/b1/W2/b2` |
| `training_history.npz` | 每轮的训练损失、测试损失和测试准确率 |
| `实验日志.md` | 开发过程与实验结果记录 |
| `learning-notes.md` | 学习过程中的问题与理解笔记 |
