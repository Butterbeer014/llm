# 任务 03：PyTorch 张量、模块与训练/推理模式

## 1. 任务目标

- 这次学习结束后，你应该能解释 `Tensor` 的 `shape`、`dtype`、`device` 分别在描述什么，以及它们为什么重要。
- 你应该能看懂 `nn.Module` 是怎样组织参数和前向计算的。
- 你应该能明确区分 `model.train()`、`model.eval()`、`torch.no_grad()`、`torch.inference_mode()` 各自解决什么问题。
- 你应该能理解 `Dataset` / `DataLoader` 为什么存在，以及它们在训练流程中的位置。

## 2. 你要先回答的问题

- 这个任务在整个学习路线里解决什么问题？
  - 它解决“已经看懂最小训练闭环，但还不熟悉 PyTorch 基础对象和运行模式”的问题。
- 它和上一个任务、下一个任务怎么衔接？
  - 上一个任务 02 讲的是 `forward/loss/backward/optimizer` 构成的最小训练闭环。
  - 这个任务 03 讲的是：训练闭环里的输入、模型、模式切换、数据喂入，在 PyTorch 里分别由什么对象承担。
  - 下一个任务会自然进入更贴近 LLM 的内容，比如 Transformer、token、推理流程，或者 profiler/serving 视角。

## 3. 必须掌握的知识点

这一节不能只写“要记住什么”，还必须写清楚“为什么这么说”。

### 3.1 核心概念与理论支撑

#### 知识点 1：`Tensor` 的 `shape`、`dtype`、`device` 决定了“这个数据怎么被算”

- 结论：
  - `shape` 描述张量的维度结构。
  - `dtype` 描述张量的数据类型，比如 `float32`、`float16`、`int64`。
  - `device` 描述张量所在设备，比如 `cpu` 或 `cuda:0`。
- 理论依据：
  - 神经网络计算本质上是对多维数组做数值运算。
  - 维度不对，算子无法正确对齐；类型不对，结果或性能会出问题；设备不一致，计算无法直接执行。
- 材料支撑：
  - 基础真理/标准定义：张量是多维数组。
  - 官方文档约定：PyTorch Tensor 以 `shape`、`dtype`、`device` 作为核心属性。
- 学习要求：
  - 你必须能看到一个张量后，先检查它的 `shape/dtype/device`。
  - 你必须知道很多训练报错，本质上就是这三个属性不匹配。

#### 知识点 2：`nn.Module` 是模型结构和参数的容器

- 结论：
  - `nn.Module` 用来组织子层、参数和 `forward()` 逻辑。
  - 只要参数被正确注册到 `Module` 中，优化器就能通过 `model.parameters()` 找到它们。
- 理论依据：
  - 训练不仅要“算输出”，还要统一管理参数、模式切换、保存加载。
  - 如果模型没有明确对象边界，训练代码和参数管理会迅速失控。
- 材料支撑：
  - 官方文档约定：PyTorch 使用 `nn.Module` 作为神经网络模块的基类。
- 学习要求：
  - 你必须能解释 `__init__()` 里定义层，`forward()` 里定义计算 这套分工。
  - 你必须知道不是普通 Python 变量都会自动成为可训练参数。

#### 知识点 3：`model.train()` 和 `model.eval()` 切换的是模块行为，不是“是否训练”

- 结论：
  - `model.train()` 会把模块切到训练模式。
  - `model.eval()` 会把模块切到评估/推理模式。
  - 这主要影响 Dropout、BatchNorm 这类行为依赖模式的层。
- 理论依据：
  - 有些层在训练和推理阶段的计算逻辑不一样。
  - 因此模型需要一个全局模式开关，让这些层按正确规则运行。
- 材料支撑：
  - 官方文档约定：`Module.train()` / `Module.eval()` 会递归影响子模块的 `training` 状态。
- 学习要求：
  - 你必须知道 `eval()` 不会自动关闭梯度。
  - 你必须知道“模式切换”和“是否求梯度”是两件事。

#### 知识点 4：`torch.no_grad()` / `torch.inference_mode()` 解决的是“不要追踪梯度”

- 结论：
  - `torch.no_grad()` 会临时关闭 autograd 的梯度追踪。
  - `torch.inference_mode()` 也是面向推理的关闭梯度机制，约束更强，通常也更省开销。
- 理论依据：
  - 推理阶段通常只做前向计算，不需要为反向传播保留计算图。
  - 关闭梯度追踪可以减少内存占用和额外开销。
- 材料支撑：
  - 官方文档约定：PyTorch 提供 `no_grad` 和 `inference_mode` 用于推理场景。
  - 深度学习工程共识：推理通常关闭梯度追踪。
- 学习要求：
  - 你必须能解释为什么常见推理代码会写成 `model.eval()` 加 `torch.no_grad()`。
  - 你必须知道这两个动作分别解决不同问题。

#### 知识点 5：`Dataset` / `DataLoader` 解决的是“数据怎么稳定地喂给训练循环”

- 结论：
  - `Dataset` 定义“单个样本怎么取”。
  - `DataLoader` 定义“样本怎么组成 batch、怎么迭代、是否打乱顺序”。
- 理论依据：
  - 训练循环不应该手写所有样本读取、分批、shuffle 逻辑。
  - 数据输入链路标准化后，模型代码和数据代码才能解耦。
- 材料支撑：
  - 官方文档约定：PyTorch 使用 `Dataset` 和 `DataLoader` 组织数据输入。
- 学习要求：
  - 你必须知道 `DataLoader` 输出的通常是一个 batch，而不是单样本。
  - 你必须能把它放回训练 loop 中理解：每次循环消费的是一批数据。

### 3.2 哪些内容属于“默认正确的基础真理”

- 张量是多维数组，`shape` 描述维度结构：基础真理/标准定义
- 数据类型会影响数值表示范围、精度和性能：基础真理/标准定义
- 设备不一致会阻止直接计算：官方文档约定 + 深度学习工程共识
- `nn.Module` 负责组织层和参数：官方文档约定
- `train()` / `eval()` 会影响特定模块行为：官方文档约定
- 推理通常关闭梯度追踪：官方文档约定 + 深度学习工程共识
- `Dataset` / `DataLoader` 负责样本访问与批处理：官方文档约定

### 3.3 你必须能自己讲清楚的话

```text
PyTorch 训练代码里，Tensor 负责承载数据，nn.Module 负责承载模型和参数，Dataset/DataLoader 负责把样本按 batch 喂进训练循环。train/eval 决定某些层按训练还是推理规则运行，而 no_grad/inference_mode 决定要不要追踪梯度，这两组开关不是一回事。
```

### 3.4 常见误区

- 误区 1：`model.eval()` 就等于关闭梯度
  - 不对。`eval()` 只切换模块行为，不负责关闭 autograd。
- 误区 2：`torch.no_grad()` 就等于进入推理模式
  - 不对。它只关闭梯度追踪，不会替你切换 Dropout/BatchNorm 的行为。
- 误区 3：张量能打印出来就说明没问题
  - 不对。很多错误来自 `shape`、`dtype`、`device` 不匹配。
- 误区 4：`DataLoader` 只是“语法糖”
  - 不对。它是训练输入链路的标准部件，后续 batch、shuffle、并行加载都靠它。

## 4. 推荐材料

### 4.1 必读

- PyTorch: Tensors
  - https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- PyTorch: Build the Neural Network
  - https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
- PyTorch: Datasets & DataLoaders
  - https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html

### 4.2 选读

- PyTorch: Saving and Loading Models
  - https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
- `torch.inference_mode` API
  - https://docs.pytorch.org/docs/stable/generated/torch.inference_mode.html

### 4.3 阅读要求

- `Tensors`：重点看 `shape/dtype/device` 和常见创建方式。
- `Build the Neural Network`：重点看 `nn.Module`、`forward()`、参数注册。
- `Datasets & DataLoaders`：重点看 `__getitem__`、`__len__`、batch 是怎么形成的。
- `Saving and Loading Models`：先知道 `state_dict` 是什么，不要求现在就深入。

## 5. 最小代码示例

配套脚本路径：

- [learning_plan/code/task03_pytorch_tensor_module_modes.py](C:/xuexi/llm/learning_plan/code/task03_pytorch_tensor_module_modes.py)

核心代码如下：

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])

dataset = TensorDataset(x, y)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

model = torch.nn.Sequential(
    torch.nn.Linear(1, 8),
    torch.nn.ReLU(),
    torch.nn.Dropout(p=0.5),
    torch.nn.Linear(8, 1),
)

model.train()

for batch_x, batch_y in dataloader:
    pred = model(batch_x)
    print(batch_x.shape, pred.shape)
    break

model.eval()
with torch.no_grad():
    pred = model(x)
```

## 6. 你要观察什么

- 输入是什么？
  - 单个样本是 `(x, y)`，训练循环拿到的是一个 batch 的 `batch_x`、`batch_y`。
- 中间发生了什么？
  - `TensorDataset` 把样本组织起来。
  - `DataLoader` 把样本组成 batch。
  - `model(batch_x)` 执行 `forward`。
  - `train()` 和 `eval()` 会改变 Dropout 这类层的行为。
  - `torch.no_grad()` 会关闭梯度追踪。
- 输出是什么？
  - batch 的形状
  - 模型参数信息
  - 训练模式和推理模式下的输出差异
- 哪些变量最关键？
  - `x.shape`
  - `x.dtype`
  - `x.device`
  - `model.training`
  - `pred.requires_grad`

## 7. 学完后自测

1. `shape`、`dtype`、`device` 分别影响什么？
2. 为什么 `nn.Module` 既是“模型结构”也是“参数容器”？
3. `model.train()` 和 `model.eval()` 到底切换了什么？
4. 为什么推理代码里常同时出现 `model.eval()` 和 `torch.no_grad()`？
5. `Dataset` 和 `DataLoader` 在训练循环里分别扮演什么角色？

## 8. 完成标准

- 能口头解释：
  - 你能顺着一段 PyTorch 代码讲清楚数据、模型、模式切换、batch 输入分别由什么对象负责。
- 能手写最小代码：
  - 你能写出 `TensorDataset -> DataLoader -> model.train()/eval() -> torch.no_grad()` 这条最小链路。
- 能指出常见错误：
  - 你能指出把 `eval()` 当成“关闭梯度”、把 `no_grad()` 当成“切推理模式”、忽略 `shape/dtype/device` 的错误。

## 9. 后续衔接

- 学完这个，下一步进入：
  - Transformer 的最小结构
  - token、embedding、logits
  - 训练和推理在 LLM 里的具体形态
  - profiler 和 GPU 观察视角
