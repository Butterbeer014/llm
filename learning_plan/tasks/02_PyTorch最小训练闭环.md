# 任务 02：PyTorch 最小训练闭环

## 1. 任务目标

- 这次学习结束后，你应该能用自己的话解释：`forward`、`loss`、`backward`、`optimizer.step()`、`zero_grad()` 分别在做什么。
- 你应该能把任务 01 里“手写参数更新”的过程，映射到一段最小 PyTorch 训练代码上。
- 你应该能看懂一个最小训练 step 里，哪些张量是输入，哪些是预测，哪些是 loss，哪些是梯度，哪些是可训练参数。
- 你应该能明确区分：训练阶段为什么需要梯度，推理阶段为什么通常不需要梯度。

## 2. 你要先回答的问题

- 这个任务在整个学习路线里解决什么问题？
  - 它解决“手写训练逻辑看懂了，但还不会看 PyTorch 训练代码”的衔接问题。
- 它和上一个任务、下一个任务怎么衔接？
  - 上一个任务 01 讲的是训练闭环的最小心智模型：预测 -> 计算误差 -> 调参数。
  - 这个任务 02 讲的是：PyTorch 如何把这套逻辑封装成 `forward/loss/backward/optimizer`。
  - 下一个任务会自然进入 `Tensor`、`nn.Module`、`Dataset/DataLoader`、`train/eval`、`no_grad` 这些框架级概念。

## 3. 必须掌握的知识点

这一节不只写“要记住什么”，还必须写清楚“为什么这么说”。

### 3.1 核心概念与理论支撑

#### 知识点 1：`forward` 不是训练，它只是按当前参数做一次预测

- 结论：
  - `forward` 的作用是把输入送进模型，得到当前参数下的输出。
  - 它本身不会更新参数。
- 理论依据：
  - 模型可以先理解成一个带参数的函数。
  - `forward` 只是执行这个函数，并不包含“让模型变好”的动作。
- 材料支撑：
  - 基础真理/标准定义：函数在给定输入和参数时产生输出。
  - 官方文档约定：`nn.Module.forward()` 定义模型如何从输入计算输出。
- 学习要求：
  - 你必须能指出代码里哪一行是在做预测。
  - 你必须能解释“为什么只做 forward 不等于训练完成”。

#### 知识点 2：`loss` 是把“错了多少”变成可优化的数值

- 结论：
  - `loss` 是训练要最小化的目标。
  - 它把预测结果和目标答案之间的差距，压缩成一个可比较的标量。
- 理论依据：
  - 训练需要一个可计算、可比较、可优化的目标。
  - 没有 loss，参数更新就没有统一方向。
- 材料支撑：
  - 基础真理/标准定义：损失函数是优化目标的数值表达。
  - 教材共识：监督学习通常通过最小化经验风险进行训练。
- 学习要求：
  - 你必须能解释“loss 不是准确率”。
  - 你必须能说出 loss 在训练闭环中的位置。

#### 知识点 3：`backward` 的本质是求每个参数的梯度

- 结论：
  - `loss.backward()` 会根据计算图，求出 loss 对各个可训练参数的梯度。
  - 梯度不是参数本身，而是“参数该往哪里调”的信号。
- 理论依据：
  - 梯度描述目标函数对参数变化的敏感程度。
  - 反向传播本质上是链式法则在计算图上的高效应用。
- 材料支撑：
  - 基础真理/标准定义：导数、偏导数、梯度、链式法则。
  - 官方文档约定：PyTorch autograd 自动追踪并计算梯度。
- 学习要求：
  - 你必须能解释“为什么 backward 之后参数对象上会出现 `.grad`”。
  - 你不需要手推复杂导数，但必须知道 backward 在产出什么。

#### 知识点 4：`optimizer.step()` 才是真正修改参数的动作

- 结论：
  - `optimizer.step()` 会读取各参数的梯度，然后按优化规则更新参数。
  - 没有这一步，loss 即使算出来、梯度即使算出来，参数也不会变。
- 理论依据：
  - 梯度只提供方向，优化器负责把“方向”变成“实际更新”。
  - 常见形式可以先理解成：新参数 = 旧参数 - 学习率 * 梯度。
- 材料支撑：
  - 基础真理/标准定义：梯度下降法的更新规则。
  - 官方文档约定：`torch.optim` 中的优化器负责参数更新。
- 学习要求：
  - 你必须能指出代码里哪一行真正让参数改变了。
  - 你必须知道 `step()` 和 `backward()` 不是一回事。

#### 知识点 5：`zero_grad()` 不是可有可无，它负责清空上一次累积的梯度

- 结论：
  - PyTorch 默认会把梯度累积到参数的 `.grad` 上。
  - 如果不清空，下一轮训练会叠加上一轮梯度。
- 理论依据：
  - 这是一种框架行为设计，不是数学必然。
  - 梯度累积有真实用途，但默认最小训练闭环通常希望“每轮只用本轮梯度”。
- 材料支撑：
  - 官方文档约定：PyTorch 的梯度默认累积，需要显式清零。
- 学习要求：
  - 你必须能解释“为什么训练 loop 里经常看到 `optimizer.zero_grad()`”。
  - 你必须能说出不清零可能出现什么现象。

#### 知识点 6：训练比推理多出来的核心步骤就是梯度计算和参数更新

- 结论：
  - 训练通常包含：`forward -> loss -> backward -> optimizer.step()`。
  - 推理通常只包含：`forward`。
- 理论依据：
  - 训练的目标是让参数变好。
  - 推理的目标是使用已经固定的参数产生输出。
- 材料支撑：
  - 深度学习工程共识：训练关注 loss 和参数更新，推理关注延迟和吞吐。
  - 官方文档约定：推理时常配合 `torch.no_grad()` 或 `torch.inference_mode()`。
- 学习要求：
  - 你必须能清楚说明训练和推理的最小差异。

### 3.2 哪些内容属于“默认正确的基础真理”

- `loss` 可被看作优化目标的数值表达：基础真理/标准定义
- 梯度表示目标函数对参数变化的敏感程度：基础真理/标准定义
- 反向传播依赖链式法则：基础真理/标准定义
- PyTorch 的 autograd 会自动计算梯度：官方文档约定
- PyTorch 梯度默认累积：官方文档约定
- 优化器根据梯度更新参数：官方文档约定 + 深度学习工程共识

### 3.3 你必须能自己讲清楚的话

```text
PyTorch 里的最小训练闭环就是：先用当前参数做 forward 得到预测，再用 loss 衡量预测错了多少，再用 backward 算出每个参数的梯度，最后让 optimizer.step() 根据梯度更新参数，并在下一轮前把旧梯度清掉。
```

### 3.4 常见误区

- 误区 1：`forward()` 一调用，模型就在学习
  - 不对。`forward()` 只是在当前参数下做计算，真正学习还需要 `loss`、`backward` 和参数更新。
- 误区 2：`backward()` 已经更新了参数
  - 不对。`backward()` 只是把梯度算出来，真正改参数的是 `optimizer.step()`。
- 误区 3：`zero_grad()` 没什么用，删掉也行
  - 不对。默认情况下梯度会累积，不清空会影响下一轮训练。
- 误区 4：推理只是“训练去掉数据集”
  - 不对。推理的系统目标和训练不同，通常也不需要梯度和参数更新。

## 4. 推荐材料

### 4.1 必读

- PyTorch: Learn the Basics
  - https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- PyTorch: Autograd Tutorial
  - https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html
- PyTorch: Optimizing Model Parameters
  - https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

### 4.2 选读

- PyTorch: Tensors
  - https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- PyTorch: Build the Neural Network
  - https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html

### 4.3 阅读要求

- `Learn the Basics`：建立整体直觉即可。
- `Autograd Tutorial`：重点看“梯度是怎么来的”和“为什么会累积”。
- `Optimizing Model Parameters`：重点看标准训练 loop 的固定结构。
- `Tensors` 和 `Build the Neural Network`：先知道 API 和对象长什么样，不要求一遍记住。

## 5. 最小代码示例

配套脚本路径：

- [learning_plan/code/task02_min_pytorch_training_loop.py](C:/xuexi/llm/learning_plan/code/task02_min_pytorch_training_loop.py)

核心代码如下：

```python
import torch

x = torch.tensor([[1.0], [2.0], [3.0]])
y = torch.tensor([[3.0], [5.0], [7.0]])

model = torch.nn.Linear(1, 1)
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(20):
    pred = model(x)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"step={step:02d} loss={loss.item():.4f}")
```

## 6. 你要观察什么

- 输入是什么？
  - `x` 是输入样本，`y` 是目标答案。
- 中间发生了什么？
  - `model(x)` 做预测。
  - `loss_fn(pred, y)` 计算损失。
  - `loss.backward()` 计算梯度。
  - `optimizer.step()` 更新参数。
- 输出是什么？
  - 每一轮的 `loss`
  - 每一轮更新后的权重和偏置
- 哪些变量最关键？
  - `pred`
  - `loss`
  - `weight.grad`
  - `bias.grad`
  - 学习率 `lr`

## 7. 学完后自测

1. `forward`、`loss`、`backward`、`optimizer.step()` 各自负责什么？
2. 为什么说 `backward()` 不是更新参数，而是计算梯度？
3. 如果删掉 `optimizer.step()`，训练现象会怎样？
4. 如果删掉 `optimizer.zero_grad()`，为什么结果可能异常？
5. 训练和推理的最小差异是什么？

## 8. 完成标准

- 能口头解释：
  - 你能不看文档，顺着一段最小 PyTorch 训练代码讲清楚训练闭环。
- 能手敲最小代码：
  - 你能自己写出 `model -> loss -> backward -> step -> zero_grad` 这套结构。
- 能指出常见错误：
  - 你能指出把 `step()` 和 `backward()` 混为一谈、忘记清梯度、把推理当训练的错误。

## 9. 后续衔接

- 学完这个，下一步进入：
  - `Tensor` 的 `shape/dtype/device`
  - `nn.Module` 和参数注册
  - `model.train()` / `model.eval()`
  - `torch.no_grad()` / `torch.inference_mode()`
  - `Dataset` / `DataLoader`

