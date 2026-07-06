# 任务 04.5：LLM 最小训练流程与 Next-Token Loss

## 1. 本任务要解决什么

任务 04 讲的是：

```text
一串 token 进入 decoder-only LLM 后，
怎样变成下一个 token 的分数 logits
```

但这还不是训练。  
真正的训练还必须回答下面这个问题：

```text
这些 logits 怎样变成 loss，
再怎样通过 backward 和 optimizer.step()
把模型参数更新掉？
```

这个任务只解决这一条最小主线：

```text
input_ids
-> logits
-> shift labels
-> cross entropy loss
-> backward
-> optimizer.step()
```

学完后，你要能清楚区分：

- `task04` 解决的是一次 LLM `forward` 在算什么
- `task04.5` 解决的是一次 LLM `training step` 在做什么
- `task05` 解决的是训练完成后，推理时怎样逐 token 生成

## 2. 你先要建立的核心直觉

### 2.1 LLM 训练本质上仍然是标准训练闭环

如果你已经会最小 PyTorch 训练闭环：

```text
forward -> loss -> backward -> optimizer.step()
```

那么 LLM 训练并没有换一套世界观。  
它只是把：

- 输入从“一个样本向量”换成了“一串 token id”
- 输出从“一个预测值”换成了“每个位置对整个词表的分数”
- 标签从“一个类别/数值”换成了“下一个 token id”

所以你必须记住：

```text
LLM 训练不是神秘新流程，
而是把标准神经网络训练闭环搬到了 next-token prediction 上。
```

### 2.2 训练目标是 next-token prediction

给一段 token：

```text
[t0, t1, t2, t3]
```

训练时不是让模型“复述整句”，而是让它学会：

```text
看见 t0      预测 t1
看见 t0,t1   预测 t2
看见 t0,t1,t2 预测 t3
```

所以常见做法是把同一段序列错位成：

```text
input_ids = [t0, t1, t2]
labels    = [t1, t2, t3]
```

这就是 next-token prediction 的最小形式。

### 2.3 logits 不是训练终点，loss 才是训练信号

模型 forward 后会得到：

```text
logits: [B, T, V]
```

其中：

- `B` 是 batch size
- `T` 是序列长度
- `V` 是词表大小

但训练不能直接优化 logits。  
训练要把 logits 和正确标签 `labels` 比较，得到一个可优化的标量 loss。

在最常见的语言模型训练里，这一步通常是：

```text
cross entropy(logits, labels)
```

你要形成稳定直觉：

```text
logits 是模型输出的分数；
loss 是训练真正用来反向传播的信号。
```

### 2.4 训练关心所有位置，推理只关心最后一个位置

任务 04 里你已经见过：

```python
next_token_logits = logits[:, -1, :]
```

这是推理视角，因为推理只关心“下一个 token 是谁”。

但训练时不一样。训练通常会同时利用整个序列上所有可监督的位置：

```text
logits[:, 0, :] 对 labels[:, 0]
logits[:, 1, :] 对 labels[:, 1]
logits[:, 2, :] 对 labels[:, 2]
...
```

所以一句话要说清：

```text
推理只盯最后一个位置；
训练会同时利用整段序列里所有可预测位置。
```

### 2.5 这个最小训练 step 和预训练、后训练是什么关系

你现在看到的 `next-token loss`，不是一个玩具概念，而是大语言模型预训练的核心训练目标。

**预训练**可以先这样理解：

```text
在大量通用文本 token 上，
反复执行 input_ids -> logits -> shift labels -> cross entropy -> backward -> step，
让模型学会根据上下文预测下一个 token。
```

也就是说，预训练不是让模型直接背一个问答表，也不是人工告诉模型“这句话的语法规则是什么”。它做的是一件更统一的事：

```text
给定前面的 token，
提高正确下一个 token 的概率。
```

当这个过程在足够多、足够杂、足够高质量的数据上反复发生时，模型会在参数里形成对语言、事实、代码、格式、推理模式的统计表示。

所以你可以把预训练和本任务的关系记成：

```text
本任务：看懂一次最小 LLM training step。
预训练：把这个 training step 放到海量 token、巨大模型和大规模集群上重复很多次。
```

**后训练**发生在预训练之后。预训练模型已经学会了很多语言和知识规律，但它不一定会按人的指令稳定工作。例如：

- 用户要求“用三点回答”，它可能不按格式来。
- 用户问一个具体问题，它可能续写成一段文章，而不是直接回答。
- 用户希望安全、克制、可控的回答，它可能输出不合适内容。
- 用户给出工具调用格式，它可能不严格遵守 schema。

后训练就是继续训练这个预训练模型，让它更像一个可用助手。

常见后训练阶段包括：

- `SFT`：监督微调，用高质量指令问答数据训练模型按要求回答。
- `Preference learning`：用偏好数据告诉模型哪个回答更好。
- `RLHF/RLAIF`：用人类反馈或 AI 反馈训练奖励模型，再优化模型行为。
- `DPO/IPO/KTO`：直接用偏好对优化模型，避免复杂的强化学习 loop。
- `Safety tuning`：降低有害输出、越权行为、幻觉和不稳定格式。

从运行链路看，后训练仍然离不开这条训练主线：

```text
数据
-> tokenizer
-> forward
-> loss
-> backward
-> optimizer.step()
```

区别在于：后训练的数据和 loss 设计更贴近“人想要什么”。

以 `SFT` 为例，一条指令数据可能长这样：

```text
用户：解释什么是 KV cache
助手：KV cache 是推理时缓存历史 token 的 K/V ...
```

训练时仍然会把整段文本变成 token，并用 next-token prediction 训练。但通常只希望模型学习“助手回答部分”，不希望它学习去预测用户问题本身，所以 labels 里可能会把 prompt 部分 mask 掉：

```text
tokens:  [用户问题 tokens][助手回答 tokens]
labels:  [-100, -100, ...][助手回答的下一个 token]
```

这里的 `-100` 是 PyTorch `cross_entropy` 常用的 `ignore_index`，意思是这些位置不参与 loss。

所以 `SFT` 和预训练的相同点是：

```text
都可以使用 next-token prediction；
都要 forward、loss、backward、step。
```

不同点是：

```text
预训练主要在通用文本上学语言和知识分布；
SFT 主要在指令回答数据上学如何按要求输出；
偏好优化主要在“哪个回答更好”的比较信号上学人类偏好。
```

你现在最应该建立的分层直觉是：

```text
最小训练 step 是局部机制；
预训练是用海量通用数据放大这个机制；
后训练是用指令、偏好和安全数据继续塑造模型行为。
```

## 3. 最小训练主链先看 shape

第一次看 LLM 训练代码时，你优先抓这条 shape 主链：

```text
input_ids           [B, T]
-> logits           [B, T, V]
-> shift_logits     [B, T-1, V]
-> shift_labels     [B, T-1]
-> flatten
-> loss             标量
```

这里的 `shift` 是关键：

- 第 `i` 个位置的输出，要去预测第 `i+1` 个 token
- 所以最后一个位置通常没有“下一个 token 标签”
- 因此训练里常把 logits 和 labels 做一位错开

最小例子：

```text
tokens = [1, 5, 7, 3]

input_ids    = [1, 5, 7]
target_ids   = [5, 7, 3]
```

或者保留完整序列后再在 loss 前 shift：

```text
shift_logits = logits[:, :-1, :]
shift_labels = input_ids[:, 1:]
```

两种写法本质相同。

## 4. 这一步到底怎样训练起来

### 4.1 forward：先得到每个位置对词表的分数

最小 decoder-only 模型做完 forward 后得到：

```text
logits: [B, T, V]
```

含义是：

```text
对每个 batch、每个位置，
模型都给出了“下一个 token 应该是词表里哪个 token”的分数。
```

### 4.2 shift labels：把监督目标对齐到“预测下一个 token”

如果 `input_ids` 是：

```text
[1, 5, 7, 3]
```

那么训练对齐常写成：

```python
shift_logits = logits[:, :-1, :]
shift_labels = input_ids[:, 1:]
```

对应关系是：

- 位置 0 的输出预测 token `5`
- 位置 1 的输出预测 token `7`
- 位置 2 的输出预测 token `3`

### 4.3 cross entropy：把词表分数变成标量损失

`shift_logits` 的形状是：

```text
[B, T-1, V]
```

`shift_labels` 的形状是：

```text
[B, T-1]
```

为了喂给 `cross_entropy`，最常见会先展平：

```python
loss = F.cross_entropy(
    shift_logits.reshape(-1, vocab_size),
    shift_labels.reshape(-1),
)
```

你现在不用硬推公式，但必须知道它在干什么：

```text
如果正确 token 的分数高，loss 会更小；
如果正确 token 的分数低，loss 会更大。
```

### 4.4 backward：把 loss 对参数的梯度算出来

这一句：

```python
loss.backward()
```

会沿着计算图把梯度传回：

- token embedding
- position embedding
- attention 里的投影层
- MLP 层
- lm_head

这一步之后，各可训练参数的 `.grad` 才真正有值。

### 4.5 optimizer.step()：根据梯度更新参数

这一句：

```python
optimizer.step()
```

负责真正修改参数。  
如果没有这一步：

- 你可以算出 loss
- 也可以算出梯度
- 但模型参数不会变化
- 所以训练没有真正发生

这和前面所有最小训练任务完全一致。

## 5. 最小代码示例

配套脚本：

- [learning_plan/code/task04_5_min_llm_training_step.py](C:/xuexi/llm/learning_plan/code/task04_5_min_llm_training_step.py)

运行：

```powershell
python learning_plan\code\task04_5_min_llm_training_step.py
```

这个脚本刻意保持最小，但已经包含一条真实训练闭环：

- token embedding
- position embedding
- causal self-attention
- MLP
- lm_head
- shift logits / shift labels
- cross entropy loss
- backward
- optimizer.step()

你重点看这些输出：

```text
input_ids.shape
logits.shape
shift_logits.shape
shift_labels.shape
loss
lm_head.grad norm
loss before step / after step
```

如果 `optimizer.step()` 生效，通常你会看到：

- 参数发生变化
- 再做一次 forward 时，loss 会有变化

## 6. 你必须能讲出的 60 秒版本

```text
LLM 训练本质还是标准训练闭环。输入是一段 token ids，模型 forward 后输出每个位置对整个词表的 logits。因为训练目标是 next-token prediction，所以会把 logits 和 labels 错开一位对齐，例如用前面位置的输出预测后一个 token。然后用 cross entropy 把这些词表分数和正确 token id 比较，得到标量 loss。接着 loss.backward() 计算各层参数梯度，optimizer.step() 根据梯度更新参数。训练关心整段序列上所有可监督位置，而推理通常只关心最后一个位置的 logits。

预训练就是把这条 next-token training step 放到海量通用文本、大模型和大规模算力上重复很多次，让模型学习语言、知识和代码等统计规律。后训练发生在预训练之后，仍然是训练闭环，但数据和 loss 更贴近人类需求，比如 SFT 用指令回答数据让模型学会按要求回答，偏好优化用成对回答或反馈信号让模型更符合人类偏好。最小训练 step、预训练、后训练不是三套互不相关的东西，而是同一条训练链路在不同数据、规模和目标上的展开。
```

## 7. 常见误区

- 把 `task04` 的 forward 当成训练完成：错误。没有 loss、backward、step，就还没训练。
- 以为 logits 直接就是监督信号：错误。训练真正反传的是 loss。
- 以为训练时也只看 `logits[:, -1, :]`：不对。训练通常会利用整段序列里所有可预测位置。
- 把 `labels` 理解成整句字符串：不对。训练标签通常是“下一个 token id”。
- 忘记 shift：错误。不对齐就不是 next-token prediction。
- 只做 `backward()` 不做 `optimizer.step()`：错误。这样梯度算出来了，但参数没更新。
- 以为预训练和本任务无关：不对。本任务的 next-token loss 正是预训练最核心的局部机制。
- 以为后训练完全不是训练：不对。后训练仍然有 forward、loss、backward、step，只是数据和 loss 设计不同。
- 以为 SFT 一定会对 prompt 和 answer 的所有 token 都算 loss：不一定。实际常常 mask 掉用户 prompt，只监督助手回答部分。

## 8. 自测题

1. 为什么 `logits` 的形状通常是 `[B, T, V]`？
2. 为什么 next-token training 要把 logits 和 labels 错开一位？
3. 为什么最后一个位置常常不会参与 next-token loss？
4. `cross_entropy` 在语言模型训练里比较的到底是哪两样东西？
5. 如果删掉 `loss.backward()` 会发生什么？
6. 如果删掉 `optimizer.step()` 会发生什么？
7. 为什么说训练关心所有位置，而推理通常只关心最后一个位置？
8. `Embedding` 和 `lm_head` 为什么都会收到梯度？
9. 为什么说预训练可以理解成把本任务的 training step 放大到海量 token 上？
10. 后训练和预训练在训练链路上有什么相同点？
11. 后训练和预训练在数据目标上有什么不同点？
12. SFT 为什么可能要把用户 prompt 部分的 labels mask 掉？

## 9. 完成标准

- 你能顺着 `input_ids -> logits -> shift -> loss -> backward -> step` 讲完整个最小训练闭环。
- 你能解释为什么 next-token prediction 需要标签错位。
- 你能说明 `[B, T, V]` 怎么变成 cross entropy 可用的输入。
- 你能指出“只有 forward 没有 loss/backward/step”为什么不算训练。
- 你能解释预训练为什么本质上是在海量 token 上重复 next-token prediction。
- 你能解释后训练为什么仍然是训练，只是数据和 loss 更贴近指令、偏好和安全目标。
- 你能说清 SFT 和普通预训练在 labels 设计上的一个典型差异。
- 你能自然衔接到后续更真实的预训练、SFT、偏好优化和大规模分布式训练。

## 10. 后续衔接

学完这个任务后，你的主线会更完整：

1. `03.5`：从线性层过渡到最小 LLM 前向
2. `04`：看懂最小 Transformer / LLM forward
3. `04.5`：补齐最小 LLM training step
4. `05`：理解训练完成后的 prefill / decode / KV cache

这样你就不会把：

- 前向
- 训练
- 推理

混成同一件事。
