# LLM 训练与推理全流程复习笔记

## 1. 这份笔记解决什么问题

这份笔记把 task1 到 task9 的知识点统筹成一条完整主线：

```text
机器学习最小训练闭环
-> PyTorch 训练代码
-> Tensor / Module / train-eval / DataLoader
-> token ids / embedding / logits
-> Transformer forward / MoE
-> LLM next-token training
-> LLM 训练常见参数和规模概念
-> LLM prefill / decode / KV cache
-> vLLM / SGLang 多请求 serving
-> GPU 可观测与性能排障
```

读完后，你应该能回答两个核心问题：

- 训练时，一批文本数据怎样变成模型参数更新？
- 推理时，一个 prompt 怎样变成逐 token 流式输出？

最重要的一句话：

```text
LLM 训练是在大量 token 序列上做 next-token prediction，通过 loss、backward、optimizer 更新参数；
LLM 推理是在参数固定后，对 prompt 做 prefill 建 KV cache，再通过 decode 循环逐 token 生成输出；
生产 serving 则是在大量请求之间调度 prefill、decode、batch 和 KV cache。
```

## 2. 总体地图

把 LLM 的训练和推理统一看，核心对象只有这些：

```text
文本
-> tokenizer
-> token_ids
-> embedding
-> hidden_states
-> Transformer blocks
-> logits
```

训练从 `logits` 继续走：

```text
logits
-> shift labels
-> cross entropy loss
-> backward
-> optimizer.step()
-> 参数更新
```

推理从 `logits` 继续走：

```text
logits[:, -1, :]
-> sampling
-> next_token_id
-> 追加到上下文
-> decode 下一轮
```

所以训练和推理共享模型 forward，但目标完全不同：

| 对比项 | 训练 | 推理 |
| --- | --- | --- |
| 参数 | 会更新 | 固定不变 |
| 是否需要 loss | 需要 | 通常不需要 |
| 是否需要 backward | 需要 | 不需要 |
| 关注位置 | 序列中所有可监督位置 | 当前上下文最后一个位置 |
| 关键指标 | loss、step time、tokens/s | TTFT、TPOT/ITL、tokens/s、QPS |
| 显存重点 | 参数、激活、梯度、优化器状态 | 参数、KV cache |

## 3. 从机器学习最小闭环开始

机器学习训练的最小闭环是：

```text
输入样本
-> 模型按当前参数做预测
-> 计算预测和目标的差距 loss
-> 根据 loss 计算梯度
-> 按学习率更新参数
-> 重复很多轮
```

这里必须掌握 6 个词：

| 概念 | 复习解释 |
| --- | --- |
| 数据 | 模型学习规律的样本 |
| 参数 | 模型内部可被训练更新的数字 |
| 预测 | 当前参数下的输出 |
| loss | 预测错了多少的数值化表达 |
| 梯度 | 参数应该往哪个方向改的信号 |
| 学习率 | 每次参数更新迈多大一步 |

最小公式可以先记成：

```text
新参数 = 旧参数 - 学习率 * 梯度
```

这件事放到 PyTorch 里就是：

```python
pred = model(x)
loss = loss_fn(pred, y)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

对应关系：

| 手写训练 | PyTorch |
| --- | --- |
| 当前参数下做预测 | `model(x)` / `forward()` |
| 计算误差 | `loss_fn(pred, target)` |
| 计算梯度 | `loss.backward()` |
| 更新参数 | `optimizer.step()` |
| 清理旧梯度 | `optimizer.zero_grad()` |

关键误区：

- `forward()` 不是训练，它只是预测。
- `backward()` 不更新参数，它只是计算梯度。
- `optimizer.step()` 才真正修改参数。
- PyTorch 梯度默认累积，所以常规训练 loop 需要 `zero_grad()`。

## 4. PyTorch 训练代码的基本对象

在进入 LLM 前，先把 PyTorch 的基础对象放稳。

### 4.1 Tensor：数据怎么被算

看到一个张量，先看三件事：

```text
shape：维度结构
dtype：数据类型
device：所在设备
```

很多训练和推理错误，本质就是：

- shape 对不上。
- dtype 不合适。
- CPU tensor 和 CUDA tensor 混在一起。

### 4.2 nn.Module：模型结构和参数容器

`nn.Module` 负责两件事：

- 在 `__init__()` 里注册层和参数。
- 在 `forward()` 里定义输入如何变成输出。

优化器能通过 `model.parameters()` 找到可训练参数，前提是这些参数被正确注册到了 `Module` 中。

### 4.3 train/eval 和 no_grad 不是一回事

这组概念非常容易混：

| 写法 | 作用 |
| --- | --- |
| `model.train()` | 切到训练模式，影响 Dropout、BatchNorm 等模块行为 |
| `model.eval()` | 切到评估/推理模式，影响 Dropout、BatchNorm 等模块行为 |
| `torch.no_grad()` | 关闭梯度追踪，减少显存和计算图开销 |
| `torch.inference_mode()` | 更强的推理模式，通常更省开销，但限制也更强 |

推理代码常写成：

```python
model.eval()
with torch.no_grad():
    output = model(x)
```

原因是：

- `eval()` 解决“模块行为按推理规则运行”。
- `no_grad()` 解决“不记录梯度和计算图”。

### 4.4 Dataset / DataLoader：数据怎么进入训练循环

`Dataset` 定义单个样本怎么取。

`DataLoader` 定义：

- 怎么组成 batch。
- 是否 shuffle。
- 怎么迭代。
- 是否并行加载。

训练 loop 里拿到的通常不是单个样本，而是一个 batch。

## 5. 从普通神经网络过渡到 LLM

普通神经网络常见链路：

```text
x [B, F]
-> Linear
-> ReLU
-> Linear
-> pred
```

LLM 的最小前向链路：

```text
token_ids [B, T]
-> Embedding
-> hidden_states [B, T, H]
-> Transformer blocks
-> lm_head
-> logits [B, T, V]
```

符号含义：

| 符号 | 含义 |
| --- | --- |
| `B` | batch size |
| `T` | sequence length |
| `H` | hidden size |
| `V` | vocab size |

### 5.1 token 不是字，也不是单词

LLM 不直接处理字符串。文本必须先经过 tokenizer：

```text
原始文本
-> token
-> token id
```

注意：

- 一个中文字符不一定等于一个 token。
- 一个英文单词可能拆成多个 token。
- 空格、换行、标点都可能影响 tokenization。

所以讨论 LLM 性能时，要尽量说 token 数，不要只说字数或词数。

### 5.2 Embedding 是查表

`Embedding` 可以先理解成“查表版第一层”：

```text
token_ids:        [B, T]
embedding_weight: [V, H]
hidden_states:    [B, T, H]
```

它不是直接理解文字，而是把离散 token id 变成连续向量。

### 5.3 lm_head 是投影到词表的线性层

LLM 最后一层通常是：

```python
logits = lm_head(hidden_states)
```

它把：

```text
hidden_states [B, T, H]
```

变成：

```text
logits [B, T, V]
```

`logits[:, t, :]` 表示第 `t` 个位置上，对整个词表每个 token 的原始分数。

logits 不是文本，也不是概率。要变成概率，需要 softmax；要变成真实 token，需要 sampling。

## 6. Transformer forward：一段文本怎样变成 logits

decoder-only LLM 的主线：

```text
文本
-> tokenizer
-> input_ids [B, T]
-> token embedding + position information [B, T, H]
-> N 层 decoder block [B, T, H]
-> lm_head
-> logits [B, T, V]
```

一个 decoder block 可以先压缩成：

```text
x = x + causal_self_attention(norm(x))
x = x + mlp(norm(x))
```

其中：

| 组件 | 作用 |
| --- | --- |
| causal self-attention | 让当前位置读取自己和历史 token 信息，不能看未来 |
| MLP | 对每个位置的 hidden state 做非线性变换 |
| residual | 把新计算结果加回原输入，稳定深层训练 |
| norm | 控制数值分布，让训练更稳定 |

### 6.1 QKV：self-attention 里的三个核心角色

self-attention 的核心是：每个 token 位置，都去问"我应该关注哪些其他位置？各关注多少？"

可以先用“检索系统”理解 Q/K/V：

```text
Q = Query，查询词：当前 token 想问“我应该关注谁？”
K = Key，索引标签：每个 token 对外展示“你可以用我来匹配。”
V = Value，实际内容：如果被关注，真正被聚合的信息。
```

所以 attention 不是直接“平均所有 token”，而是先用 `Q` 和所有 `K` 算匹配分数，再按权重聚合对应的 `V`。

计算流程分三步：

**第一步：线性投影生成 Q、K、V**

```text
hidden_states [B, T, H]
-> Q = WQ * hidden_states   [B, T, H]  （或拆成多头后 [B, heads, T, head_dim]）
-> K = WK * hidden_states   [B, T, H]
-> V = WV * hidden_states   [B, T, H]
```

WQ、WK、WV 是三组不同的可训练参数矩阵，是 attention 模块里真正存参数的地方。

**第二步：Q、K 做点积算注意力分数**

```text
scores = Q @ K.T / sqrt(head_dim)   [B, heads, T, T]
```

再经过 causal mask（把未来位置 mask 掉）和 softmax，变成注意力权重：

```text
attn_weights = softmax(masked_scores)   [B, heads, T, T]
```

`attn_weights[b, h, i, j]` 表示：batch b、第 h 个 head 里，第 i 个位置对第 j 个位置的关注程度。

**第三步：用注意力权重对 V 加权求和**

```text
output = attn_weights @ V   [B, heads, T, head_dim]
-> 合并 heads -> [B, T, H]
-> WO 投影 -> [B, T, H]
```

三者的角色：

| 名称 | 全称 | 在 attention 里扮演的角色 |
| --- | --- | --- |
| Q | Query | "我想要什么信息" |
| K | Key | "我能提供什么信息" |
| V | Value | "如果关注我，从我这里拿到什么内容" |

注意事项：

- Q 和 K 决定注意力分布，V 决定最终输出内容。Q 和 K 可以维度不一样，但 Q 必须和 K 的最后一维 `head_dim` 匹配才能做点积。
- 除以 `sqrt(head_dim)` 是为了控制点积数值范围，防止 softmax 输入过大导致梯度消失。
- 多头（multi-head）的核心是：把 H 维度拆成 `num_heads × head_dim`，让不同 head 学习不同的注意力模式，最后再 concat 合并。

**K 和 V 才会被 cache，Q 不会：**

- Q 是当前 token 问"我要什么"——每轮 decode 只有新 token 需要产生 Q。
- K 和 V 是历史 token 对外暴露的"信息标签"和"内容"——一旦计算出来，之后每轮都要被读取，所以值得缓存。
- 如果缓存 Q 没有意义，因为 Q 只用于当前轮，下一轮的 Q 来自新 token。

### 6.2 GQA / MQA：多个 Q 共享少量 K/V head

标准 multi-head attention（MHA）：

```text
每个 Q head 对应独立的 K head 和 V head
num_heads 个 Q = num_heads 个 K = num_heads 个 V
```

Multi-Query Attention（MQA）：

```text
所有 Q head 共享同一组 K 和 V
num_heads 个 Q，只有 1 个 K head，1 个 V head
```

Grouped Query Attention（GQA）：

```text
Q head 分成若干组，同一组内共享一对 K/V head
num_heads 个 Q，num_kv_heads 个 K/V（num_kv_heads < num_heads）
```

GQA 是 MHA 和 MQA 的折中，Llama2/3、Qwen2 等主流模型都在用。

对 KV cache 的影响：

| 方式 | KV cache 大小 | 质量 |
| --- | --- | --- |
| MHA | num_heads 组 K/V | 最高 |
| GQA | num_kv_heads 组 K/V（< num_heads） | 接近 MHA |
| MQA | 1 组 K/V | 最小，但质量可能有损 |

GQA/MQA 直接减少 KV cache 的 head 数，是控制推理显存的重要手段。

### 6.3 MoE：把一部分 MLP 换成专家集合

MoE 是 Mixture of Experts。它通常不是把 attention 换掉，而是把 Transformer block 里的 MLP/FFN 部分换成多个 expert。

普通 dense block 可以先理解成：

```text
每个 token 都经过同一套 attention + 同一套 MLP。
```

MoE block 更像：

```text
每个 token 都经过 attention；
到 MLP 位置时，router 为这个 token 选择少数几个 expert；
只运行被选中的 expert，再把结果合回来。
```

极简链路：

```text
hidden_states [B, T, H]
-> router 打分 [B, T, num_experts]
-> top-k 选择 expert
-> expert MLP 计算
-> 按 router 权重合并
-> output [B, T, H]
```

关键概念：

| 概念 | 复习解释 |
| --- | --- |
| expert | 一组独立的 MLP 参数，可以理解成多个“专业子网络” |
| router / gate | 给每个 token 分配 expert 的小网络 |
| top-k experts | 每个 token 实际激活几个 expert，常见是 top-1 或 top-2 |
| sparse activation | 模型总参数很多，但每个 token 只激活其中一小部分 |
| load balancing | 让 token 尽量均匀分到不同 expert，避免少数 expert 过载 |
| capacity factor | 每个 expert 最多接收多少 token 的容量系数，容量不够时可能丢 token 或走降级策略 |

MoE 最容易混的点：

- MoE 的“参数量大”不等于“每个 token 计算量同等变大”。
- dense 模型每个 token 基本用全部参数；MoE 每个 token 只用被 router 选中的 expert 参数。
- MoE 通常能用更大的总参数量换更低的单 token 计算成本，但会引入路由、负载均衡、expert 并行和通信开销。
- 推理时 MoE 不只是矩阵乘，还要处理 token 分发到 expert、expert 计算、结果收集。

一句话：

```text
MoE 用“很多 expert + 每个 token 只激活少数 expert”的方式扩大模型容量，同时尽量控制每个 token 的计算量。
```

### 6.4 Dense 参数、激活参数和总参数

看 MoE 模型规模时，常见说法会让人困惑：

| 说法 | 含义 |
| --- | --- |
| total parameters | 模型磁盘里一共有多少参数，包括所有 expert |
| active parameters | 单个 token 前向时实际参与计算的参数量 |
| dense parameters | 不管 token 走哪个 expert 都会用到的参数，比如 attention、norm、embedding、lm_head |
| expert parameters | 分布在各个 expert 里的 MLP 参数 |

例如一个 MoE 模型可能总参数很大，但每个 token 只激活 top-2 experts，所以 active parameters 小于 total parameters。

这对推理很重要：

- 显存要装下 total parameters，除非做参数并行、offload 或专家分布式放置。
- 计算量更接近 active parameters，而不是 total parameters。
- 通信和调度复杂度会比普通 dense 模型更高。

最重要的 shape 主链：

```text
[B, T]
-> [B, T, H]
-> [B, T, V]
-> [B, V]
-> [B]
```

含义：

- `[B, T]`：一批 token id 序列。
- `[B, T, H]`：每个位置的隐藏向量。
- `[B, T, V]`：每个位置对词表的打分。
- `[B, V]`：最后一个位置对词表的打分。
- `[B]`：选出的下一个 token id。

### 6.5 为什么需要 causal mask

训练 next-token prediction 时，第 `t` 个位置只能用前面和当前位置的信息，不能偷看第 `t+1` 个 token。

否则模型训练时能看到答案，推理时却看不到，训练目标就失真。

### 6.6 训练和推理对 logits 的使用不同

训练：

```text
使用所有可监督位置的 logits
```

推理：

```text
只使用最后一个位置 logits[:, -1, :]
```

一句话：

```text
训练关心整段序列的 next-token loss；
推理关心当前上下文的下一个 token。
```

## 7. LLM 训练全流程

LLM 训练本质仍然是：

```text
forward -> loss -> backward -> optimizer.step()
```

只是任务变成了 next-token prediction。

### 7.1 训练数据怎样组织

给一段 token：

```text
[t0, t1, t2, t3]
```

训练目标是：

```text
看见 t0           预测 t1
看见 t0, t1       预测 t2
看见 t0, t1, t2   预测 t3
```

常见代码写法：

```python
logits = model(input_ids)          # [B, T, V]
shift_logits = logits[:, :-1, :]   # [B, T-1, V]
shift_labels = input_ids[:, 1:]    # [B, T-1]
```

### 7.2 Cross entropy 把 logits 变成 loss

`shift_logits` 是词表分数：

```text
[B, T-1, V]
```

`shift_labels` 是正确下一个 token id：

```text
[B, T-1]
```

为了喂给 cross entropy，常展平：

```python
loss = F.cross_entropy(
    shift_logits.reshape(-1, vocab_size),
    shift_labels.reshape(-1),
)
```

直觉：

```text
正确 token 的分数越高，loss 越小；
正确 token 的分数越低，loss 越大。
```

### 7.3 Backward 让所有相关参数拿到梯度

`loss.backward()` 会把梯度传回：

- token embedding。
- position embedding 或 RoPE 相关参数外的投影层。
- attention 的 Q/K/V/O projection。
- MLP 的 projection。
- norm 参数。
- lm_head。

这一步之后，参数的 `.grad` 才有值。

### 7.4 Optimizer 才真正更新参数

训练 step 的核心代码：

```python
model.train()

for input_ids in dataloader:
    logits = model(input_ids)

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    loss = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

如果删掉：

- `loss`：没有训练信号。
- `loss.backward()`：没有梯度。
- `optimizer.step()`：参数不会变。
- `optimizer.zero_grad()`：旧梯度会累积进新梯度。

### 7.5 常见训练参数到底是什么意思

LLM 训练文档里经常出现一批“看起来像配置，实际上影响训练行为和资源消耗”的参数。

先记一个总公式：

```text
global batch size
= micro batch size
  * gradient accumulation steps
  * data parallel world size
```

如果还按 token 算，则常见写法是：

```text
tokens per optimizer step
= global batch size * sequence length
```

这些概念可以这样理解：

| 概念 | 复习解释 |
| --- | --- |
| micro batch size | 单张 GPU 单次 forward/backward 实际吃进去的样本数 |
| per-device batch size | 通常等同于每张卡的 micro batch size，具体看框架命名 |
| gradient accumulation steps | 连续跑多少个 micro batch 后才执行一次 `optimizer.step()` |
| data parallel world size | 有多少份数据并行副本一起训练，通常接近参与 DP 的 GPU 数 |
| global batch size | 一次参数更新实际看过的总样本数 |
| sequence length | 每条样本最多包含多少 token，也常叫 context length 或 max length |
| tokens per step | 一次参数更新实际处理多少 token，是 LLM 训练更常用的规模口径 |
| learning rate | 每次 optimizer 更新参数的步幅 |
| warmup steps | 训练初期逐步把 learning rate 升上去，避免一开始更新过猛 |
| weight decay | 对参数大小做约束，减少过拟合或数值漂移 |
| grad clipping | 梯度过大时裁剪，防止训练不稳定 |
| precision | `fp32`、`fp16`、`bf16` 等数值精度，影响显存、速度和稳定性 |
| ZeRO stage / sharding | 把参数、梯度、优化器状态切分到多张卡上，降低单卡显存压力 |

举个例子：

```text
micro batch size = 2
gradient accumulation steps = 8
data parallel world size = 16
sequence length = 4096

global batch size = 2 * 8 * 16 = 256
tokens per optimizer step = 256 * 4096 = 1,048,576 tokens
```

这表示：每张卡一次只放 2 条样本，但通过梯度累积和 16 路数据并行，模型每更新一次参数，相当于看过 256 条样本、约 104 万 token。

为什么 global batch size 重要：

- 它决定一次参数更新的统计规模，太小可能梯度噪声大，太大可能泛化和收敛节奏变化。
- 它会影响 learning rate 设置，很多训练配方会把 global batch size 和 learning rate 一起调。
- 它不等于显存里一次塞进去的 batch，显存压力更直接受 micro batch size、sequence length、模型大小和 activation 保存影响。
- 它和训练吞吐相关，但不是唯一因素；通信、并行策略、算子效率也会影响 tokens/s。

### 7.6 step、iteration、epoch、token budget

这些词也容易混：

| 概念 | 复习解释 |
| --- | --- |
| micro step | 跑一个 micro batch 的 forward/backward |
| optimizer step / update step | 真正执行一次 `optimizer.step()`，参数更新一次 |
| iteration | 有些代码指 micro step，有些指 optimizer step，要看日志定义 |
| epoch | 数据集被完整遍历一遍，预训练大模型里不一定强调 epoch |
| token budget | 计划训练的总 token 数，比如 1T、10T tokens |
| throughput | 单位时间处理多少 token，常见单位是 tokens/s |

如果使用 gradient accumulation：

```text
8 个 micro step -> 1 个 optimizer step
```

所以日志里的 `step` 必须看清楚：它到底是 micro step，还是 optimizer step。做学习率调度、保存 checkpoint、估算训练进度时，通常更关心 optimizer step 和已训练 token 数。

### 7.7 训练时应该观察什么

最小训练排查顺序：

| 观察点 | 说明 |
| --- | --- |
| `input_ids.shape` | 是否是 `[B, T]` |
| `logits.shape` | 是否是 `[B, T, V]` |
| `shift_logits.shape` | 是否是 `[B, T-1, V]` |
| `shift_labels.shape` | 是否是 `[B, T-1]` |
| `loss` | 是否是标量，是否整体下降 |
| `.grad` | 参数是否真的收到梯度 |
| 参数变化 | `optimizer.step()` 是否生效 |
| global batch size | 是否和学习率、梯度累积、数据并行规模匹配 |
| tokens/s | 训练吞吐是否符合预期 |
| GPU memory | 是否被参数、激活、梯度、优化器状态或 KV/缓存类结构占满 |

## 8. LLM 推理全流程

推理时参数固定，通常不做 backward，也不更新参数。

单请求推理主线：

```text
prompt
-> tokenizer
-> input_ids
-> prefill 整段 prompt
-> 从最后位置 logits 选第一个输出 token
-> decode 循环
-> 每轮输入 1 个新 token，复用并扩展 KV cache
-> sampling
-> detokenizer / stream 返回文本
```

### 8.1 Prefill：一次性处理 prompt

prefill 输入完整 prompt：

```text
input_ids: [B, prompt_len]
```

输出：

```text
logits:  [B, prompt_len, V]
cache_k: [B, heads, prompt_len, head_dim]
cache_v: [B, heads, prompt_len, head_dim]
```

prefill 做两件关键事：

- 计算 `logits[:, -1, :]`，用于产生第一个输出 token。
- 为 prompt 中所有历史 token 建立 KV cache。

为什么 prefill 可以并行？

- prompt 中所有 token 已知。
- causal mask 保证每个位置不能看未来。
- 模型可以一次算完所有 prompt 位置。

### 8.2 第一个输出 token 从哪里来

第一个输出 token 通常不是 decode 产生的，而是来自：

```python
first_token_logits = prefill_logits[:, -1, :]
first_token = sample(first_token_logits)
```

因为 prefill 已经处理完整 prompt，最后一个位置的 logits 就表示：

```text
看完完整 prompt 后，下一个 token 应该是什么。
```

### 8.3 Decode：每轮生成一个 token

decode 每轮输入上一轮新生成的 token：

```text
new_token: [B, 1]
old_cache: [B, heads, cache_len, head_dim]
new_cache: [B, heads, cache_len + 1, head_dim]
logits:    [B, 1, V]
```

为什么不能一次性并行生成未来所有 token？

- 第 `t+1` 个输出依赖第 `t` 个输出。
- 第 `t` 个 token 没选出来之前，未来上下文不存在。
- 所以自回归生成天然是循环。

### 8.4 KV cache：用显存换时间

**为什么会有 KV cache：attention 的代价**

每次 attention 计算，每个 token 位置都需要产生 K 和 V：

```text
K = WK * hidden_state_of_token   [head_dim]
V = WV * hidden_state_of_token   [head_dim]
```

在推理 decode 阶段，新 token 产生 Q，需要和"之前所有 token 的 K/V"做注意力：

```text
attn_weights = softmax(Q_new @ K_all.T)   # Q_new 和所有历史 K 做点积
output = attn_weights @ V_all             # 加权历史 V
```

没有 KV cache 时：

```text
每生成一个新 token，都要把 prompt + 已生成 token 全部重新过一遍 attention。
历史越长，重复计算越多。
```

有 KV cache 时：

```text
历史 token 的 K/V 只在第一次经过 attention 时计算一次；
之后每轮 decode，直接读取 cache 里的历史 K/V；
新 token 的 K/V 计算完后追加进 cache。
```

更具体地看，prefill 和 decode 中 cache 会这样增长：

```text
[prefill]
prompt = [t0, t1, t2, t3]
一次性计算 K0,V0 ... K3,V3
cache_len = 4
cache = {K: [K0,K1,K2,K3], V: [V0,V1,V2,V3]}

[decode step 1]
输入上一步采样出的 t4
现算 Q4,K4,V4
K = [K0,K1,K2,K3,K4]
V = [V0,V1,V2,V3,V4]
Q4 attend 到完整 K/V
cache_len = 5

[decode step 2]
输入 t5
现算 Q5,K5,V5
cache_len = 6
```

为什么不缓存 Q：

```text
Q 表示“当前 token 要去查谁”，每一步都会有新的当前 token，所以 Q 每步都不同。
K/V 表示“历史 token 可被匹配的索引和实际内容”，历史 token 一旦算过，后续不会变化。
```

注意：有了 KV cache，不代表不做 attention。attention 仍然发生，只是 `K/V` 来自 cache，而不是每步重算整段历史。

所以 KV cache 缓存的是：每一层、每个 head 下，历史 token 对应的 K 和 V 向量，不是 hidden states，也不是 token ids。

**KV cache 的显存结构**

单请求、单层 cache 大小：

```text
K cache: [num_kv_heads, seq_len, head_dim]
V cache: [num_kv_heads, seq_len, head_dim]
```

整个模型（N 层）、B 个请求：

```text
KV cache bytes
≈ 2 × B × N_layers × num_kv_heads × seq_len × head_dim × bytes_per_element
```

用 GQA 时 `num_kv_heads < num_heads`，cache 相应缩小。

用 fp16/bf16 时每个元素 2 字节；用 fp8 量化时 1 字节。

**seq_len 增长对 cache 的影响**

decode 每生成一个 token，每层的 K/V cache 各扩展一行：

```text
decode 第 t 步时：seq_len = prompt_len + t
```

所以 KV cache 不是固定大小，而是随输出增长，直到请求结束才释放。

**KV cache 的三大代价**

| 代价 | 说明 |
| --- | --- |
| 显存占用 | 长上下文 + 高并发时，KV cache 可以轻松超过模型参数本身占用 |
| 显存带宽 | 每步 decode 都要从 HBM 读取全量历史 K/V，带宽成为瓶颈 |
| 分配和碎片 | 请求到达和完成时间不同，cache 长度不同，朴素实现会产生大量碎片 |

vLLM 的 PagedAttention 核心思路就是解决"碎片"问题：把 KV cache 像操作系统虚拟内存一样分成固定大小的 block，按需分配，避免提前预留连续大块空间。

**Prefix cache / RadixAttention**

如果多个请求共享相同的 prompt 前缀（比如 system prompt），可以复用这部分 K/V cache，不重复计算：

```text
request A: [system_prompt] + [user_A]
request B: [system_prompt] + [user_B]
-> system_prompt 的 KV 只算一次，两个请求都可以读
```

这是 SGLang 的 RadixAttention 和 vLLM prefix caching 的核心优化方向，能显著减少 prefill 计算量和 cache 占用。

**KV cache 和 serving 的关系**

在生产推理框架里，KV cache 不只是推理优化技巧，更是 admission 的硬约束：

```text
新请求想进来？先看 KV cache 空间够不够分配。
空间不够？只能排队或抢占已运行请求。
抢占后需要 recompute，有额外计算开销。
```

KV cache 是推理系统里显存调度的核心资源，scheduler 的很多决策围绕它展开。

一句话：

```text
KV cache 用显存空间换掉历史 K/V 的重复计算；
代价是显存持续增长、显存带宽成瓶颈、分配碎片问题；
解法包括 GQA/MQA 缩 head 数、PagedAttention 分块管理、prefix cache 复用共享前缀。
```

### 8.5 Sampling：从 logits 选 token

模型输出的是：

```text
next_token_logits [B, V]
```

sampling 才把分数变成 token：

| 策略 | 含义 |
| --- | --- |
| greedy | 直接选分数最高 token |
| temperature | 调节概率分布尖锐程度 |
| top-k | 只在前 k 个候选中采样 |
| top-p | 只在累计概率达到 p 的候选集合中采样 |

sampling 不更新模型参数，只影响生成策略。

### 8.6 推理时应该观察什么

| 阶段 | 关键观察 |
| --- | --- |
| tokenizer | prompt 变成多少 token |
| prefill | prompt_len、prefill latency、首 token 前耗时 |
| KV cache | cache_len、cache 占用显存 |
| decode | 每轮 token 间隔、decode batch 大小 |
| sampling | greedy/top-k/top-p/temperature 是否符合预期 |
| detokenizer | token 到文本的流式输出是否卡顿 |

## 9. Prefill 和 Decode 的核心差异

| 对比项 | prefill | decode |
| --- | --- | --- |
| 输入长度 | 整段 prompt | 上一轮新 token，通常长度 1 |
| token 间是否并行 | prompt 内部可并行 | 未来 token 之间必须串行 |
| cache 行为 | 批量写入初始 K/V | 每步追加新 K/V |
| 主要影响 | TTFT | TPOT / ITL |
| 常见瓶颈 | 长 prompt attention、显存写入、排队 | 小 batch GPU 利用率、KV cache 读写、调度 |

最关键的一句话：

```text
prefill 决定首 token 何时出来；
decode 决定后续 token 吐得有多快。
```

## 10. 多请求 Serving 全流程

单请求脚本只关心：

```text
input_ids -> model.forward() -> logits -> token
```

生产推理框架还要解决：

```text
谁先进来？
谁能占用 KV cache？
哪些请求能合成 batch？
prefill 和 decode 谁优先？
请求完成后资源何时释放？
怎样流式返回 token？
```

vLLM / SGLang 这类 serving engine 的主线：

```text
API request
-> tokenizer
-> waiting queue
-> scheduler admission
-> KV cache allocation
-> prefill batch
-> first token
-> decode continuous batching
-> stream tokens
-> finish and release KV cache
```

## 11. Scheduler：推理服务的大脑

极简 scheduler 每轮做这些事：

```text
1. 接收新请求，放入 waiting queue
2. 检查 KV cache 和计算预算，决定哪些请求 admission
3. 把 admitted 请求送去 prefill
4. prefill 完成后返回首 token，并放入 decode 池
5. 从 decode 池动态选一批请求，一起生成下一个 token
6. 请求完成后释放 KV cache
```

真实系统会更复杂，但核心问题不变：

- 算力怎么分配？
- KV cache 怎么分配？
- 请求怎么合 batch？
- 延迟和吞吐怎么平衡？

## 12. Continuous batching：在线推理里的动态 batch

训练 batch 通常是：

```text
一批样本一起开始，一起结束。
```

在线推理不一样：

- 请求到达时间不同。
- prompt 长度不同。
- output 长度不同。
- 有的请求早结束，有的请求还在生成。

continuous batching 的核心是：

```text
每个调度步都可以加入新请求、移出完成请求，让 decode batch 动态变化。
```

它主要解决 decode 阶段 GPU 利用率问题。

因为单请求 decode 每轮只算 1 个 token，GPU 很容易吃不满；把多个请求的 decode step 合成 batch，吞吐才会上去。

## 13. KV cache manager：显存里的资源管理器

在 serving 里，KV cache 不只是推理优化技巧，还是 admission 的硬约束。

一个请求运行时占用：

```text
prompt tokens 的 KV cache
+ 已生成 output tokens 的 KV cache
```

当 KV cache 不够时，可能发生：

- 新请求无法 admission，只能排队。
- 已运行请求被抢占。
- 后续需要 recompute。
- 长上下文请求挤占短请求并发空间。

vLLM 关键词：

- `PagedAttention`
- `continuous batching`
- `KV cache manager`
- OpenAI-compatible server

SGLang 关键词：

- `RadixAttention`
- `prefix caching`
- `HiCache`
- `PD disaggregation`

先记一句话：

```text
vLLM 重点抓 PagedAttention 和 continuous batching；
SGLang 重点抓 prefix reuse、RadixAttention 和更激进的 serving 编排。
```

## 14. 指标必须绑定到阶段

不要只说“模型慢”，要先判断慢在哪一段。

| 指标 | 看什么 | 常见指向 |
| --- | --- | --- |
| queue time | 请求开始执行前等多久 | admission、并发、KV cache、调度 |
| TTFT | 从请求进入到首 token 返回 | queue、tokenizer、prefill、first sampling |
| TPOT / ITL | 后续 token 间隔 | decode batch、KV cache 读写、GPU 利用率 |
| tokens/s | token 级吞吐 | decode 合批、GPU 吞吐、输出长度 |
| QPS | 请求级吞吐 | 请求长度分布、并发、完成速度 |
| cache usage | KV cache 占用 | 上下文长度、并发、prefix cache |

典型判断：

- `TTFT` 高但 `TPOT` 正常：优先看排队、tokenization、prefill、长 prompt、KV admission。
- `TPOT` 高但 `TTFT` 正常：优先看 decode batch、KV cache 读写、sampling/detokenizer、decode kernel。
- `tokens/s` 高不代表首 token 快。
- `QPS` 高不代表长文本生成体验好。
- cache usage 高时，吞吐下降可能来自 admission 和抢占，而不只是 GPU 算得慢。

## 15. GPU 可观测和性能排障最小地图

看到 LLM 训练或推理慢，不要直接猜“GPU 不行”。先把现象落到层级：

```text
用户体验指标
-> 服务调度指标
-> 模型阶段指标
-> GPU/CPU/网络/存储指标
-> operator/kernel 细节
```

常见观测项：

| 指标 | 主要说明什么 |
| --- | --- |
| GPU utilization | GPU 是否一直有活干，但高利用率不等于没有瓶颈 |
| SM utilization | 计算核心忙不忙，偏计算瓶颈时通常更高 |
| memory bandwidth | HBM 读写是否接近瓶颈，decode/KV cache 常容易受影响 |
| GPU memory used | 参数、激活、梯度、优化器状态、KV cache 是否挤满显存 |
| PCIe/NVLink traffic | 多卡之间是否有大量通信或数据搬运 |
| CPU utilization | tokenizer、调度、detokenizer、数据加载是否拖后腿 |
| kernel time | 具体 CUDA kernel 耗时，常用 profiler 看 |
| operator time | PyTorch 层面的算子耗时，帮助从代码映射到底层 kernel |

排障顺序可以先这么走：

1. 先看用户侧指标：是 `TTFT` 高、`TPOT` 高，还是整体 `tokens/s` 低。
2. 再看阶段：问题在 queue、prefill、decode、sampling/detokenizer，还是数据加载。
3. 再看资源：GPU 算力、显存、显存带宽、CPU、网络通信哪个最像瓶颈。
4. 最后用 profiler 下钻：从 PyTorch operator 找到耗时 kernel。

训练和推理常见瓶颈不同：

| 场景 | 常见瓶颈 |
| --- | --- |
| 训练 | activation 显存、optimizer state、all-reduce 通信、数据加载、长序列 attention |
| prefill | 长 prompt attention、prefill batch 大小、KV cache 写入、排队 |
| decode | KV cache 读写、小 batch GPU 利用率、调度开销、采样和流式返回 |
| MoE 推理 | expert 路由、token dispatch/combine、expert 负载不均、多卡通信 |

一句话：

```text
性能排障要先定位阶段，再定位资源，最后才下钻到 operator/kernel。
```

## 16. 两个核心 loop：把复杂系统压回最小代码

### 15.1 最小 LLM 训练 loop

```python
model.train()

for input_ids in dataloader:
    input_ids = input_ids.to(device)

    logits = model(input_ids)          # [B, T, V]
    shift_logits = logits[:, :-1, :]   # [B, T-1, V]
    shift_labels = input_ids[:, 1:]    # [B, T-1]

    loss = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

这就是：

```text
token ids
-> logits
-> next-token loss
-> gradients
-> parameter update
```

### 15.2 最小 LLM 推理 loop

```python
model.eval()

input_ids = tokenizer(prompt)
kv_cache = None

with torch.no_grad():
    logits, kv_cache = model(input_ids, kv_cache=kv_cache)  # prefill
    next_token = sample(logits[:, -1, :])
    yield detokenizer(next_token)

    for _ in range(max_new_tokens - 1):
        logits, kv_cache = model(next_token[:, None], kv_cache=kv_cache)  # decode
        next_token = sample(logits[:, -1, :])
        yield detokenizer(next_token)
```

这就是：

```text
prompt
-> prefill
-> first token
-> decode loop
-> KV cache grows
-> stream output
```

### 15.3 生产 serving loop

```text
while engine_is_running:
    receive_new_requests()
    tokenize_and_enqueue()
    admit_requests_if_kv_cache_allows()
    run_prefill_batch()
    run_decode_continuous_batch()
    stream_generated_tokens()
    release_finished_requests_kv_cache()
    export_metrics()
```

这就是：

```text
多请求调度 + 动态合批 + KV cache 管理 + 指标输出
```

## 17. 常见误区总表

| 误区 | 更准确的理解 |
| --- | --- |
| forward 就是训练 | forward 只是当前参数下计算输出 |
| backward 会更新参数 | backward 只计算梯度，step 才更新参数 |
| eval 会关闭梯度 | eval 只切模块行为，no_grad 才关闭梯度追踪 |
| token 等于字或单词 | token 是 tokenizer 定义的离散单位 |
| logits 是文本或概率 | logits 是 softmax 前的原始分数 |
| Q/K/V 都需要 cache | 只有 K 和 V 需要 cache；Q 是当前 token 用一次就完成使命的 |
| KV cache 存的是 hidden states | KV cache 存的是每层 attention 里的 K 向量和 V 向量 |
| MHA / GQA / MQA 只是写法不同 | num_kv_heads 不同，KV cache 大小和质量都会变 |
| LLM 一次生成整段回答 | decoder-only LLM 自回归逐 token 生成 |
| 训练也只看最后一个 logits | 训练通常利用所有可监督位置 |
| MoE 每个 token 都用全部 expert | MoE 通常每个 token 只激活 top-k 个 expert |
| MoE 总参数大就等于单 token 计算量同等变大 | 计算量更接近 active parameters，但显存和通信仍要看 total parameters 和 expert 放置 |
| global batch size 就是单卡一次塞进显存的 batch | 单卡显存更直接看 micro batch size，global batch size 还乘了梯度累积和数据并行规模 |
| step 永远表示参数更新一次 | 有些日志里的 step 是 micro step，要看代码定义 |
| 第一个输出 token 来自 decode | 通常来自 prefill 最后位置 logits |
| KV cache 免费加速 | KV cache 用显存换时间，代价是显存持续增长和带宽压力 |
| serving 只是 HTTP 包模型 | serving 核心是调度、合批和 KV cache 管理 |
| 只看 QPS 就能判断快慢 | 还要看 TTFT、TPOT、tokens/s、cache usage |
| GPU utilization 高就说明没有性能问题 | 还要看阶段、显存带宽、通信、CPU 和 kernel 时间 |

## 18. 复习时的推荐顺序

如果你要从头复盘一遍，建议按这个顺序讲给自己听：

1. 机器学习训练为什么是"预测、算 loss、算梯度、改参数"。
2. PyTorch 里 `forward/loss/backward/optimizer.step/zero_grad` 分别对应什么。
3. `Tensor` 的 `shape/dtype/device` 和 `Module` 的参数注册为什么重要。
4. 文本为什么要先变成 token ids。
5. `[B, T] -> [B, T, H] -> [B, T, V]` 每一步是什么。
6. QKV 在 attention 里各自是什么角色，为什么 cache K/V 而不是 Q。
7. GQA 和 MHA 的核心区别是什么，GQA 为什么能减小 KV cache。
8. 训练时为什么要 shift logits 和 labels。
9. cross entropy 在 LLM 训练里比较的是哪两样东西。
10. 推理时为什么只取 `logits[:, -1, :]`。
11. KV cache 缓存的具体是什么，为什么 decode 每步都要读全量历史 K/V。
12. KV cache 随 seq_len 增长如何影响显存和带宽。
13. PagedAttention 解决的是 KV cache 的什么问题。
14. prefix cache 是什么，适用于什么场景。
15. prefill、decode、KV cache 各自解决什么问题。
16. MoE 里 router、expert、sparse activation、active parameters 分别是什么。
17. global batch size、micro batch size、gradient accumulation steps 各有什么意义，三者是什么关系。
18. serving engine 为什么要 scheduler、continuous batching 和 KV cache manager。
19. TTFT、TPOT、tokens/s、QPS 分别对应哪一段。
20. 性能排障应该按"阶段 -> 资源 -> kernel"顺序走，而不是直接看 GPU 利用率。

## 19. 自测题

1. 为什么训练时需要 loss，而推理时通常不需要？
2. `loss.backward()` 和 `optimizer.step()` 的区别是什么？
3. `model.eval()` 和 `torch.no_grad()` 的区别是什么？
4. 为什么 LLM 输入 shape 通常是 `[B, T]`？
5. 为什么 embedding 后会变成 `[B, T, H]`？
6. 为什么 logits 最后一维是 vocab size？
7. attention 里 Q、K、V 各自是什么角色？Q 和 K 点积后除以 `sqrt(head_dim)` 是为了什么？
8. decode 阶段为什么只缓存 K/V 而不缓存 Q？
9. GQA 和 MHA 在 KV cache 大小上的区别是什么？
10. 为什么 decoder-only LLM 必须使用 causal mask？
11. 为什么 next-token training 要做 shift？
12. 为什么训练关心所有位置，而推理只关心最后一个位置？
13. 第一个输出 token 通常来自哪个 logits？
14. KV cache 缓存的是 token id、hidden state，还是 K/V？具体是哪一层、哪个结构的 K/V？
15. 没有 KV cache 时，每轮 decode 的计算量如何随序列增长？
16. KV cache 里显存带宽为什么在 decode 阶段成为瓶颈？
17. PagedAttention 解决的是 KV cache 的什么具体问题？
18. prefix caching 在什么场景下有用？为什么能省计算？
19. prompt 很长但输出很短，主要压力在哪个阶段？
20. prompt 很短但输出很长，主要压力在哪个阶段？
21. continuous batching 和训练 batch 有什么区别？
22. `TTFT` 高但 `TPOT` 正常时，优先怀疑哪些环节？
23. `TPOT` 高但 `TTFT` 正常时，优先怀疑哪些环节？
24. MoE 里 total parameters 和 active parameters 分别是什么？为什么推理时显存和计算量对应的参数量不一样？
25. global batch size = 1024，sequence length = 2048，则一次参数更新实际处理多少 token？
26. gradient accumulation steps 设为 4 的意思是什么？
27. micro batch size 和 global batch size 怎么对应？需要哪些其他参数才能算出 global batch size？
28. 性能排障时，应该按什么顺序定位问题？

## 20. 完成标准

这份笔记复习到位的标准是：

- 你能用 3 分钟讲清 LLM 训练从 `input_ids` 到参数更新的全流程。
- 你能用 3 分钟讲清 LLM 推理从 prompt 到 streaming output 的全流程。
- 你能看到 `[B, T]`、`[B, T, H]`、`[B, T, V]` 立刻说出含义。
- 你能解释 prefill、decode、KV cache、sampling 分别在推理链路里的位置。
- 你能把 `TTFT`、`TPOT`、`tokens/s`、`QPS` 和具体 serving 阶段绑定起来。
- 你能说清 MoE 里 router、expert、sparse activation、active parameters 是什么意思。
- 你能说清 QKV 三者在 attention 里的角色，以及为什么 decode 只 cache K/V 不 cache Q。
- 你能解释 GQA/MQA 和 MHA 的区别，说出 num_kv_heads 如何影响 KV cache 大小。
- 你能说清 KV cache 的显存估算公式，以及 seq_len 增长、GQA、PagedAttention、prefix cache 分别从哪个角度解决 KV cache 的问题。
- 你能由 micro batch size、gradient accumulation steps、data parallel world size 算出 global batch size，并说清楚它影响什么。
- 你能按"阶段 -> 资源 -> kernel"顺序描述一次完整的性能排障思路。

