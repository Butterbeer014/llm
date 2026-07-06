# 任务 04：Transformer 最小结构与 LLM 直觉

## 1. 本任务要解决什么

你已经知道 PyTorch 里有 `Tensor`、`Module`、`forward`、训练模式和推理模式。这个任务只解决一个问题：

```text
一条文本进入 decoder-only LLM 后，到底怎样变成“下一个 token 的分数”？
```

如果你刚学完线性层、`nn.Module` 和最小训练闭环，看到这个任务觉得跨度大，是正常的。  
这个任务的正确打开方式不是一上来硬啃 attention，而是先抓住下面这句话：

```text
LLM 仍然是一个 nn.Module。
它只是把输入从“一个样本向量”换成了“一串 token id”，
再把输出从“一个预测值”换成了“整个词表的分数”。
```

学完后，你要能把下面这条链路讲清楚：

```text
文本
-> tokenizer
-> token_ids [batch, seq_len]
-> token_embedding + position_embedding [batch, seq_len, hidden_size]
-> N 层 decoder block
-> hidden_states [batch, seq_len, hidden_size]
-> lm_head
-> logits [batch, seq_len, vocab_size]
-> 取最后一个位置 logits
-> 选择下一个 token
```

核心判断标准：你看到任意 LLM 推理代码时，能快速定位 `input_ids`、`hidden_states`、`logits`、`next_token_id` 分别在哪里。

## 2. 先修抓手：先把任务 04 看成“更大的前向网络”

如果你现在最熟悉的是下面这条链路：

```text
x -> Linear -> ReLU -> Linear -> pred
```

那你可以先把 LLM 暂时理解成：

```text
token_ids -> Embedding -> 若干中间层 -> lm_head -> logits
```

这里先只记 3 件事：

- `Embedding` 可以先看成“查表版的第一层”。
- `lm_head` 本质上就是一个线性层。
- 推理时最关键的是 `logits[:, -1, :]`，因为它表示“下一个 token 的分数”。

如果你对这条桥接还不稳，先配合看：

- [learning_plan/tasks/03_5_从线性层到最小LLM前向过程.md](C:/xuexi/llm/learning_plan/tasks/03_5_从线性层到最小LLM前向过程.md)
- [learning_plan/code/task03_5_linear_to_min_llm.py](C:/xuexi/llm/learning_plan/code/task03_5_linear_to_min_llm.py)

## 3. 最小但真实的 decoder-only LLM

一个真实 LLM 可以先压缩成 4 个部分：

| 部分 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- |
| tokenizer | 原始文本 | token ids | 把字符串变成模型能处理的离散编号 |
| embedding | `[B, T]` | `[B, T, H]` | 把 token id 查表成连续向量，并加入位置信息 |
| decoder blocks | `[B, T, H]` | `[B, T, H]` | 用 causal self-attention 和 MLP 更新每个位置的表示 |
| lm_head | `[B, T, H]` | `[B, T, V]` | 把 hidden state 投影回词表，得到每个 token 的原始分数 |

符号含义：

- `B`：batch size，一次处理几条请求。
- `T`：sequence length，当前上下文有多少个 token。
- `H`：hidden size，每个 token 的向量维度。
- `V`：vocab size，词表里有多少个候选 token。

## 4. 阅读顺序：先看 shape 主链，再补 attention 细节

你第一次看这个任务，建议强制按下面顺序理解，不要倒着来：

1. 先看 `input_ids` 的 shape 为什么是 `[B, T]`
2. 再看 embedding 后为什么变成 `[B, T, H]`
3. 再看 `lm_head` 后为什么变成 `[B, T, V]`
4. 再看为什么推理只取 `logits[:, -1, :]`
5. 最后再看 attention、causal mask、decoder block

也就是说，你现在最先要抓住的不是公式，而是这条 shape 主链：

```text
[B, T] -> [B, T, H] -> [B, T, V] -> [B, V] -> [B]
```

其中：

- `[B, T]`：一批 token id 序列
- `[B, T, H]`：每个位置的隐藏向量
- `[B, T, V]`：每个位置对整个词表的分数
- `[B, V]`：最后一个位置对整个词表的分数
- `[B]`：选出的下一个 token id

## 5. 必须掌握的核心要点

### 5.1 token 不是字，也不是单词

LLM 不直接处理字符串。字符串先由 tokenizer 切成 token，再映射成 token id。

真实工程里要记住三点：

- 一个中文字符可能是一个 token，也可能不是。
- 一个英文单词可能被拆成多个 token。
- 空格、换行、标点也可能影响 token 切分。

所以性能分析里不要只说“多少字/多少词”，要说“多少 tokens”。

### 5.2 embedding 是查表，不是理解

`token_id=123` 本身没有语义，只是词表下标。embedding 层本质是一张参数表：

```text
embedding_weight: [vocab_size, hidden_size]
token_ids:        [batch, seq_len]
hidden_states:    [batch, seq_len, hidden_size]
```

模型真正计算的是 `hidden_states`，不是原始 token id。

如果你刚学完线性层，可以先这样类比：

- `Linear`：输入连续向量，做矩阵乘法
- `Embedding`：输入离散 id，按 id 取出对应向量

它们都在做一件事：

```text
把输入变成模型后续可以处理的向量表示
```

### 5.3 decoder block 的主体是 attention + MLP

一个常见 decoder block 可以先理解成：

```text
x = x + causal_self_attention(norm(x))
x = x + mlp(norm(x))
```

这里有 4 个关键词：

- `causal_self_attention`：当前位置只能看自己和左边历史，不能偷看未来。
- `MLP`：对每个位置单独做非线性变换，提升表达能力。
- `residual`：把新计算结果加回原输入，稳定深层网络训练。
- `norm`：控制激活分布，让训练更稳定。

你现在不需要手推完整 attention 公式，但必须先知道它解决的是什么问题：

```text
让当前位置的 token 表示，能参考前面 token 的信息
```

也就是：

- 没有 attention，中间层更像“各位置各算各的”
- 有了 attention，当前位置可以利用历史上下文

再进一步，attention 才是：

```text
在当前序列内部，根据向量相似度动态加权聚合上下文信息
```

所以它不是“查数据库”，而是“序列内部的信息汇总机制”。

### 5.4 logits 是分数，不是文本，也不是概率

`lm_head` 把每个位置的 hidden state 变成词表维度的分数：

```text
hidden_states: [B, T, H]
logits:        [B, T, V]
```

`logits[:, -1, :]` 才是“基于当前完整上下文，预测下一个 token”的分数。

这里的 `lm_head`，你可以直接把它看成：

```text
一个把 hidden size 投影到 vocab size 的线性层
```

如果要变成概率，需要做 `softmax`。如果要生成 token，需要再执行 greedy、top-k、top-p、temperature 等选择策略。

### 5.5 生成不是一次性写答案，而是循环预测下一个 token

推理时每生成一个 token，都重复同一件事：

```text
当前上下文 -> forward -> 最后一个位置 logits -> 选择下一个 token -> 拼回上下文
```

这就是自回归生成。后续任务里的 prefill、decode、KV cache 都是在优化这条循环。

## 6. 训练和推理的关键差异

训练时，模型通常一次看到完整序列，用每个位置预测下一个 token：

```text
input_ids: [B, T]
logits:    [B, T, V]
labels:    [B, T]
loss:      比较 logits[:, t, :] 和 labels[:, t]
```

推理时，最关键的是最后一个位置：

```text
next_token_logits = logits[:, -1, :]
next_token_id = sample(next_token_logits)
```

所以你要形成一个稳定直觉：

```text
训练关心所有位置的 next-token loss；
推理关心最后一个位置的 next-token logits。
```

## 7. 最小代码示例

配套脚本：

- [learning_plan/code/task04_min_transformer_intuition.py](C:/xuexi/llm/learning_plan/code/task04_min_transformer_intuition.py)

这个脚本手写了一个很小的 decoder-only block，包含：

- token embedding
- position embedding
- causal self-attention
- MLP
- residual + layer norm
- lm_head
- greedy 选择下一个 token

运行：

```powershell
python learning_plan\code\task04_min_transformer_intuition.py
```

你重点看这些输出：

```text
token_ids.shape
hidden_states.shape
attention_weights.shape
logits.shape
next_token_logits.shape
next_token_id
```

第一次看这个脚本时，建议这样看：

1. 先只看 `token_ids.shape`
2. 再看 `hidden_states.shape`
3. 再看 `logits.shape`
4. 再看 `next_token_logits.shape`
5. 最后再看 `attention_weights.shape`

不要一上来就盯 `MultiheadAttention` 的参数细节，否则很容易丢主线。

## 8. 你必须能讲出的 60 秒版本

```text
LLM 不直接处理文本。文本先被 tokenizer 变成 token id，形状是 [batch, seq_len]。
embedding 把每个 id 查表成 hidden 向量，再加上位置信息，变成 [batch, seq_len, hidden_size]。
decoder block 用 causal self-attention 让每个位置只能读取自己和历史 token，再用 MLP 做非线性变换。
最后 lm_head 把 hidden state 投影到词表大小，得到 logits，形状是 [batch, seq_len, vocab_size]。
推理生成下一个 token 时，只看 logits 的最后一个位置，从这些词表分数里选出 next_token_id。
整段回答就是不断重复“forward 一次，选一个 token”。
```

## 9. 常见误区

- 把 token 当成字或单词：错误。token 是 tokenizer 的离散单位。
- 把 embedding 当成额外特征：错误。embedding 是模型进入连续向量计算的入口。
- 把 attention 讲成数据库检索：错误。attention 是序列内部的加权信息聚合。
- 把 logits 当概率：错误。logits 是 softmax 前的原始分数。
- 以为模型一次生成整段话：错误。decoder-only LLM 是逐 token 自回归生成。
- 忽略 causal mask：错误。没有因果遮罩，训练时模型会看到未来 token，推理目标就不成立。

## 10. 自测题

1. 为什么 `input_ids` 的形状是 `[B, T]`，而 embedding 输出是 `[B, T, H]`？
2. 为什么 `logits` 的最后一维等于 `vocab_size`？
3. 为什么 decoder-only LLM 必须有 causal mask？
4. 训练时为什么可以一次计算所有位置的 logits？
5. 推理时为什么通常只使用最后一个位置的 logits？
6. attention 和 MLP 在 decoder block 中分别负责什么？
7. 如果上下文 token 数增加，attention 的计算量会怎样变化？
8. KV cache 要优化的是上面哪一个重复计算环节？

## 11. 完成标准

你完成本任务的标准不是“看懂名词”，而是能做到：

- 看到 `[B, T] -> [B, T, H] -> [B, T, V]` 能立刻说出每一步是什么。
- 能手写一个最小 decoder-only forward。
- 能解释为什么推理取 `logits[:, -1, :]`。
- 能说清 causal mask 为什么决定了 decoder-only LLM 的生成方式。
- 能自然衔接到下一任务：prefill、decode、KV cache、sampling。

## 12. 推荐材料

必读：

- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- The Illustrated Transformer: https://jalammar.github.io/illustrated-transformer/
- Hugging Face LLM Course - Tokenization: https://huggingface.co/learn/llm-course/chapter2/4

阅读要求：

- 论文只看架构图、scaled dot-product attention 和 masking 的解释。
- 图解文章重点看 Q/K/V、attention weights、decoder 的数据流。
- tokenizer 材料重点确认：token 不等于字符，也不等于单词。
