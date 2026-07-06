# LLM 训练与推理全流程复习笔记

## 1. 这份笔记解决什么问题

这份笔记把 task1 到 task6 的知识点统筹成一条完整主线：

```text
机器学习最小训练闭环
-> PyTorch 训练代码
-> Tensor / Module / train-eval / DataLoader
-> token ids / embedding / logits
-> Transformer forward
-> LLM next-token training
-> LLM prefill / decode / KV cache
-> vLLM / SGLang 多请求 serving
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

### 6.1 为什么需要 causal mask

训练 next-token prediction 时，第 `t` 个位置只能用前面和当前位置的信息，不能偷看第 `t+1` 个 token。

否则模型训练时能看到答案，推理时却看不到，训练目标就失真。

### 6.2 训练和推理对 logits 的使用不同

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

### 7.5 训练时应该观察什么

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

attention 中每个 token 都会产生 K/V。

没有 KV cache：

```text
每生成一个 token，都重新计算整段历史的 K/V。
```

有 KV cache：

```text
历史 token 的 K/V 只算一次；
后续 decode 直接读取历史 K/V；
新 token 的 K/V 追加进 cache。
```

KV cache 简化估算：

```text
KV cache bytes
≈ 2 * batch * layers * heads * seq_len * head_dim * bytes_per_element
```

因为：

- `2` 表示 K 和 V。
- `seq_len` 越长，cache 越大。
- 并发越高，cache 越大。
- 层数越多，cache 越大。

一句话：

```text
KV cache 避免重复计算历史 K/V，但会持续消耗显存。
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

## 15. 两个核心 loop：把复杂系统压回最小代码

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

## 16. 常见误区总表

| 误区 | 更准确的理解 |
| --- | --- |
| forward 就是训练 | forward 只是当前参数下计算输出 |
| backward 会更新参数 | backward 只计算梯度，step 才更新参数 |
| eval 会关闭梯度 | eval 只切模块行为，no_grad 才关闭梯度追踪 |
| token 等于字或单词 | token 是 tokenizer 定义的离散单位 |
| logits 是文本或概率 | logits 是 softmax 前的原始分数 |
| LLM 一次生成整段回答 | decoder-only LLM 自回归逐 token 生成 |
| 训练也只看最后一个 logits | 训练通常利用所有可监督位置 |
| 第一个输出 token 来自 decode | 通常来自 prefill 最后位置 logits |
| KV cache 免费加速 | KV cache 用显存换时间 |
| serving 只是 HTTP 包模型 | serving 核心是调度、合批和 KV cache 管理 |
| 只看 QPS 就能判断快慢 | 还要看 TTFT、TPOT、tokens/s、cache usage |

## 17. 复习时的推荐顺序

如果你要从头复盘一遍，建议按这个顺序讲给自己听：

1. 机器学习训练为什么是“预测、算 loss、算梯度、改参数”。
2. PyTorch 里 `forward/loss/backward/optimizer.step/zero_grad` 分别对应什么。
3. `Tensor` 的 `shape/dtype/device` 和 `Module` 的参数注册为什么重要。
4. 文本为什么要先变成 token ids。
5. `[B, T] -> [B, T, H] -> [B, T, V]` 每一步是什么。
6. 训练时为什么要 shift logits 和 labels。
7. cross entropy 在 LLM 训练里比较的是哪两样东西。
8. 推理时为什么只取 `logits[:, -1, :]`。
9. prefill、decode、KV cache 各自解决什么问题。
10. serving engine 为什么要 scheduler、continuous batching 和 KV cache manager。
11. TTFT、TPOT、tokens/s、QPS 分别对应哪一段。

## 18. 自测题

1. 为什么训练时需要 loss，而推理时通常不需要？
2. `loss.backward()` 和 `optimizer.step()` 的区别是什么？
3. `model.eval()` 和 `torch.no_grad()` 的区别是什么？
4. 为什么 LLM 输入 shape 通常是 `[B, T]`？
5. 为什么 embedding 后会变成 `[B, T, H]`？
6. 为什么 logits 最后一维是 vocab size？
7. 为什么 decoder-only LLM 必须使用 causal mask？
8. 为什么 next-token training 要做 shift？
9. 为什么训练关心所有位置，而推理只关心最后一个位置？
10. 第一个输出 token 通常来自哪个 logits？
11. KV cache 缓存的是 token id、hidden state，还是 K/V？
12. prompt 很长但输出很短，主要压力在哪个阶段？
13. prompt 很短但输出很长，主要压力在哪个阶段？
14. continuous batching 和训练 batch 有什么区别？
15. `TTFT` 高但 `TPOT` 正常时，优先怀疑哪些环节？
16. `TPOT` 高但 `TTFT` 正常时，优先怀疑哪些环节？

## 19. 完成标准

这份笔记复习到位的标准是：

- 你能用 3 分钟讲清 LLM 训练从 `input_ids` 到参数更新的全流程。
- 你能用 3 分钟讲清 LLM 推理从 prompt 到 streaming output 的全流程。
- 你能看到 `[B, T]`、`[B, T, H]`、`[B, T, V]` 立刻说出含义。
- 你能解释 prefill、decode、KV cache、sampling 分别在推理链路里的位置。
- 你能把 `TTFT`、`TPOT`、`tokens/s`、`QPS` 和具体 serving 阶段绑定起来。

