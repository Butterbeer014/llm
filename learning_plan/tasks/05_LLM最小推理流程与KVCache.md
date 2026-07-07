# 任务 05：LLM 最小推理流程与 KV Cache

## 1. 本任务要解决什么

任务 04 已经讲清楚了一次 forward 如何得到 `logits`。这个任务只解决一个问题：

```text
一个真实 prompt 进来后，LLM 怎样从首 token 一直生成到完整输出？
```

你要建立的主线是：

```text
prompt
-> tokenizer
-> input_ids
-> prefill 整段 prompt
-> 从最后位置 logits 选出第一个输出 token
-> decode 循环
-> 每轮输入 1 个新 token，复用并扩展 KV cache
-> sampling
-> detokenizer / stream 返回文本
```

核心判断标准：你能清楚区分 `prefill`、`decode`、`KV cache` 分别优化和消耗什么。

## 2. 单请求推理的真实阶段

| 阶段 | 输入 | 输出 | 关键成本 | 典型指标 |
| --- | --- | --- | --- | --- |
| tokenization | 原始文本 | `input_ids [B, T]` | CPU 文本处理 | tokenizer latency |
| prefill | prompt 全部 token | prompt logits + 初始 KV cache | 长序列并行计算 | TTFT |
| first sampling | `logits[:, -1, :]` | 第一个输出 token | 采样策略 | TTFT 的末端 |
| decode | 上一轮新 token + KV cache | 下一个 token + 更新后的 KV cache | 逐 token 小步计算 | TPOT / ITL |
| detokenization | token ids | 文本片段 | CPU 文本拼接 | stream latency |

一个重要细节：

```text
第一个输出 token 通常来自 prefill 的最后位置 logits；
后续输出 token 才由 decode 循环逐个产生。
```

## 3. 必须掌握的核心要点

### 3.1 prefill：一次性处理已知 prompt

prefill 的输入是完整 prompt：

```text
input_ids: [B, prompt_len]
logits:    [B, prompt_len, vocab_size]
cache_k:   [B, heads, prompt_len, head_dim]
cache_v:   [B, heads, prompt_len, head_dim]
```

为什么 prefill 可以并行？

- prompt 中所有 token 已经已知。
- causal mask 保证每个位置只能看自己和左边历史。
- 模型可以一次算出所有 prompt 位置的 hidden state 和 logits。

为什么 TTFT 常和 prefill 强相关？

- 首 token 返回前，prompt 必须完成 tokenization、排队、prefill、采样。
- prompt 越长，prefill 的 attention 计算和 KV cache 写入越重。

### 3.2 decode：每轮只推进一个新 token

decode 的输入通常只有上一轮生成的新 token：

```text
new_token: [B, 1]
old_cache: [B, heads, cache_len, head_dim]
new_cache: [B, heads, cache_len + 1, head_dim]
logits:    [B, 1, vocab_size]
```

为什么不能一次并行生成未来所有 token？

- 第 `t+1` 个输出依赖第 `t` 个输出。
- 第 `t` 个 token 选出来之前，未来上下文并不存在。
- 所以自回归生成天然是循环：forward 一次，选一个 token。

### 3.3 Q/K/V：attention 里的三个角色

在 self-attention 里，同一个 token 的 hidden state 会被三个不同线性层投影成 `Q/K/V`：

```text
hidden_states
-> q_proj -> Q
-> k_proj -> K
-> v_proj -> V
```

可以用“检索系统”来理解：

```text
Q = Query，查询词：当前 token 想问“我应该关注谁？”
K = Key，索引标签：每个 token 对外展示“你可以用我来匹配。”
V = Value，实际内容：如果被关注，真正被聚合的信息。
```

attention 的核心流程是：

```text
scores  = Q @ K^T / sqrt(head_dim)
weights = softmax(scores)
context = weights @ V
```

对应形状：

```text
Q:       [B, heads, q_len, head_dim]
K:       [B, heads, k_len, head_dim]
V:       [B, heads, k_len, head_dim]
scores:  [B, heads, q_len, k_len]
weights: [B, heads, q_len, k_len]
context: [B, heads, q_len, head_dim]
```

直觉上：`Q` 和所有 `K` 算相似度，得到当前 token 对历史 token 的注意力权重；再用这些权重对 `V` 加权求和，得到融合了上下文信息的新表示。

### 3.4 KV cache：用显存换时间

生成新 token 时：

- 新 token 的 `Q/K/V` 必须现算。
- 历史 token 的 `K/V` 不需要重算，可以从 cache 读取。
- 新 token 会把自己的 `K/V` 追加进 cache，供后续 token 使用。

为什么只缓存 `K/V`，不缓存 `Q`？

```text
Q 表示“当前 token 要去查谁”，每一步都会有新的当前 token，所以 Q 每步都不同。
K/V 表示“历史 token 可被匹配的索引和实际内容”，历史 token 一旦算过，后续不会变化。
```

这就是 KV cache 的本质：

```text
不缓存：每生成一个 token，都重复计算 prompt + 已生成 token 的历史 K/V。
使用 cache：历史 K/V 只算一次，后续每步读取 cache，只为当前 token 新算 Q/K/V。
```

prefill 和 decode 中 cache 的变化：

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

注意：有了 KV cache，不代表不做 attention。attention 仍然发生，只是 `K/V` 来自 cache，而不是每步重算整段历史。

KV cache 的代价是显存。简化估算：

```text
KV cache bytes
≈ 2 * batch * layers * heads * seq_len * head_dim * bytes_per_element
```

因为 `heads * head_dim = hidden_size`，也可以粗略记成：

```text
≈ 2 * batch * layers * seq_len * hidden_size * bytes_per_element
```

真实系统还会受到 GQA/MQA、PagedAttention、prefix cache、tensor parallel、量化格式影响，但核心趋势不变：

```text
上下文越长、并发越高、层数越多，KV cache 越吃显存。
```

### 3.4 sampling：把 logits 变成真实 token

模型输出的是分数，不是文本：

```text
next_token_logits: [B, vocab_size]
```

sampling 负责从候选 token 中选一个：

- `greedy`：直接取分数最高的 token，稳定但可能死板。
- `temperature`：调节分布尖锐程度。
- `top-k`：只在前 k 个候选中采样。
- `top-p`：只在累计概率达到 p 的候选集合中采样。

采样不改变模型参数，只改变“如何从 logits 选 token”。

## 4. prefill 和 decode 的关键差异

| 对比项 | prefill | decode |
| --- | --- | --- |
| 输入长度 | 整段 prompt，通常较长 | 1 个新 token |
| 是否并行 | prompt 内部可并行 | token 间必须串行 |
| cache 行为 | 批量写入初始 K/V | 每步追加新 K/V |
| 主要影响 | 首 token 延迟 TTFT | 后续 token 间隔 TPOT / ITL |
| 常见瓶颈 | 长上下文 attention、排队、显存分配 | 小 batch GPU 利用率、cache 读写、调度 |

你要记住一句话：

```text
prefill 决定“首 token 何时出来”，decode 决定“后面吐 token 有多快”。
```

## 5. 最小代码示例

配套脚本：

- [learning_plan/code/task05_min_llm_prefill_decode_kvcache.py](C:/xuexi/llm/learning_plan/code/task05_min_llm_prefill_decode_kvcache.py)

这个脚本手写了一个极小的 decoder-only 推理循环，包含：

- token embedding + position embedding
- 多头 Q/K/V
- causal prefill
- 单 token decode
- KV cache 追加
- greedy sampling

运行：

```powershell
python learning_plan\code\task05_min_llm_prefill_decode_kvcache.py
```

重点观察：

```text
prefill_logits.shape = [B, prompt_len, V]
prefill_cache_k.shape = [B, heads, prompt_len, head_dim]
decode_logits.shape = [B, 1, V]
cache_len 每轮 +1
```

## 6. 你必须能讲出的 60 秒版本

```text
LLM 推理先把 prompt tokenization 成 input_ids。模型先做 prefill，一次性处理完整 prompt，并为每层 attention 建立历史 K/V cache。第一个输出 token 来自 prefill 最后一个位置的 logits。之后进入 decode 循环，每轮只输入上一轮生成的 1 个 token，计算它的 Q/K/V，把新的 K/V 追加进 cache，再用 logits 通过 greedy、top-k、top-p 等策略选出下一个 token。KV cache 避免重复计算历史 K/V，所以更快；但 cache 长度随上下文增长，所以会消耗显存。
```

## 7. 常见误区

- 把 prefill 和 decode 混成同一个阶段：错误。prefill 是长序列并行，decode 是逐 token 循环。
- 以为第一个输出 token 来自 decode：不准确。通常首 token 来自 prefill 的最后位置 logits。
- 以为有 KV cache 就不需要 attention：错误。attention 仍然发生，只是复用历史 K/V。
- 以为 KV cache 是免费加速：错误。它用显存换时间。
- 只看 tokens/s 不看 TTFT：错误。首 token 延迟和后续吞吐是不同问题。
- 把 sampling 当训练：错误。sampling 是推理阶段从 logits 选 token 的策略。

## 8. 自测题

1. 为什么 prefill 可以一次处理完整 prompt？
2. 为什么 decode 不能提前并行生成未来所有 token？
3. 第一个输出 token 来自哪一个 logits？
4. KV cache 里缓存的是 token id、hidden state，还是 K/V？
5. `cache_k.shape = [B, heads, T, head_dim]` 中 `T` 增长会带来什么代价？
6. 为什么上下文长度会影响 TTFT，也会影响 decode 阶段的 cache 读取？
7. greedy、temperature、top-k、top-p 发生在推理链路的哪一步？
8. 如果一个请求 prompt 很长但只输出 1 个 token，主要压力在哪个阶段？
9. 如果 prompt 很短但输出很长，主要压力在哪个阶段？

## 9. 完成标准

你完成本任务的标准是：

- 能顺着 `tokenizer -> prefill -> first sampling -> decode loop -> detokenizer` 讲完整链路。
- 能解释 `prefill_logits[:, -1, :]` 为什么产生第一个输出 token。
- 能说清 KV cache 的形状、收益和显存代价。
- 能手写一个最小 prefill/decode 循环，并看到 cache 长度逐步增长。
- 能自然衔接到下一任务：多请求 serving、continuous batching、KV cache manager、TTFT/TPOT/tokens/s。

## 10. 推荐材料

必读：

- Hugging Face Tokenization: https://huggingface.co/learn/llm-course/chapter2/4
- Hugging Face Generation Strategies: https://huggingface.co/docs/transformers/main/en/generation_strategies
- vLLM Architecture Overview: https://docs.vllm.ai/en/latest/design/arch_overview/

阅读要求：

- tokenizer 材料只抓住：字符串如何变成 token ids。
- generation 材料只抓住：logits 如何通过解码策略变成 token。
- vLLM 架构材料只抓住：prefill、decode、KV cache 在 serving engine 中分别对应什么阶段。
