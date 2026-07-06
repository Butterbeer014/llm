# 任务 06：vLLM 与 SGLang 请求路径和核心指标

## 1. 本任务要解决什么

任务 05 已经讲清楚了单个请求如何完成 `prefill -> decode -> KV cache`。这个任务只解决一个问题：

```text
很多请求同时进来时，推理框架怎样调度它们、合批它们、管理 KV cache，并产出 TTFT/TPOT/tokens/s 这些指标？
```

你要建立的主线是：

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

核心判断标准：你能把一个指标异常归因到 `排队`、`prefill`、`decode`、`KV cache`、`CPU 输出处理` 中的某一层，而不是只说“GPU 慢”。

## 2. 推理服务不是模型外面包一层 HTTP

单请求脚本关心：

```text
input_ids -> model.forward() -> logits -> token
```

生产推理框架关心：

```text
谁先进来？
谁能占用 KV cache？
哪些请求可以合成一个 batch？
prefill 和 decode 谁优先？
请求完成后资源何时释放？
怎样把 token 流式返回？
```

所以 vLLM/SGLang 这类框架的核心不是“把模型跑起来”，而是：

```text
在有限 GPU 显存和计算能力下，让大量长短不一的请求稳定、高吞吐、低延迟地跑起来。
```

## 3. 一个请求在 serving engine 里的真实路径

| 阶段 | 主要职责 | 常见瓶颈 | 对应指标 |
| --- | --- | --- | --- |
| API server | 接收请求、鉴权、协议处理、stream 输出 | 网络、HTTP、Python/运行时开销 | request latency |
| tokenizer | 文本转 token ids | CPU、长 prompt、模板拼接 | tokenization time |
| waiting queue | 请求等待调度 | 并发过高、GPU 忙、KV 不足 | queue time |
| scheduler admission | 决定哪些请求可以运行 | 调度策略、资源限制 | queue time / TTFT |
| KV cache manager | 分配、复用、释放 KV cache | 显存不足、碎片、抢占、重算 | cache usage / preemption |
| prefill | 处理完整 prompt，产出首 token 所需 logits | 长 prompt、attention、显存写入 | TTFT |
| decode | 每轮生成后续 token | 小 batch、cache 读写、GPU 利用率 | TPOT / ITL |
| detokenizer | token ids 转文本片段 | CPU、流式拼接 | stream latency |

你要记住一个关键差异：

```text
prefill 更像长序列大计算；
decode 更像大量请求一起做短步循环。
```

## 4. Scheduler 的最小心智模型

一个极简 scheduler 每轮做这些事：

```text
1. 接收新到达请求，放入 waiting queue
2. 检查 KV cache 预算，决定哪些请求可以 admission
3. 把 admitted 请求送去 prefill
4. prefill 完成后返回首 token，并把请求放入 decode 池
5. 从 decode 池动态选一批请求，一起生成下一个 token
6. 请求完成后释放 KV cache
```

这就是 serving 系统的核心循环。真实框架会更复杂，例如 chunked prefill、prefix cache、优先级、抢占、speculative decoding、PD disaggregation，但底层问题仍然是：

```text
算力怎么分配？
KV cache 怎么分配？
请求怎么合批？
延迟和吞吐怎么平衡？
```

## 5. Continuous batching：动态合批，不是训练 batch

训练里的 batch 通常是固定的：

```text
同一批样本一起开始，一起结束。
```

在线推理里的请求长度不同、到达时间不同、结束时间不同。如果固定 batch，会出现两个问题：

- 短请求结束后还要等长请求，浪费 batch 槽位。
- 新请求必须等当前 batch 完整结束，TTFT 变差。

continuous batching 的核心是：

```text
每个调度步都可以加入新请求、移出完成请求，让当前 decode batch 动态变化。
```

你要特别关注 decode 阶段。单个请求 decode 每次只算 1 个 token，GPU 很容易吃不满；把多个请求的 decode step 合成 batch，才能提高吞吐。

## 6. KV cache manager：显存里的调度约束

KV cache 不只是模型优化技巧，也是 serving 系统里的资源约束。

一个请求运行时至少要占用：

```text
prompt tokens 的 KV cache
已进入 decode 的输出 tokens 的 KV cache
```

简化估算：

```text
KV cache bytes
≈ 2 * layers * active_tokens * hidden_size * bytes_per_element
```

其中 `active_tokens` 会随着并发和上下文长度增长。

所以当系统压力升高时，可能不是算力先满，而是 KV cache 先满。结果通常是：

- 新请求不能 admission，只能继续排队。
- 已运行请求可能被 preempt，之后再 recompute。
- 长上下文请求挤占短请求并发空间。
- prefix cache 命中率会显著影响实际吞吐。

vLLM 的 `PagedAttention`、SGLang 的 `RadixAttention/prefix caching` 都是在这个问题域里做系统优化：减少浪费、提高复用、降低长上下文和共享前缀带来的 cache 压力。

## 7. 指标必须和阶段绑定

| 指标 | 看什么 | 更常指向哪里 |
| --- | --- | --- |
| `queue time` | 请求开始执行前等了多久 | admission、并发、KV cache、调度 |
| `TTFT` | 从请求进入到首 token 返回 | queue + tokenization + prefill + first sampling |
| `TPOT / ITL` | 后续 token 间隔 | decode batch、KV cache 读写、GPU 利用率 |
| `tokens/s` | token 级吞吐 | decode 合批、GPU 吞吐、输出长度 |
| `QPS` | 请求级吞吐 | 请求长度分布、并发、完成速度 |
| `cache usage` | KV cache 占用 | 上下文长度、并发、prefix cache |

不要把这些指标混成一个“快/慢”：

- `QPS` 高，不代表长文本生成快。
- `tokens/s` 高，不代表首 token 快。
- `TTFT` 高，不一定是 decode 慢，可能是排队或 prefill 慢。
- `TPOT` 高，不一定是 prompt 长，可能是 decode batch 太小或 cache 读写压力大。

## 8. vLLM 和 SGLang 先抓关键词

你现在不需要深入源码，但要知道它们都在解决高并发 LLM serving。

vLLM 常见关键词：

- `PagedAttention`：把 KV cache 分页管理，降低连续大块内存管理压力。
- `continuous batching`：动态合批，提高在线推理吞吐。
- `KV cache manager`：管理 cache 分配、释放、抢占。
- `OpenAI-compatible server`：对外提供兼容 OpenAI 风格的 API。

SGLang 常见关键词：

- `RadixAttention`：围绕共享前缀复用 KV cache。
- `prefix caching`：相同或相似前缀请求复用已计算 cache。
- `HiCache`：更复杂的 cache 层级和迁移能力。
- `PD disaggregation`：prefill 和 decode 分离部署/调度的系统形态。

一句话区分：

```text
vLLM 先抓 PagedAttention + continuous batching；
SGLang 先抓 prefix reuse + RadixAttention + 更激进的 serving 编排。
```

## 9. 最小代码示例

配套脚本：

- [learning_plan/code/task06_continuous_batching_and_metrics_demo.py](C:/xuexi/llm/learning_plan/code/task06_continuous_batching_and_metrics_demo.py)

这个脚本模拟一个极小 serving engine：

- 请求按 `arrival_time` 到达。
- scheduler 根据 `max_kv_tokens` 决定能否 admission。
- prefill 需要消耗多个调度 tick。
- prefill 完成后产出首 token。
- decode 阶段最多同时处理 `max_decode_batch_size` 个请求。
- 请求完成后释放 KV cache。

运行：

```powershell
python learning_plan\code\task06_continuous_batching_and_metrics_demo.py
```

重点观察：

```text
waiting 为什么增长？
admitted 为什么受 max_kv_tokens 限制？
prefill 为什么影响 first_token_time？
decode_batch 为什么每轮变化？
completed 后 kv_used 为什么下降？
TTFT、TPOT、tokens/s、QPS 分别怎么计算？
```

## 10. 你必须能讲出的 60 秒版本

```text
LLM serving 框架不是简单 HTTP 包装，而是一个调度系统。请求进入 API server 和 tokenizer 后，会进入 waiting queue。scheduler 根据 GPU 计算资源和 KV cache 预算决定哪些请求 admission。请求先做 prefill，处理完整 prompt 并产出首 token；之后进入 decode 池，框架用 continuous batching 在每个调度步动态选择多个请求一起生成下一个 token。请求完成后释放 KV cache。看指标时，queue time 指向排队和资源限制，TTFT 主要覆盖排队和 prefill，TPOT/ITL 主要覆盖 decode，tokens/s 看 token 吞吐，QPS 看请求吞吐。
```

## 11. 常见误区

- 把 serving 当成单请求脚本：错误。关键在多请求调度、合批和资源管理。
- 只看 QPS 判断系统快慢：错误。QPS 不说明 TTFT、TPOT 和长输出体验。
- 把 continuous batching 当固定 batch：错误。它是动态加入和移出请求。
- 忽略 KV cache：错误。高并发时显存和 cache 管理可能比算力更早成为瓶颈。
- 把 TTFT 和 TPOT 混为一谈：错误。TTFT 更靠近排队和 prefill，TPOT 更靠近 decode。
- 认为 vLLM/SGLang 只是 API server：错误。它们的核心价值在 serving engine。

## 12. 自测题

1. 一个请求从 API server 到首 token 返回，经过哪些阶段？
2. 为什么 prefill 和 decode 在 scheduler 里通常要分开看？
3. continuous batching 解决固定 batch 的什么问题？
4. KV cache 满了时，新请求会发生什么？
5. 长 prompt 短输出主要压哪个阶段？
6. 短 prompt 长输出主要压哪个阶段？
7. `TTFT` 高但 `TPOT` 正常，优先怀疑哪些环节？
8. `TPOT` 高但 `TTFT` 正常，优先怀疑哪些环节？
9. `tokens/s` 和 `QPS` 为什么不能互相替代？
10. vLLM 和 SGLang 各自先记住哪些系统关键词？

## 13. 完成标准

你完成本任务的标准是：

- 能从 `API request` 一路讲到 `stream token` 和 `release KV cache`。
- 能解释 scheduler 为什么要同时考虑计算、batch 和 KV cache。
- 能看懂 `queue time`、`TTFT`、`TPOT`、`tokens/s`、`QPS` 分别对应哪个阶段。
- 能手写或读懂一个最小 continuous batching 调度循环。
- 能自然衔接到下一任务：当这些指标异常时，如何用 profiler 进入 operator/kernel/timeline 层定位。

## 14. 推荐材料

必读：

- vLLM Architecture Overview: https://docs.vllm.ai/en/latest/design/arch_overview/
- vLLM Metrics: https://docs.vllm.ai/en/stable/design/metrics/
- SGLang Production Metrics: https://docs.sglang.io/docs/references/production_metrics

阅读要求：

- vLLM 架构材料重点看 engine、scheduler、worker、KV cache。
- metrics 材料重点看 TTFT、ITL/TPOT、tokens/s、queue 这些指标如何分层。
- SGLang 材料重点看 prefix cache/RadixAttention 对共享前缀和 cache 复用的价值。
