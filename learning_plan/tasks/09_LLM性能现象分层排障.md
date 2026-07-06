# 任务 09：LLM 性能现象分层排障

## 1. 任务目标

- 这次学习结束后，你应该能针对 `TTFT 高`、`TPOT 高`、`tokens/s 低`、`GPU 利用率异常` 给出分层排查路径。
- 你应该能从服务层指标开始，逐步下钻到框架调度、operator/timeline、GPU 硬件指标。
- 你应该能区分“可能原因”和“验证动作”，避免看到一个指标就直接下结论。
- 你应该能把前面 8 个任务串成一个最小可用的排障心智模型。

## 2. 你要先回答的问题

- 这个任务在整个学习路线里解决什么问题？
  - 它解决“已经认识各类指标和工具，但还不会把它们组织成排查动作”的问题。
- 它和上一个任务、下一个任务怎么衔接？
  - 上一个任务 08 讲的是 GPU 指标地图与工具分层。
  - 这个任务 09 讲的是：给定具体性能现象，如何按层级提出假设并选择验证指标。
  - 下一个任务可以进入最终验收复盘：把训练、推理、serving、profiling、GPU 可观测串成 3-5 分钟口述版。

## 3. 必须掌握的知识点

这一节不能只写“要记住什么”，还必须写清楚“为什么这么说”。

### 3.1 核心概念与理论支撑

#### 知识点 1：排障从现象开始，但不能停在现象

- 结论：
  - `TTFT 高`、`TPOT 高`、`tokens/s 低`、`GPU utilization 异常` 都只是现象。
  - 你必须继续追问：发生在哪个阶段、影响哪些请求、同一时间哪些底层指标变化。
- 理论依据：
  - 同一个现象可能由多个层级引起。
  - 例如 TTFT 高可能来自排队、prefill、prefix cache、冷启动、CPU 调度，也可能是 GPU 侧计算慢。
- 材料支撑：
  - 生产性能排障工程共识：现象指标需要和阶段、时间、资源状态绑定解释。
- 学习要求：
  - 你必须能把“观察到的现象”和“候选原因”分开说。

#### 知识点 2：`TTFT 高` 优先看排队和 prefill

- 结论：
  - TTFT 是从请求进入到首 token 返回的时间。
  - 它常受 queue time、tokenizer、scheduler、prefill 计算、prefix cache 命中、冷启动影响。
- 理论依据：
  - 首 token 返回前必须完成请求接入、tokenization、调度、prefill 和第一次采样。
  - decode 阶段的长期稳定速度更多影响 TPOT，而不是首 token 之前的等待。
- 材料支撑：
  - LLM serving 工程共识：TTFT 常用于衡量首 token 体验和 prefill/排队压力。
- 学习要求：
  - 你必须能列出 TTFT 高时的前 5 个检查项：queue time、prompt length、prefill latency、prefix cache hit、CPU scheduler/tokenizer。

#### 知识点 3：`TPOT 高` 优先看 decode、KV cache 和显存带宽

- 结论：
  - TPOT/ITL 衡量后续 token 之间的生成间隔。
  - 它常受 decode batch 形态、KV cache 读写、HBM bandwidth、kernel launch overhead、采样/后处理影响。
- 理论依据：
  - decode 阶段逐 token 推进，每一步都要读历史 KV cache 并写入新 K/V。
  - 当并发和上下文变长时，KV cache 访问和显存带宽压力会更明显。
- 材料支撑：
  - LLM serving 工程共识：decode 性能常和 KV cache、batching、显存带宽强相关。
- 学习要求：
  - 你必须能解释为什么 TPOT 高不应该优先怪 tokenizer。

#### 知识点 4：`tokens/s 低` 必须结合 GPU 利用率和请求形状解释

- 结论：
  - tokens/s 低可能是 GPU 没吃满，也可能是 GPU 很忙但忙得低效。
  - 需要同时看 GPU utilization、SM utilization、HBM bandwidth、batch size、输入/输出长度、并发数。
- 理论依据：
  - 吞吐由请求形状、调度策略、GPU kernel 效率、显存带宽、通信和 CPU 供给共同决定。
  - 只看 tokens/s 本身无法判断瓶颈层级。
- 材料支撑：
  - 性能分析工程共识：吞吐指标必须和资源利用率、工作负载形状结合。
- 学习要求：
  - 你必须能分别解释“tokens/s 低 + GPU 利用率高”和“tokens/s 低 + GPU 利用率低”。

#### 知识点 5：GPU 利用率异常要先问“GPU 在忙什么，还是没活干”

- 结论：
  - GPU utilization 高：继续看 SM、Tensor Core、HBM、通信、kernel 效率。
  - GPU utilization 低：继续看 queue time、CPU scheduler、tokenizer、DataLoader、同步点、batching 策略。
- 理论依据：
  - GPU utilization 只能说明 GPU 有工作或没有工作，不能说明工作是否高效。
  - 请求排队但 GPU 低利用时，常见问题是上游没有及时喂活，而不是 GPU 算力不足。
- 材料支撑：
  - GPU 性能分析工程共识。
- 学习要求：
  - 你必须能把“GPU 忙但慢”和“GPU 空但请求等”拆成两条排查路径。

#### 知识点 6：每个假设都要有验证动作

- 结论：
  - 好的排障不是列很多可能性，而是给每个可能性配一个验证指标或工具。
  - 例如“prefill 太重”要看 prompt length、prefill latency、TTFT 分解；“memory-bound”要看 HBM bandwidth、Nsight Compute、decode TPOT。
- 理论依据：
  - 没有验证动作的假设无法被排除，也无法指导下一步。
  - 排障本质是缩小候选集合，而不是一次猜中唯一原因。
- 材料支撑：
  - 生产排障工程共识：假设驱动、指标验证、逐层收敛。
- 学习要求：
  - 你必须养成“原因 + 证据 + 下一步工具”的表达方式。

### 3.2 哪些内容属于“默认正确的基础真理”

- 性能现象通常有多层候选原因：工程共识
- TTFT 更靠近排队和 prefill 体验：LLM serving 工程共识
- TPOT 更靠近 decode 和持续生成效率：LLM serving 工程共识
- tokens/s 必须结合请求形状和资源利用率解释：工程共识
- GPU utilization 需要结合 SM/HBM/显存/通信/timeline：GPU 性能分析共识
- 每个排障假设都应有验证动作：生产排障工程共识

### 3.3 你必须能自己讲清楚的话

```text
LLM 性能排障要先把现象分层。TTFT 高优先看排队、tokenizer、scheduler、prefill 和 prefix cache；TPOT 高优先看 decode batch、KV cache、HBM 带宽、kernel launch 和采样后处理；tokens/s 低要结合 GPU 利用率和请求形状；GPU 利用率高但慢要继续看 SM/HBM/通信/kernel，GPU 利用率低但排队要看 CPU、调度、同步和 batching。每个猜测都必须配验证指标或工具。
```

### 3.4 常见误区

- 误区 1：TTFT 高就一定是 GPU 慢
  - 不对。排队、tokenizer、scheduler、prompt 长度、prefix cache 未命中都可能导致 TTFT 高。
- 误区 2：TPOT 高就去优化 prefill
  - 不对。TPOT 更偏 decode 阶段，要优先看 KV cache、decode batch、HBM、kernel launch。
- 误区 3：tokens/s 低只看 GPU utilization
  - 不对。还要看请求形状、并发、SM/HBM、通信、CPU 供给和调度。
- 误区 4：列出很多原因就算完成排障
  - 不对。每个原因必须对应验证动作。

## 4. 推荐材料

### 4.1 必读

- vLLM Metrics
  - https://docs.vllm.ai/en/stable/design/metrics/
- SGLang Production Metrics
  - https://docs.sglang.io/docs/references/production_metrics
- Nsight Systems User Guide
  - https://docs.nvidia.com/nsight-systems/UserGuide/index.html

### 4.2 选读

- Nsight Compute Profiling Guide
  - https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- DCGM Exporter
  - https://docs.nvidia.com/datacenter/dcgm/latest/gpu-telemetry/dcgm-exporter.html
- vLLM Benchmark CLI
  - https://docs.vllm.ai/en/latest/benchmarking/cli/

### 4.3 阅读要求

- vLLM/SGLang metrics：重点看 latency、tokens、queue、cache 相关指标。
- Nsight Systems：重点看 CPU/GPU 时间线、同步、memcpy、空洞。
- Nsight Compute：只在怀疑具体 kernel 低效时深入。
- DCGM：用来验证同一时间段 GPU 利用率、显存、功耗、温度等长期指标。

## 5. 最小代码示例

配套脚本路径：

- [learning_plan/code/task09_llm_perf_troubleshooting_playbook.py](C:/xuexi/llm/learning_plan/code/task09_llm_perf_troubleshooting_playbook.py)

核心代码如下：

```python
case = {
    "ttft_ms": 950,
    "tpot_ms": 45,
    "queue_time_ms": 700,
    "gpu_util": 40,
}

for item in diagnose(case):
    print(item["hypothesis"], item["verify"])
```

这个脚本用模拟指标练习“现象 -> 候选原因 -> 验证动作”。

## 6. 你要观察什么

- 输入是什么？
  - 一个性能现象的指标快照。
- 中间发生了什么？
  - 规则根据 TTFT、TPOT、tokens/s、queue time、GPU/SM/HBM/显存等指标提出候选原因。
  - 每个候选原因都附带验证动作。
- 输出是什么？
  - 现象摘要。
  - 候选原因。
  - 下一步检查指标或工具。
- 哪些变量最关键？
  - `ttft_ms`
  - `tpot_ms`
  - `tokens_per_s`
  - `queue_time_ms`
  - `gpu_util`
  - `sm_util`
  - `hbm_bw`
  - `gpu_mem`
  - `cache_hit_rate`

## 7. 学完后自测

1. TTFT 高时，你的前三个检查项是什么？
2. TPOT 高时，为什么要优先看 decode 和 KV cache？
3. tokens/s 低但 GPU 利用率高，可能有哪些方向？
4. GPU 利用率低但 queue time 高，可能有哪些方向？
5. 为什么每个候选原因都必须有验证动作？

## 8. 完成标准

- 能口头解释：
  - 你能针对四类典型性能现象给出分层排查路径。
- 能手写最小代码：
  - 你能写一个简单规则，把指标快照映射到候选原因和验证动作。
- 能指出常见错误：
  - 你能指出把现象当根因、只看单指标、没有验证动作的错误。

## 9. 后续衔接

- 学完这个，下一步进入：
  - 两日学习总复盘
  - 3-5 分钟口述验收
  - 最小术语表查漏补缺
  - 后续两周深入路线
