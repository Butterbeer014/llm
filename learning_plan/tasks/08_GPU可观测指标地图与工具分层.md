# 任务 08：GPU 可观测指标地图与工具分层

## 1. 任务目标

- 这次学习结束后，你应该能把服务层指标、框架/operator 层指标、GPU 硬件层指标放到正确层级。
- 你应该能解释 PyTorch profiler、Nsight Systems、Nsight Compute、DCGM Exporter 分别主要回答什么问题。
- 你应该能初步判断 `GPU utilization`、`SM utilization`、`HBM bandwidth`、`GPU memory used`、`PCIe/NVLink throughput` 分别指向什么现象。
- 你应该能用时间对齐的方式，把 `TTFT/TPOT/tokens/s/queue time` 和 GPU 指标联系起来。

## 2. 你要先回答的问题

- 这个任务在整个学习路线里解决什么问题？
  - 它解决“已经能看 PyTorch profiler，但还不知道 GPU 硬件指标如何和服务指标一起解释”的问题。
- 它和上一个任务、下一个任务怎么衔接？
  - 上一个任务 07 讲的是 PyTorch operator、CUDA activity、同步点和 timeline。
  - 这个任务 08 讲的是：把 profiler 结果继续下钻或旁路对齐到 GPU 硬件指标和生产监控指标。
  - 下一个任务会进入一次完整排障复盘：给一个现象，从服务指标、框架指标、GPU 指标逐层推断可能原因。

## 3. 必须掌握的知识点

这一节不能只写“要记住什么”，还必须写清楚“为什么这么说”。

### 3.1 核心概念与理论支撑

#### 知识点 1：指标必须分层，否则容易把结果和原因混在一起

- 结论：
  - `TTFT`、`TPOT`、`tokens/s`、`queue time` 属于服务/应用层结果。
  - operator latency、kernel time、CPU thread、memcpy 属于框架/operator/timeline 层。
  - SM utilization、HBM bandwidth、显存、功耗、温度、NVLink/PCIe 属于 GPU 硬件层。
- 理论依据：
  - 上层指标描述用户看到的结果，下层指标解释结果背后的计算和资源状态。
  - 如果不分层，就容易看到 `TTFT 高` 以后直接误判为 GPU 慢。
- 材料支撑：
  - 工程共识：性能排障需要从应用层、框架层、硬件层建立因果链。
- 学习要求：
  - 你必须能把一个指标归类到正确层级。
  - 你必须能区分“现象指标”和“原因指标”。

#### 知识点 2：PyTorch profiler、Nsight Systems、Nsight Compute、DCGM Exporter 看的是不同层

- 结论：
  - PyTorch profiler 主要看 PyTorch operator、CPU/CUDA activity 和框架内代码阶段。
  - Nsight Systems 主要看整体 CPU/GPU timeline、同步、memcpy、kernel launch 间隔。
  - Nsight Compute 主要看单个 CUDA kernel 内部是否 compute-bound、memory-bound、occupancy 如何。
  - DCGM Exporter 主要看生产环境里 GPU 利用率、显存、功耗、温度、错误等长期指标。
- 理论依据：
  - 没有一个工具能在所有粒度上同时给出最合适答案。
  - 工具分层能避免用生产监控指标解释 kernel 细节，或用 kernel 报告解释服务排队。
- 材料支撑：
  - 官方文档：PyTorch profiler、NVIDIA Nsight Systems、NVIDIA Nsight Compute、NVIDIA DCGM Exporter。
- 学习要求：
  - 你必须能根据问题选择工具。
  - 你必须知道 DCGM 适合长期监控，不适合单 kernel 微观分析。

#### 知识点 3：`GPU utilization` 不等于“GPU 算力是否吃满”

- 结论：
  - GPU utilization 常表示 GPU 是否有工作在跑，但不直接说明 Tensor Core、SM 或 HBM 是否成为瓶颈。
  - GPU utilization 高但 tokens/s 低，可能是 memory-bound、通信瓶颈、batch 形状差、kernel 效率低。
  - GPU utilization 低但 queue time 高，可能是 CPU scheduler、tokenizer、限流、同步或 batch 策略问题。
- 理论依据：
  - GPU 上有不同资源：计算单元、Tensor Core、显存带宽、L2、互联、显存容量。
  - 单一利用率指标无法描述所有资源状态。
- 材料支撑：
  - GPU 性能分析工程共识：需要结合 SM、Tensor Core、HBM、显存和 timeline 解释。
- 学习要求：
  - 你必须停止把 `GPU utilization` 当成万能答案。
  - 你必须能提出至少三个“GPU utilization 高但系统慢”的可能原因。

#### 知识点 4：`SM utilization` 和 `HBM bandwidth` 常用于初步区分 compute-bound 与 memory-bound

- 结论：
  - SM utilization 高、HBM bandwidth 不高，可能更偏 compute-bound。
  - HBM bandwidth 高、SM 或 Tensor Core 没吃满，可能更偏 memory-bound。
  - LLM decode 阶段常常更容易受 KV cache 读写和显存带宽影响。
- 理论依据：
  - 算子性能取决于计算量和内存访问量的比例。
  - attention、KV cache、embedding、采样等阶段的访存特征不同。
- 材料支撑：
  - GPU 性能分析工程共识。
  - FlashAttention 的 IO-aware 思想：减少 HBM 读写可以显著影响 attention 性能。
- 学习要求：
  - 你必须能用“计算瓶颈”和“带宽瓶颈”这两个维度做第一轮判断。

#### 知识点 5：显存占用要和参数、activation、KV cache、batch/seq_len 关联解释

- 结论：
  - 训练显存主要来自参数、activation、梯度、优化器状态。
  - 推理显存主要来自参数、KV cache 和临时计算缓存。
  - 推理中上下文越长、并发越高，KV cache 占用越明显。
- 理论依据：
  - 不同阶段保存的数据不同。
  - KV cache 随请求数、层数、head 数、head dim、序列长度增长。
- 材料支撑：
  - 深度学习工程共识：训练和推理的显存构成不同。
  - vLLM/SGLang 架构文档：cache 管理是 serving 框架核心组件。
- 学习要求：
  - 你必须能解释为什么同一个模型在高并发长上下文推理时显存压力会上升。

#### 知识点 6：时间对齐是排障的基本动作

- 结论：
  - 只看单个指标的平均值不够，要把服务指标和 GPU 指标按时间窗口对齐。
  - 当 `TTFT`、`TPOT` 或 `queue time` 抖动时，要看同一时间段的 GPU utilization、SM、HBM、显存、CPU/timeline 是否也变化。
- 理论依据：
  - 性能问题往往是阶段性和突发性的，平均值会掩盖局部瓶颈。
  - 时间对齐能帮助建立“上层现象 -> 下层资源状态”的证据链。
- 材料支撑：
  - 生产监控工程共识：跨层指标需要统一时间轴。
- 学习要求：
  - 你必须能用一张时间表把服务指标和 GPU 指标放在一起读。

### 3.2 哪些内容属于“默认正确的基础真理”

- 性能指标需要分层解释：工程共识
- 单个工具不能覆盖所有观测粒度：工程共识
- GPU utilization 不能代表所有 GPU 资源是否充分利用：工程共识
- SM/HBM 可用于初步判断计算瓶颈和带宽瓶颈：GPU 性能分析共识
- 推理 KV cache 会随并发和上下文长度消耗显存：LLM serving 工程共识
- 时间对齐是跨层排障的基础动作：生产监控工程共识

### 3.3 你必须能自己讲清楚的话

```text
做 GPU 可观测不能只看一个 GPU utilization。TTFT、TPOT、tokens/s 是服务层结果；PyTorch profiler 和 Nsight Systems 帮我看 operator、kernel、CPU/GPU timeline；Nsight Compute 看单个 kernel 的计算和访存瓶颈；DCGM Exporter 看生产环境中的 GPU 利用率、显存、功耗、温度等长期指标。真正排障时，要把这些指标按时间对齐，判断瓶颈是在排队、CPU 调度、GPU kernel、显存带宽、通信还是显存容量。
```

### 3.4 常见误区

- 误区 1：GPU utilization 高就说明系统已经最优
  - 不对。可能只是 GPU 忙，但忙在低效 kernel、显存带宽或通信等待上。
- 误区 2：GPU utilization 低就说明没有请求
  - 不对。可能有请求排队，但 CPU scheduler、tokenizer、网络或同步点没把工作喂给 GPU。
- 误区 3：显存没爆就不用看显存
  - 不对。显存压力会影响并发、cache 命中、preemption 和 recompute。
- 误区 4：Nsight Compute 能回答所有线上性能问题
  - 不对。它适合单 kernel 深挖，不适合替代服务指标和生产监控。

## 4. 推荐材料

### 4.1 必读

- Nsight Systems User Guide
  - https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- Nsight Compute Profiling Guide
  - https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- DCGM Exporter
  - https://docs.nvidia.com/datacenter/dcgm/latest/gpu-telemetry/dcgm-exporter.html

### 4.2 选读

- vLLM Metrics
  - https://docs.vllm.ai/en/stable/design/metrics/
- SGLang Observability
  - https://docs.sglang.io/docs/advanced_features/observability
- FlashAttention
  - https://arxiv.org/abs/2205.14135

### 4.3 阅读要求

- Nsight Systems：重点知道它看整体 timeline、CPU/GPU 协同、memcpy、同步和 kernel launch。
- Nsight Compute：重点知道它看单个 kernel 内部指标，比如 occupancy、访存、计算利用。
- DCGM Exporter：重点知道它对接 Prometheus/Grafana，适合生产 GPU 指标长期采集。
- vLLM/SGLang metrics：重点看服务指标如何和 GPU 指标同一时间轴对齐。

## 5. 最小代码示例

配套脚本路径：

- [learning_plan/code/task08_gpu_observability_alignment_demo.py](C:/xuexi/llm/learning_plan/code/task08_gpu_observability_alignment_demo.py)

核心代码如下：

```python
for row in timeline:
    diagnosis = diagnose(row)
    print(row["time"], row["ttft_ms"], row["gpu_util"], row["hbm_bw"], diagnosis)
```

这个脚本不依赖 NVIDIA GPU。它用模拟数据练习“服务指标和 GPU 指标按时间对齐”的分析方法。

## 6. 你要观察什么

- 输入是什么？
  - 每个时间窗口里的服务指标和 GPU 指标。
- 中间发生了什么？
  - 按时间窗口把 `TTFT/TPOT/tokens/s/queue_time` 和 `gpu_util/sm_util/hbm_bw/gpu_mem` 放在一起。
  - 根据规则输出初步诊断。
- 输出是什么？
  - 每个时间窗口的指标摘要。
  - 一个可能瓶颈判断。
- 哪些变量最关键？
  - `ttft_ms`
  - `tpot_ms`
  - `tokens_per_s`
  - `queue_time_ms`
  - `gpu_util`
  - `sm_util`
  - `hbm_bw`
  - `gpu_mem`

## 7. 学完后自测

1. PyTorch profiler、Nsight Systems、Nsight Compute、DCGM Exporter 分别看哪一层？
2. 为什么不能只看 GPU utilization？
3. GPU utilization 高但 tokens/s 低，可能有哪些原因？
4. GPU utilization 低但 queue time 高，可能有哪些原因？
5. 为什么服务指标和 GPU 指标必须按时间对齐？

## 8. 完成标准

- 能口头解释：
  - 你能把服务层、框架/operator 层、GPU 硬件层指标放到同一张地图上。
- 能手写最小代码：
  - 你能写一个时间对齐的小表，并对每个时间窗口给出初步诊断。
- 能指出常见错误：
  - 你能指出只看 GPU utilization、只看平均值、混淆工具层级的错误。

## 9. 后续衔接

- 学完这个，下一步进入：
  - 性能现象复盘
  - TTFT 高的排查路径
  - TPOT 高的排查路径
  - GPU 利用率高/低的分层解释
