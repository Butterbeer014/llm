# 大模型训练推理基础与 GPU 可观测两日学习方案

日期：2026-07-02

适用背景：即将进入云厂商 GPU 可观测方向，组内关注“算子真正跑在显卡上的效率”。你此前没有系统的大模型训练/推理经验，因此本方案不追求两天内训练大模型或吃透所有框架，而是用两天建立完整链路心智模型：从一次训练 step 或一次推理请求，理解到数据、模型、框架、调度、算子、CUDA kernel、GPU 指标之间的关系。

## 0. 两天学习总目标

两天结束后，你应该能做到：

- 用自己的话解释训练完整流程：数据、token、forward、loss、backward、optimizer、checkpoint。
- 用自己的话解释推理完整流程：prompt、tokenizer、prefill、decode、KV cache、sampling、streaming。
- 能区分训练和推理：训练会做 forward、loss、backward、optimizer step；推理通常只做 forward，不更新参数。
- 能看懂 PyTorch 最小训练代码，知道 `Tensor`、`nn.Module`、`DataLoader`、`autograd`、`optimizer` 分别做什么。
- 能知道 vLLM 和 SGLang 主要是推理/serving 框架，不是训练框架。
- 能讲清 vLLM 的 API server、scheduler、KV cache manager、GPU worker 的大致职责。
- 能知道 SGLang 的 RadixAttention、prefix caching、HiCache、PD disaggregation 解决什么问题。
- 能把 TTFT、TPOT、tokens/s、QPS、queue time、GPU utilization、SM utilization、HBM bandwidth、显存占用这些指标放到正确层级。
- 能说出 PyTorch profiler、Nsight Systems、Nsight Compute、DCGM Exporter 分别看哪一层。

两天的主线：

```text
第 1 天：模型怎么被训练出来
  -> 基础术语
  -> PyTorch
  -> forward/loss/backward/optimizer
  -> profiler 入门

第 2 天：训练好的模型怎么高效跑起来
  -> tokenizer/Transformer/LLM 推理
  -> prefill/decode/KV cache
  -> vLLM/SGLang serving
  -> GPU 可观测指标
```

## 1. 先回答：PyTorch、vLLM、SGLang 有必要了解吗

有必要，但深度不同。

| 内容 | 优先级 | 两天内目标 | 为什么和 GPU 可观测相关 |
| --- | --- | --- | --- |
| PyTorch | P0 必须 | 能看懂训练 loop、forward/backward、tensor shape/dtype/device、torch.profiler 输出 | 训练和很多推理框架底层都绕不开 PyTorch 生态；operator 到 CUDA kernel 的映射是可观测的入口 |
| vLLM | P0 必须 | 能讲清请求从 API server 到 scheduler、KV cache、GPU worker 的路径；理解 prefill/decode、continuous batching、PagedAttention | 生产推理服务常见框架之一；指标、调度、KV cache 和 GPU 利用率强相关 |
| SGLang | P1 需要了解 | 能讲清它也是高性能推理框架，重点知道 RadixAttention、prefix caching、benchmark/profile、Prometheus metrics | 前沿推理系统经常会对比 vLLM/SGLang；prefix cache 和 PD disaggregation 对观测指标很有代表性 |
| Hugging Face Transformers | P1 轻量了解 | 知道 tokenizer/model/generate/config/checkpoint 是什么 | vLLM/SGLang 常加载 Hugging Face 格式模型；排障时经常遇到模型配置和 tokenizer 问题 |
| DeepSpeed、Megatron、FSDP | P2 暂时知道名字 | 知道它们偏大规模训练/分布式并行，不作为两天重点 | 入职后如果涉及训练集群再深入；现在容易被分布式细节淹没 |
| Triton、CUTLASS、NCCL、CUDA Graph | P2/P3 建立词汇表 | 知道它们分别和自定义 kernel、GEMM、通信、减少 launch overhead 有关 | 后续分析 kernel 级瓶颈时会逐步用到 |

最重要的不是背框架 API，而是形成这条链路：

```text
用户请求或训练 batch
  -> 框架调度与 batching
  -> 模型 forward/backward
  -> PyTorch operator 或推理框架 kernel
  -> CUDA kernel / memcpy / NCCL
  -> GPU SM、Tensor Core、HBM、PCIe/NVLink、显存占用等指标
```

## 2. 第 1 天：训练基础与 PyTorch

目标：先搞懂“模型怎么学会预测”，再知道 PyTorch 如何组织一次训练 step。

### 09:00-10:00：建立机器学习最小心智模型

必须掌握：

- 数据：模型从样本中学习规律。
- 参数：模型内部可被训练改变的数字。
- 预测：模型根据输入算出输出。
- loss：衡量预测错了多少。
- 梯度：告诉参数应该往哪个方向改。
- 学习率：每次改参数的步子有多大。
- batch：一次喂给模型的一小批样本。
- epoch：完整看完一遍训练数据。

要能讲清这句话：

```text
训练不是让模型背答案，而是让模型反复预测、计算错误、根据错误调整参数。
```

### 10:00-11:30：理解 forward、loss、backward、optimizer

核心概念：

- `forward`：前向传播，把输入送进模型，一层层计算，得到预测结果。
- `loss`：损失函数，衡量预测和正确答案的差距。
- `backward`：反向传播，根据 loss 计算每个参数的梯度。
- `optimizer.step()`：优化器根据梯度真正修改参数。
- `zero_grad()`：清空上一轮梯度，避免梯度累加影响本轮训练。

训练 loop 的最小结构：

```text
取一批数据
  -> forward 算预测
  -> loss 算错多少
  -> backward 算梯度
  -> optimizer.step 更新参数
  -> zero_grad 清理梯度
  -> 重复很多轮
```

你需要特别记住：

```text
训练时：forward + loss + backward + optimizer.step
推理时：通常只做 forward，不更新参数
```

### 13:30-15:00：PyTorch 基础

目标：知道训练程序如何组织，PyTorch 如何把模型计算交给 CPU/GPU。

必须掌握：

- `torch.Tensor` 的三个重要属性：`shape`、`dtype`、`device`。
- `requires_grad`：是否需要 autograd 跟踪梯度。
- `nn.Module`：模型结构。
- `Dataset/DataLoader`：数据喂入。
- `model.train()` 和 `model.eval()` 的区别。
- `torch.no_grad()` 或 `torch.inference_mode()`：推理时关闭梯度。
- CUDA 异步执行：CPU 发起 kernel launch 后不一定阻塞等待 GPU 完成。

推荐阅读：

- PyTorch Learn the Basics：https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- PyTorch Autograd Tutorial：https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html
- PyTorch Performance Tuning Guide：https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html

当天实践：

- 跑通一个最小 PyTorch 训练脚本。
- 打印每个 tensor 的 `shape`、`dtype`、`device`。
- 能解释每一行训练 loop 在做什么。
- 如果没有 GPU，先在 CPU 上跑通流程；GPU profiling 留到 Linux + NVIDIA GPU 环境完成。

### 15:00-16:20：从小模型过渡到 Transformer

目标：先建立 LLM 在“算什么”的直觉，不要求推导公式。

必须掌握：

- token：模型处理文本的基本单位。
- vocab：token 的词表。
- embedding：token id 到向量的映射。
- logits：模型输出的下一 token 原始分数。
- decoder-only Transformer：embedding -> N 层 Transformer block -> lm_head -> next token。
- Transformer block：RMSNorm/LayerNorm、QKV projection、attention、MLP、residual。
- attention 的形状概念：batch size、sequence length、hidden size、num heads、head dim。
- dtype：FP32、FP16、BF16、INT8、FP8 先知道含义，不深入量化细节。

推荐阅读：

- Transformer 原论文《Attention Is All You Need》只看摘要、图 1、Scaled Dot-Product Attention 公式：https://arxiv.org/abs/1706.03762
- FlashAttention 摘要，重点理解 IO-aware：减少 HBM 和 SRAM 之间的数据搬运：https://arxiv.org/abs/2205.14135

产出：

- 写下并能解释：LLM 每生成一个 token，本质是多层 Transformer 对当前上下文做一次 forward，最后从 logits 中采样下一个 token。

### 16:20-17:20：PyTorch profiler 和 operator 到 kernel 的关系

目标：知道如何从框架视角定位“时间花在哪些算子上”。

必须掌握：

- `torch.profiler` 可以采集 CPU activity 和 CUDA activity。
- profiler 输出中常见字段：self CPU time、CPU total、self CUDA time、CUDA total、CUDA memory。
- `record_function` 可以给代码块打标签，方便把业务阶段映射到 trace。
- PyTorch operator 不一定等于一个 CUDA kernel，一个 operator 可能展开成多个 kernel，也可能被融合。

推荐阅读：

- PyTorch Profiler recipe：https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- `torch.profiler` API 文档：https://docs.pytorch.org/docs/stable/profiler.html

重点观察：

- 哪些 operator CUDA time 最高？
- 是否出现大量很短的小 kernel？
- CPU launch 和 GPU kernel 之间有没有明显空洞？
- 是否有 `.item()`、`torch.cuda.synchronize()`、频繁 CPU/GPU copy 造成同步？
- 显存峰值是否和 batch size、sequence length、KV cache 或 activation 相关？

### 第 1 天验收

完成下面 6 个问题：

1. forward、loss、backward、optimizer 分别是什么意思？
2. 为什么训练需要 backward，但推理通常不需要？
3. `shape`、`dtype`、`device` 分别影响什么？
4. `model.train()` 和 `model.eval()` 有什么区别？
5. 为什么 GPU 时间线可能会出现空洞？
6. PyTorch operator 和 CUDA kernel 是一一对应的吗？

## 3. 第 2 天：LLM 推理、vLLM/SGLang 与 GPU 可观测

目标：搞懂“训练好的模型怎么高效跑起来”，并把 serving 指标和 GPU 指标连起来。

### 09:00-10:20：LLM 推理基础

必须掌握：

- prompt：用户输入。
- tokenizer：文本和 token id 之间的转换器。
- prefill：处理输入 prompt，生成初始 KV cache。
- decode：每轮生成一个或多个 token，反复读取/追加 KV cache。
- KV cache：缓存历史 token 的 K/V，避免每步重复计算历史上下文。
- sampling：从 logits 中选择下一个 token。
- temperature、top-p、top-k、max_tokens：常见生成参数。
- streaming：边生成边返回。

推理 loop 的最小结构：

```text
用户 prompt
  -> tokenizer 转 token
  -> 模型 forward
  -> 得到下一个 token 概率
  -> sampling 选出 token
  -> 加入上下文
  -> 继续 decode
  -> 直到结束
```

训练和推理对比：

| 维度 | 训练 | 推理 |
| --- | --- | --- |
| 目的 | 更新参数，让模型变好 | 使用固定参数生成结果 |
| 核心步骤 | forward、loss、backward、optimizer | tokenizer、forward、sampling、decode |
| 是否计算梯度 | 是 | 通常否 |
| 主要显存 | 参数、激活值、梯度、优化器状态 | 参数、KV cache、临时计算缓存 |
| 常见指标 | loss、step time、samples/s、tokens/s | TTFT、TPOT、tokens/s、QPS、显存、cache hit |

### 10:20-12:00：vLLM 推理框架

目标：理解现代 LLM serving 框架如何把多个请求高效喂给 GPU。

必须掌握：

- vLLM 是推理和 serving 框架，不是训练框架。
- OpenAI-compatible API server 接请求。
- tokenizer 把文本转 token。
- engine core 负责 scheduler、KV cache 管理、协调 GPU worker。
- GPU worker 加载权重并执行模型 forward。
- continuous batching：动态把不同请求合并执行，提高 GPU 利用率。
- PagedAttention：把 KV cache 分块管理，减少碎片，提高并发服务能力。
- prefix caching、chunked prefill、CUDA Graph、tensor parallel 先知道概念。

推荐阅读：

- vLLM 文档首页：https://docs.vllm.ai/
- vLLM Architecture Overview：https://docs.vllm.ai/en/latest/design/arch_overview/
- vLLM Metrics：https://docs.vllm.ai/en/stable/design/metrics/
- vLLM Benchmark CLI：https://docs.vllm.ai/en/latest/benchmarking/cli/

要建立的推理链路：

```text
HTTP request
  -> API server
  -> tokenizer
  -> scheduler 入队
  -> prefill batch
  -> 写入 KV cache
  -> decode loop
  -> sampling
  -> detokenizer / streaming response
```

岗位相关观察点：

- TTFT 高：可能是排队、prefill 太重、prefix cache 未命中、模型冷启动、CPU 调度慢。
- TPOT 高：可能是 decode batch 小、KV cache 读写瓶颈、GPU memory bandwidth、kernel launch overhead、采样或后处理慢。
- tokens/s 低但 GPU 利用率高：可能 memory-bound、通信瓶颈、batch 形状差、kernel 没吃满 Tensor Core。
- GPU 利用率低但请求排队：可能 CPU scheduler、tokenizer、网络、限流、batch 参数配置或同步问题。

### 13:30-14:50：SGLang 推理框架

目标：知道 SGLang 和 vLLM 都是生产推理框架，并理解它的代表性设计。

必须掌握：

- SGLang 也是高性能 LLM/VLM serving 框架，支持 OpenAI-compatible API。
- 它强调低延迟、高吞吐、RadixAttention、prefix caching、多 GPU 并行。
- RadixAttention 关注 prefix KV cache 复用：多个请求共享长前缀时，减少重复 prefill。
- HiCache 把 KV cache 扩展到 GPU memory、host memory、分布式存储等层级。
- PD disaggregation 把 prefill 和 decode 拆开部署，适合观察两类阶段不同瓶颈。
- SGLang 也提供 benchmark、profiling、Prometheus metrics。

推荐阅读：

- SGLang 文档首页：https://docs.sglang.io/
- SGLang Quickstart：https://docs.sglang.io/docs/get-started/quickstart
- SGLang Benchmark and Profiling：https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling
- SGLang Production Metrics：https://docs.sglang.io/docs/references/production_metrics
- SGLang Observability：https://docs.sglang.io/docs/advanced_features/observability

和 vLLM 对比时只记住：

| 维度 | vLLM | SGLang |
| --- | --- | --- |
| 定位 | 高吞吐 LLM serving 框架 | 高性能 LLM/VLM serving 框架 |
| 关键词 | PagedAttention、continuous batching、KV cache manager | RadixAttention、prefix cache、HiCache、PD disaggregation |
| 两天内重点 | 请求调度、KV cache、metrics、benchmark | prefix cache、profile/benchmark、metrics、PD 分离概念 |
| 学习深度 | 需要能讲清主流程 | 需要知道核心卖点和观测面 |

### 14:50-16:20：GPU 可观测指标地图

目标：把框架指标、profiler 结果、GPU 计数器放在同一张图里。

应用/服务层：

- QPS：每秒请求数。
- tokens/s：每秒生成 token 数，通常比 QPS 更能反映推理吞吐。
- TTFT：time to first token，首 token 延迟。
- TPOT/ITL：后续 token 生成间隔。
- E2E latency：端到端延迟。
- queue time：排队时间。
- running/waiting requests：运行中和等待中的请求数。
- cache hit rate：prefix/KV cache 命中率。
- preemption/recompute：KV cache 不足或调度引发的抢占/重算。

框架/operator 层：

- PyTorch operator latency。
- CUDA kernel 名称、耗时、调用次数。
- kernel launch 间隔。
- CPU thread 是否成为瓶颈。
- tokenizer/detokenizer 是否占用明显 CPU。
- NCCL all-reduce/all-gather/reduce-scatter 耗时。

GPU 硬件层：

- SM utilization：计算单元忙不忙。
- Tensor Core utilization：矩阵乘是否有效使用 Tensor Core。
- HBM bandwidth：显存带宽使用。
- GPU memory used：显存占用。
- PCIe/NVLink throughput：主机/多卡传输。
- occupancy：kernel 层面的活跃 warps 情况。
- power/temperature/clocks：功耗、温度、频率。
- ECC/Xid：硬件错误和驱动异常。

工具分层：

| 工具 | 主要回答的问题 | 适合场景 |
| --- | --- | --- |
| PyTorch profiler | 哪些 PyTorch operator 和 CUDA kernel 最耗时 | 单机训练/推理程序分析 |
| Nsight Systems | CPU/GPU 时间线是否有空洞、同步、memcpy、kernel launch 问题 | 看整体 timeline 和阶段关系 |
| Nsight Compute | 单个 CUDA kernel 是 compute-bound 还是 memory-bound，occupancy 如何 | 深入分析具体 kernel |
| DCGM Exporter | 集群中 GPU 利用率、显存、功耗、温度等长期指标 | 生产监控和 Prometheus/Grafana |
| vLLM/SGLang metrics | 请求、队列、tokens、cache、latency 等框架内部指标 | 推理服务 SLO 和容量分析 |

推荐阅读：

- Nsight Systems User Guide：https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- Nsight Compute Profiling Guide：https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- DCGM Exporter：https://docs.nvidia.com/datacenter/dcgm/latest/gpu-telemetry/dcgm-exporter.html

### 16:20-17:20：实践任务和复盘

优先实践任务：

- 用 PyTorch 跑通一个最小训练 step。
- 用 `torch.profiler` 输出 top operators。
- 在 Linux + NVIDIA GPU 环境中启动一个小模型 vLLM 或 SGLang 服务。
- 发起若干 OpenAI-compatible API 请求。
- 查看 `/metrics`，记录 TTFT、TPOT、tokens/s、running/waiting requests、显存占用。

建议小模型：

- `Qwen/Qwen3-0.6B`
- `Qwen/Qwen2.5-0.5B-Instruct`
- 或公司内部允许下载和使用的小模型。

环境建议：

- vLLM/SGLang 不建议一开始在 Windows 原生环境硬装。
- 优先使用 Linux + NVIDIA GPU + CUDA，或者 WSL2、Docker、云 GPU 环境。
- 两天学习不要把大量时间耗在安装问题上；如果环境不顺，先读架构和 metrics，等有合适 GPU 环境再补实验。

## 4. 两天内不要深挖的内容

这些内容重要，但前两天不适合展开：

- RLHF、DPO、PPO、GRPO 等后训练算法。
- 从零写 CUDA kernel。
- TensorRT-LLM、Triton kernel、CUTLASS 内部实现。
- Megatron-LM、DeepSpeed、FSDP、ZeRO 的完整训练系统。
- MoE 专项优化、DeepEP、专家并行细节。
- 多机 RDMA/NCCL 深度排障。
- KV cache 分布式一致性和跨节点迁移细节。
- 复杂 RAG、Agent、多轮工具调用工程。

前两天只建立术语地图和主链路，后续按岗位需要逐步深入。

## 5. 未来两周延伸路线

第 1-2 天：基础、PyTorch、LLM 推理、vLLM/SGLang 入门

- 能独立写一个训练 loop。
- 能解释 forward、loss、backward、optimizer。
- 能说清 prefill、decode、KV cache。
- 能理解 vLLM/SGLang 的请求路径和核心指标。

第 3-5 天：vLLM 深入

- 跑通 vLLM serving。
- 读 architecture overview。
- 跑 benchmark，观察并发、输入长度、输出长度对 TTFT/TPOT/tokens/s 的影响。
- 看 `/metrics`，整理关键指标。

第 6-7 天：SGLang 深入

- 跑通或至少读通 SGLang serving。
- 理解 RadixAttention、prefix cache、HiCache、PD disaggregation。
- 对比 vLLM 的调度和 cache 思路。

第 2 周：GPU profiling 和生产监控

- 用 Nsight Systems 看一次 timeline。
- 用 Nsight Compute 看一个 matmul 或 attention kernel。
- 了解 DCGM Exporter + Prometheus + Grafana 的基本链路。
- 把框架指标和 GPU 指标按时间对齐，练习解释一个性能现象。

## 6. 最小术语表

| 术语 | 你需要掌握的解释 |
| --- | --- |
| tensor | 张量，模型计算中的多维数组 |
| parameter | 模型中可训练的参数 |
| forward | 前向传播，把输入经过模型计算成预测 |
| loss | 衡量预测和正确答案差距的数值 |
| gradient | 梯度，表示参数应该如何调整才能降低 loss |
| backward | 反向传播，根据 loss 计算梯度 |
| optimizer | 优化器，根据梯度更新参数，例如 AdamW |
| batch | 一次送进模型的一批样本 |
| epoch | 完整遍历训练数据一次 |
| token | 模型处理文本的基本单位，不等同于中文字符或英文单词 |
| tokenizer | 文本和 token id 之间的转换器 |
| logits | 模型输出的下一 token 分布的原始分数 |
| embedding | token id 到向量的映射 |
| attention | token 之间相互读取信息的机制，核心是 Q/K/V |
| MLP | Transformer block 中的前馈网络，通常包含大矩阵乘 |
| KV cache | 推理时缓存历史 token 的 K/V，避免每步重复计算历史上下文 |
| prefill | 对 prompt 做一次并行 forward，建立初始 KV cache |
| decode | 基于 KV cache 逐步生成新 token |
| sampling | 从 logits 中选择下一个 token 的过程 |
| batching | 把多个请求或样本合并，提高 GPU 吞吐 |
| continuous batching | 推理服务中动态加入/移除请求的 batching |
| tensor parallel | 把一个模型层的计算切到多张 GPU 上 |
| pipeline parallel | 把模型层按阶段切到多张 GPU 上 |
| data parallel | 多份模型副本处理不同数据，再同步梯度或独立处理请求 |
| NCCL | NVIDIA 多 GPU 通信库 |
| CUDA Graph | 捕获并复用固定计算图，减少 CPU launch overhead |
| FlashAttention | IO-aware attention kernel，减少 HBM 读写 |
| PagedAttention | vLLM 中分块管理 KV cache 的思想 |
| RadixAttention | SGLang 中复用共享前缀 KV cache 的思想 |
| TTFT | 从请求进入到首 token 返回的时间 |
| TPOT/ITL | 后续 token 之间的生成间隔 |
| tokens/s | token 级吞吐，推理系统核心吞吐指标 |
| SM utilization | GPU 计算单元忙碌程度 |
| HBM bandwidth | GPU 显存带宽使用情况 |
| occupancy | kernel 运行时硬件并行度的一个指标 |

## 7. 最终验收标准

两天结束后，你应该能在 3-5 分钟内讲出这段话：

> 大模型训练时，PyTorch 组织数据、模型、loss、backward 和 optimizer。一次训练 step 通常包括 forward、计算 loss、backward、optimizer step。GPU 上主要跑 matmul、attention、norm、elementwise、optimizer 和通信 kernel。推理时，模型参数固定，服务框架把请求 tokenize 后进入 scheduler，先做 prefill 建 KV cache，再进入 decode loop 逐 token 生成。vLLM 重点看 continuous batching、PagedAttention、KV cache manager 和 metrics；SGLang 重点看 RadixAttention、prefix cache、HiCache 和 PD disaggregation。做 GPU 可观测时，要把 TTFT/TPOT/tokens/s/queue/cache hit 这些框架指标，和 PyTorch/Nsight 的 operator/kernel timeline，以及 DCGM 的 GPU utilization、显存、HBM、功耗等指标对齐，判断瓶颈是在服务调度、CPU、GPU kernel、显存带宽、通信还是模型配置。

如果能清楚讲出这段话，并能回答下面 10 个问题，就已经达到了“两天入门，后续能继续深入”的目标：

1. 训练 loop 和推理 loop 的核心区别是什么？
2. forward、loss、backward、optimizer 分别是什么意思？
3. 为什么 LLM 推理要区分 prefill 和 decode？
4. KV cache 是什么，为什么它既提升速度又消耗显存？
5. vLLM 的 scheduler、KV cache manager、GPU worker 分别负责什么？
6. SGLang 的 RadixAttention 解决什么问题？
7. TTFT、TPOT、tokens/s、QPS 分别适合衡量什么？
8. GPU 利用率高但 tokens/s 低，可能有哪些原因？
9. GPU 利用率低但请求排队，可能有哪些原因？
10. PyTorch profiler、Nsight Systems、Nsight Compute、DCGM Exporter 分别看哪一层？
