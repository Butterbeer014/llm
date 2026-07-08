# 大模型可观测与 GPU 可观测（深度原理版）

> 交叉引用：[大模型训练流程.md](./大模型训练流程.md) ｜ [大模型推理流程.md](./大模型推理流程.md)

## 0. 这份文档解决什么问题

旧的复习笔记有一个通病：把指标（metrics）当成一张清单来背——GPU 利用率、TTFT、HBM 带宽、all-reduce 耗时……每个都认识，但拿到一个真实现象（"tokens/s 掉了一半"）却推不出瓶颈在哪一层。原因是指标之间缺了**因果链**：不知道"为什么这个指标能说明这个问题"。

这份文档的核心目标只有一个字：**深度**。我们要把服务指标、框架指标、GPU 硬件指标、kernel 指标用**原理**串成一张可解释的因果图，让你拿到任何一个现象，都能自上而下推导出"瓶颈在哪一层、为什么在这一层、怎么验证"。

这正是你未来岗位（云厂商 GPU 可观测方向）的核心技能：不满足于"看到 GPU 利用率 90%"，而要能回答"这 90% 里算子（operator）真正跑在显卡上的效率有多高、有没有在做无用功、瓶颈到底是算力还是带宽"。

本文每个重要知识点都按 **结论 → 原理 → 意义/怎么用** 三段式展开，术语首次出现给中英文对照。

## 0.1 按你的背景怎么读这份文档（补充）

你已经做过 msight system 的专家系统，对标 Nsight Systems 的 expert system。这意味着你不是从“指标小白”开始，而是已经接触过性能工具最核心的工作方式：把 timeline、kernel、memcpy、CPU/GPU 空洞、通信等待、设备指标这些低层现象，解释成用户能理解的诊断结论。

现在要补的是 LLM 场景的语义层。也就是说，看到一个 trace 现象时，不只是判断“GPU 空了”或“某个 kernel memory-bound”，还要能继续回答：

```text
这个现象发生在训练 step 的哪一段？
这个现象发生在推理请求的哪一个状态？
这个指标异常会影响 loss、tokens/s、TTFT、TPOT、queue time 还是 p99？
这个瓶颈是算力、带宽、显存、通信、CPU 调度、数据输入还是 KV 容量？
这个结论还需要哪些证据交叉验证，避免误报？
```

建议用三条主线读本文：

```text
主线一：硬件因果链
  SM / Tensor Core / HBM / PCIe / NVLink
  → roofline
  → compute-bound / memory-bound
  → kernel 级优化判断

主线二：训练因果链
  data loading
  → forward
  → backward
  → communication
  → optimizer
  → step time / MFU / OOM / straggler

主线三：推理因果链
  request queue
  → admission / KV block
  → prefill
  → decode
  → streaming output
  → TTFT / TPOT / KV usage / p99
```

你的学习目标不是“记住所有指标”，而是把指标变成专家系统规则。每条规则都应该能落到下面这个模板：

```text
触发条件：哪个指标在什么窗口内异常？
归因阶段：queue / prefill / decode / forward / backward / communication / optimizer？
资源类型：compute / HBM / memory capacity / network / CPU / storage？
验证指标：还要看哪些指标确认，不被单指标误导？
建议动作：限流、调度、batch、KV、kernel、通信、数据管线还是硬件排查？
```

如果只记一个原则：**可观测不是看见指标，而是建立指标之间的因果约束**。一个优秀的专家系统，不应该只说“GPU 利用率低”，而应该说“GPU 利用率低发生在 decode step 之间，CPU scheduler 线程忙且 kernel launch gap 增大，因此更像 CPU 调度/launch 瓶颈，而不是 GPU 算力不足”。

## 1. 可观测的分层心智模型

**结论**：可观测性不是一堆并列的指标，而是一个**从用户体验到硅片**的分层栈。排障必须**自上而下**，而不是一上来就盯 GPU 利用率。

分层（从上到下）：

```text
① 用户体验层    : 用户等了多久？答得快不快？（TTFT、E2E latency）
② 服务调度层    : 请求排队、批处理、KV cache、抢占（queue time、running/waiting）
③ 模型阶段层    : prefill / decode / 训练 step 的各阶段耗时
④ 资源层        : GPU 算力、显存、HBM 带宽、CPU、网络、存储
⑤ operator/kernel: 单个算子/CUDA kernel 跑在 SM 上的效率
```

**原理**：越往上的指标越接近"业务疼痛"，越往下越接近"物理原因"。一个上层现象（延迟高）可能对应无数种下层原因（排队、通信、降频、访存墙……）。如果一上来就看第 ④ 层的 GPU 利用率，你会陷入"利用率 90% 看起来很正常但用户还在抱怨"的困惑——因为你**跳过了定位阶段这一步**，不知道时间到底花在排队、prefill 还是 decode。

**意义/怎么用**：正确顺序是"先定位是哪个**阶段**慢，再定位是哪种**资源**紧，最后才下钻到 **kernel** 看效率"。上层指标负责"缩小范围"，下层指标负责"给出物理解释"。后文第 11 节的排障方法论就是这条链的工程化。

## 2. GPU 架构基础（岗位刚需）

要理解 kernel 层效率，先要知道 GPU 长什么样、活是怎么干的。

### 2.1 SM 与 warp：GPU 的计算车间

**结论**：GPU 的计算单元是一堆 **SM（流式多处理器，Streaming Multiprocessor）**，每个 SM 以 **warp（32 个线程一组）** 为最小调度单位，按 **SIMT（单指令多线程，Single Instruction Multiple Threads）** 模型执行。

**原理**：一块 H100 有上百个 SM，每个 SM 里有很多 CUDA core、Tensor Core、寄存器和 shared memory。当你启动一个 kernel（核函数），成千上万个线程被切成一个个 warp 丢给 SM。一个 warp 里 32 个线程**同一时刻执行同一条指令**，只是数据不同（这就是 SIMT）。如果 warp 内线程走了不同分支（warp divergence，线程束分化），GPU 只能串行执行各分支再合并，效率骤降——这是写 kernel 时的大忌。

**意义/怎么用**：理解 warp 才能理解后面的 occupancy 和"为什么 shape 要对齐"。当 profiler 告诉你某 kernel 有严重 warp divergence 或 shape 不是 32/128 的倍数导致尾部浪费，你就知道 SM 在空转。

### 2.2 Tensor Core：为矩阵乘而生

**结论**：**Tensor Core** 是 SM 里专门加速**矩阵乘累加（MMA，Matrix Multiply-Accumulate）** 的硬件单元。大模型的绝大部分算力都花在 GEMM（通用矩阵乘，General Matrix Multiply）上，所以能不能吃满 Tensor Core 几乎决定了训练/推理的效率上限。

**原理**：普通 CUDA core 一次做一个乘加，Tensor Core 一次做一整块小矩阵的乘加（如 16×16），吞吐高一个数量级。但它挑食：需要**合适的数据类型**（fp16/bf16/fp8，而非 fp32）和**对齐的 shape**（维度是 8/16/128 的倍数，取决于架构和精度）。如果你的矩阵维度是 4095 这种"别扭数字"，硬件要 padding（补零）到对齐，补出来的部分是纯浪费的算力。

**意义/怎么用**：当 MFU（见第 4 节）很低、Nsight Compute 显示 Tensor Core 利用率低时，常见原因就是：数据类型没用低精度、或 batch/hidden 维度没对齐、或这个算子根本不是 GEMM（如 LayerNorm、Softmax 这类是访存密集型，压根用不上 Tensor Core）。

### 2.3 内存层级：数据搬运才是主要成本

**结论**：GPU 的存储是一个金字塔，**越往上越快越小**：寄存器 → shared memory/SRAM（片上）→ L2 cache → HBM（高带宽显存，High Bandwidth Memory）→ CPU 内存（经 PCIe）。现代加速器上，**搬数据往往比算数据更贵**。

```text
寄存器          ~几十 TB/s     每线程私有，最快最小
shared/SRAM     ~十几 TB/s     SM 内共享，kernel 手动管理
L2 cache        ~几 TB/s       全芯片共享
HBM(显存)       ~3 TB/s(H100)  容量几十 GB，权重/KV/激活都在这
CPU 内存        ~几十 GB/s     经 PCIe，慢一个数量级
```

**原理**：算力（FLOPS）这些年涨得比带宽快得多，导致大量算子的瓶颈不是"算不过来"而是"数据喂不上"。一个算子如果每从 HBM 读一份数据只做很少的计算，SM 就会大量时间在等数据（memory-bound，访存受限）。

**意义/怎么用**：这是理解 Roofline（第 3 节）和 Flash Attention（第 6 节）的物理基础——它们省的都是 HBM 读写。记住这句话：**优化大模型性能，本质上是在优化数据在这个金字塔里的搬运。**

### 2.4 Occupancy：高占用不等于高效率

**结论**：**occupancy（占用率）** = 实际活跃 warp 数 / SM 能容纳的最大 warp 数。高 occupancy 有助于**隐藏访存延迟**，但**高 occupancy ≠ 高效率**。

**原理**：当一个 warp 卡在等 HBM 数据时，SM 可以立刻切换到另一个就绪的 warp 去算——只要还有别的 warp。活跃 warp 越多，越能"用别人的计算填补自己的等待"，这就是延迟隐藏（latency hiding）。但 occupancy 受寄存器和 shared memory 用量限制：一个 kernel 每线程用太多寄存器，能同时驻留的 warp 就少，occupancy 就低。

**意义/怎么用**：occupancy 只是"有没有足够的活儿来填满等待"，不代表这些活儿有效率。你可能 occupancy 100% 但全在做低算术强度的访存密集操作，照样慢。反过来，一个精心优化、寄存器用得多的 kernel 可能 occupancy 只有 50% 却跑满了带宽/算力。所以在 Nsight Compute 里，occupancy 要和 compute/memory throughput 一起看，不能单独作为好坏标准。

## 3. Roofline 模型（全文核心）

如果这份文档你只记住一节，就是这一节。Roofline 是把"算力、带宽、算子效率"统一起来的那张图，也是解释"为什么 decode 慢、为什么 continuous batching 有用"的钥匙。

### 3.1 算术强度：每搬一字节做多少次运算

**结论**：**算术强度（arithmetic intensity，也叫 operational intensity）** = FLOPs / bytes，即完成一个操作所需的浮点运算次数除以它需要从 HBM 搬运的字节数。它衡量一个算子"计算密集还是访存密集"。

**原理**：一个算子要跑完，需要两件事：从 HBM 读/写数据（受**带宽**限制）、在 SM 上做浮点运算（受**算力**限制）。算术强度就是这两者的比值。比值高 = 搬一点数据能算很久 = 计算是瓶颈；比值低 = 算一点就要重新搬数据 = 带宽是瓶颈。

### 3.2 Roofline 图：屋顶的两段

```text
可达性能(FLOPS)
   ▲
峰值├──────────────── 平台段: compute-bound (受峰值算力限制)
算力│              ╱
   │           ╱ ← 斜线段: memory-bound (受 HBM 带宽限制)
   │        ╱      斜率 = 峰值带宽
   │     ╱
   │  ╱
   └──────┴─────────────────▶ 算术强度 (FLOPs/byte)
        拐点
   拐点算术强度 = 峰值FLOPS / 峰值带宽
```

**原理**：
- **斜线段（memory-bound）**：算术强度低时，性能被带宽卡住。可达性能 = 算术强度 × 峰值带宽。此时给你再多算力也没用，因为数据喂不上来。
- **平台段（compute-bound）**：算术强度高到超过拐点后，数据供得上，性能被峰值算力卡住，顶到"屋顶"。
- **拐点**：两段交界，横坐标 = 峰值 FLOPS / 峰值带宽。算子的算术强度落在拐点左边就是访存受限，右边就是算力受限。

**意义/怎么用**：拿到一个 kernel，先估它的算术强度，就能预判它"理论上最多能跑多快、瓶颈在哪"。Nsight Compute 会直接告诉你某 kernel 是 compute-bound 还是 memory-bound——本质就是它落在 roofline 的哪一段。

**一个具体拐点算例（建立数量级直觉）**：以 H100 为例，bf16 峰值算力约 1000 TFLOPS、HBM 带宽约 3.3 TB/s，拐点算术强度 ≈ 1000e12 / 3.3e12 ≈ **300 FLOPs/byte**。即每从 HBM 搬 1 字节要做 300 次以上浮点运算才可能吃满算力，达不到就是 memory-bound。而 decode 单 token 读一份 bf16 权重（2 字节）大约只做 2 次运算，算术强度约等于 1——离 300 差了两个数量级，深陷 memory-bound。这个"1 vs 300"就是 decode 为何浪费 GPU 的定量答案。

### 3.3 用 Roofline 解释 prefill 与 decode 的本质差异

这是推理性能的核心洞察，务必吃透。

**prefill / 大 batch GEMM 是 compute-bound**：prefill（处理输入 prompt）阶段，所有 token 一起过模型，是一个大矩阵乘大矩阵。权重读一次，参与海量运算，算术强度高，落在 roofline 平台段——瓶颈是算力，GPU 能被喂饱。

**decode 单 token（尤其小 batch）是 memory-bound**：decode（自回归生成）阶段，每步只产生 1 个 token。这一步要把**整个模型的权重**和**全部 KV cache** 从 HBM 读出来，却只做"1 个 token × 权重"这么点计算。算术强度极低，落在 roofline 斜线段——瓶颈是带宽，SM 大量时间在等权重搬进来。

**原理点睛**：memory-bound 时，decode 的耗时几乎正比于"要读的权重 + KV 字节数 / HBM 带宽"，跟你算多少几乎无关。所以单请求 decode 时，昂贵的 GPU 算力大部分在空转。

### 3.4 为什么 continuous batching 有用

**结论**：decode 提升吞吐的唯一正道是**增大 batch**，把算术强度往拐点方向推。

**原理**：权重从 HBM 读出来的成本是固定的（读一次就那么多字节）。如果只服务 1 个请求，这份权重只算了 1 个 token；如果同时 batch 了 64 个请求，**同一份权重读上来后被 64 个请求共享**，算术强度直接提高约 64 倍，decode 从深度 memory-bound 往 compute-bound 挪动，GPU 才开始"物有所值"。**continuous batching（连续批处理）** 就是动态地把不断到达的请求拼进正在跑的 batch，让权重读取被尽可能多的请求摊薄。

**意义/怎么用**：这解释了三件事——(1) 为什么 vLLM/SGLang 的 continuous batching 能大幅提吞吐；(2) 为什么小 batch decode 是在浪费 GPU；(3) 为什么"**GPU 利用率高但 tokens/s 低**"很常见：GPU 确实有 kernel 在跑（利用率高），但这些 kernel 是 memory-bound 的，或者在忙于低效工作（padding、小 batch），算力大量空转——利用率的分母是"时间有没有 kernel"，不是"算力有没有用满"。

## 4. MFU vs GPU Utilization：两个"利用率"的天壤之别

**结论**：**MFU（模型浮点利用率，Model FLOPs Utilization）** = 实际达到的模型有效 FLOPs / 硬件峰值 FLOPs。它比 GPU utilization **远更能反映真实效率**。

**原理**：
- **GPU utilization** 来自 `nvidia-smi`/DCGM，它只回答一个问题：**过去一小段时间里，GPU 上有没有至少一个 kernel 在执行？** 有就算"利用中"。它是个二值时间占比，完全不管这个 kernel 跑得好不好。一个疯狂搬数据、算力空转的 memory-bound kernel，也能让利用率显示 100%。
- **MFU** 则拿"你这次训练/推理真正需要的有用浮点运算量"（由模型结构和 token 数算出的理论值）去除以"硬件在这段时间理论上能做的浮点运算量"。它直接反映"硬件的算力有几成用在了刀刃上"。

大模型训练 MFU 能到 40%–55% 就算相当不错，很多真实系统只有 20%–35%。而 GPU utilization 常年显示 95%+——这个巨大落差正是 GPU 可观测的价值所在。

**意义/怎么用**：GPU utilization 高只说明"有 kernel 在跑"，不说明"跑得高效"。低 MFU 的常见吃分项：memory-bound 阶段（decode）、padding 浪费、通信等待（GPU 在等 all-reduce）、pipeline bubble、CPU 侧瓶颈导致 GPU 断续。**面试和排障时，能主动区分这两个"利用率"，是你专业度的直接体现。**

## 5. 各层核心指标详解及原理

不罗列清单，而是讲每个指标"说明什么、为什么"。

### 5.1 服务层（面向 SLO 与容量）

- **QPS / tokens/s**：吞吐。tokens/s 比 QPS 更贴近 GPU 真实产出，因为不同请求长度差异巨大。
- **TTFT（首 token 时延，Time To First Token）**：用户点下发送到看到第一个字的时间 = 排队时间 + prefill 时间。**TTFT 高 → 问题在排队或 prefill 阶段**（长 prompt、batch 太大、KV 写入、调度排队）。
- **TPOT / ITL（每 token 时延 / token 间隔，Time Per Output Token / Inter-Token Latency）**：生成阶段每个 token 的间隔 = decode 快慢。**TPOT 高 → 问题在 decode 阶段**（KV 读带宽、batch 太大摊不动、采样开销）。
- **E2E latency（端到端时延）**：TTFT + 所有 token 的 TPOT 累加，用户实际总等待。
- **queue time（排队时间）**：请求到达后在队列里等待被调度的时间。它把"排队"从"计算"里拆出来，是区分"是不是容量不够"的关键指标。
- **running / waiting requests**：正在跑的批 vs 在等的队列长度。waiting 长期不为零 = 供不应求，需要扩容或限流。
- **cache hit rate（KV cache 命中率，含 prefix cache）**：命中意味着 prefill 可以复用已算好的 KV，直接省掉重复计算，显著降低 TTFT。
- **preemption / recompute（抢占 / 重算）**：显存不够时，vLLM 会把某些请求的 KV 换出甚至丢弃，之后重新计算。preemption 频繁 = 显存压力大，会突然推高延迟长尾。

### 5.2 框架 / operator 层（连接现象与硬件）

- **operator latency**：单个 PyTorch 算子（如 attention、matmul、layernorm）的耗时。注意：**一个 operator 不等于一个 CUDA kernel**（见 7.4）。
- **CUDA kernel 名称 / 耗时 / 调用次数**：下钻到真正跑在 GPU 上的东西。看到某个 kernel 占了大头，才知道优化该往哪使劲。
- **kernel launch 间隔**：相邻 kernel 之间 GPU 空闲的缝隙。缝隙大通常意味着 **CPU 侧来不及 launch**（见 7.1），是 CPU 瓶颈的信号。
- **CPU 是否瓶颈 / tokenizer / detokenizer CPU 占用**：分词、反分词、采样、请求调度都在 CPU。CPU 忙不过来，GPU 就会饿着（时间线出现空洞）。
- **NCCL collective 耗时**：多卡通信原语的耗时，是训练/张量并行推理的常见隐形瓶颈（见 5.4）。

### 5.3 GPU 硬件层（物理原因）

- **GPU utilization**：**局限已反复强调——只表示某时刻有 kernel 在执行**，不代表算力用满。永远和 SM/Tensor Core 利用率、带宽一起看。
- **SM utilization / SM efficiency**：SM 是否真的在忙，比 GPU utilization 细一层。
- **Tensor Core utilization**：GEMM 是否吃到了专用硬件。低 = 精度没对、shape 没对齐、或算子本就非 GEMM。
- **HBM bandwidth（显存带宽利用）**：memory-bound 判定的直接证据。decode 阶段这个值常常接近峰值而算力利用很低——这就是访存墙的现场。
- **GPU memory used（显存占用）**：权重 + KV cache + 激活 + 碎片。逼近上限就会 OOM 或触发抢占。
- **PCIe / NVLink throughput**：卡间（NVLink）和主机-设备（PCIe）传输量。异常高可能是不必要的 host-device copy 或并行切分不合理。
- **power / temperature / clock（功耗 / 温度 / 频率）**：温度过高触发 **thermal throttling（热降频）**，GPU 主动降低时钟频率保护自己，表现为算力莫名下降、step time 变长。clock 掉了就是降频的铁证。
- **ECC / Xid 错误**：显存纠错（ECC）和 NVIDIA 驱动报的 **Xid 错误**是硬件健康信号。Xid 频发预示这块卡可能要挂，是集群运维的重点告警项。

### 5.4 通信层（多卡/多机的隐形税）

- **all-reduce / all-gather / reduce-scatter 耗时占比**：数据并行梯度同步（all-reduce）、张量/序列并行（all-gather、reduce-scatter）的通信开销。占比高说明通信成了瓶颈，GPU 在等网络。
- **rank straggler（掉队者长尾）**：集合通信要求所有 rank 到齐才能完成，**最慢的那个 rank 拖累全体**。一个慢卡（降频、坏卡、数据倾斜）会让整个 step 变慢。
- **网络带宽 / RDMA 错误**：跨机走 RDMA/InfiniBand，带宽打满或 RDMA 重传错误会直接拖长 collective。

### 5.5 存储层（喂数据的上游）

- **数据加载耗时（data loading）**：DataLoader 跟不上 GPU，GPU 就在每个 step 开头空等。常见于 num_workers 不足、预处理重、远程存储慢。
- **checkpoint 保存 / 恢复耗时**：大 checkpoint 写盘会**阻塞训练 step**，表现为周期性的 step time 尖峰。
- **小文件问题**：海量小文件（图片、样本）导致元数据操作和随机 IO 成为瓶颈，打包成大文件（tar/webdataset）可缓解。

## 6. Flash Attention / PagedAttention 的可观测意义

（机制细节见 [大模型训练流程.md](./大模型训练流程.md) 与 [大模型推理流程.md](./大模型推理流程.md)，这里只从可观测/roofline 角度讲"它们为什么快"。）

**Flash Attention**：朴素 attention 要把 N×N 的注意力分数矩阵完整写进 HBM 再读回来做 softmax，序列越长，这块 HBM 读写量按平方增长，是典型的 memory-bound 大户。Flash Attention 用**分块（tiling）+ 在 SRAM 内做在线 softmax** 的办法，让中间的大矩阵**根本不落 HBM**，只在片上流转。

- **从 roofline 看**：它没有减少浮点运算量（FLOPs 几乎不变），而是大幅**减少了 bytes**（HBM 读写），于是**算术强度提高**，把这个算子从深度 memory-bound 往拐点方向拉，实测速度和长序列可行性都大涨。
- **可观测表现**：换上 Flash Attention 后，attention 相关 kernel 的 HBM 读写量下降、耗时下降，长序列显存占用从 O(N²) 降到 O(N)。

**PagedAttention**：decode 阶段 KV cache 是显存大户，传统做法给每个请求预留连续大块显存，导致严重碎片和浪费，能同时跑的 batch 就小。PagedAttention 借鉴操作系统虚拟内存分页，把 KV cache 切成小 block 按需分配。

- **从 roofline/吞吐看**：它本身不改变单次 attention 的算术强度，但**显存利用率大幅提高 → 能塞进更大的 batch → 算术强度被更大 batch 推高**（回到 3.4 的逻辑），从而提升整体吞吐。
- **可观测表现**：更高的 KV cache 利用率、更大的 running batch、更少的 preemption/recompute、更高的 tokens/s。

**统一心智**：这两个优化的本质都在第 2.3 节那句话上——**优化大模型性能就是优化数据在存储金字塔里的搬运**。Flash 省 attention 中间矩阵的搬运，Paged 省 KV cache 的空间浪费从而间接提高算术强度。

## 7. CUDA 异步执行与常见性能陷阱

这一节是"GPU 时间线上的空洞从哪来"的答案，也是 Nsight Systems 排障的理论基础。

### 7.1 CPU launch kernel 是异步的

**结论**：CPU（host）调用一个 GPU kernel 时，只是把它**塞进 CUDA stream 队列就立刻返回**，不等 GPU 算完。CPU 和 GPU 是两条并行的时间线。

**原理**：理想情况下 CPU 一路狂 launch，GPU 队列里始终排满活儿，两条线都不闲。但如果 CPU 侧太慢（Python 开销大、数据预处理重、调度复杂），来不及及时 launch 下一个 kernel，GPU 就会把队列跑空、开始**空等**——这就是 GPU 时间线上的"**空洞（gap/bubble）**"。

**意义/怎么用**：在 Nsight Systems 里看到 GPU 时间线有规律的空洞，而 CPU 线很忙，基本可判定是 **CPU 侧瓶颈**，而非 GPU 算力不足。此时加 GPU、换更强的卡都没用，要优化 CPU 侧（见 7.3）。

### 7.2 同步点会强制打断流水

**结论**：某些操作会强制 CPU **停下来等 GPU 全部算完**（device 同步），把异步流水打断，制造空洞。

常见"同步元凶"：
- `.item()` / `.cpu()` / `print(tensor)`：要读 GPU 上的具体数值，必须等对应计算完成。
- `torch.cuda.synchronize()`：显式全局同步。
- 频繁的 **host-device copy**（小张量来回搬）：每次都可能引入同步和 PCIe 开销。

**意义/怎么用**：训练循环里每个 step 都 `loss.item()` 打印，会把本可异步的流水切成一段段。排障时如果发现 GPU 时间线被规律地打断，去代码里找这些同步调用。**测 GPU 耗时时也必须先 `synchronize` 再计时，否则测的是 launch 时间不是执行时间**——这是新手常犯的测量错误。

### 7.3 kernel launch overhead 与 CUDA Graph

**结论**：每次 launch 一个 kernel 都有固定的 CPU 开销（微秒级）。模型里 kernel 极多（尤其小 kernel），launch 开销累积起来会让 CPU 成为瓶颈，GPU 饿着。**CUDA Graph** 通过把一长串 kernel 的调用**录制成一张图、一次性回放**，几乎消除逐个 launch 的 CPU 开销。

**意义/怎么用**：decode 阶段每步都是一串小 kernel，launch 开销占比高，所以 vLLM/SGLang 等框架大量使用 CUDA Graph。可观测表现：开启后 kernel 间空洞变小、CPU 占用下降、decode 吞吐上升。副作用是图对输入 shape 敏感，动态 shape 场景要做 padding 或分桶（bucketing）。

### 7.4 operator ≠ 一个 kernel

**结论**：一个 PyTorch operator 在 GPU 上可能展开成**多个 kernel**，也可能多个 operator 被**融合（fusion）成一个 kernel**。

**原理**：像 attention 这种高层算子，底层可能是 QKV 投影、打分、softmax、加权求和好几个 kernel；反过来，编译器/融合库（如 torch.compile、Triton 融合）会把 elementwise 操作串成一个 kernel，减少 kernel 数量和中间结果的 HBM 往返。

**意义/怎么用**：看 profiler 时别把 operator 名和 kernel 名混为一谈。优化目标之一就是**融合**——kernel 越少，launch 开销和 HBM 中间往返越少。

## 8. 训练常见瓶颈与观测

训练是"数据 → 前向 → 反向 → 通信同步 → 优化器更新"的循环，每一环都可能成为瓶颈。（流程细节见 [大模型训练流程.md](./大模型训练流程.md)。）

- **activation 显存（激活值）**：前向产生、反向要用的中间结果，随 batch 和序列长度线性增长，常是 OOM 主因。观测：显存曲线在前向段爬升、反向段下降。缓解：**梯度检查点（gradient checkpointing）** 用重算换显存。
- **optimizer state 显存（优化器状态）**：Adam 每个参数要存动量和方差，是参数量的 2 倍，加上 fp32 主副本，优化器状态常比模型本身还大。这是 **ZeRO / FSDP** 要切分的主要对象。
- **all-reduce / all-gather 通信占比**：数据并行每步要 all-reduce 梯度；FSDP/张量并行还要 all-gather 参数、reduce-scatter 梯度。通信占 step 时间比例高 = 通信瓶颈，考虑通信-计算重叠、调整并行策略、检查网络。
- **数据加载**：DataLoader 喂不上，step 开头 GPU 空等。观测：GPU 时间线每个 step 起始有空洞，CPU/IO 忙。
- **pipeline bubble（流水线气泡）**：流水并行中，各 stage 启动/收尾阶段必然有部分 GPU 闲置（气泡）。micro-batch 越多气泡占比越小。观测：Nsight 上各 stage 的时间线有系统性错位空闲。
- **step time 抖动的可能来源**：这是训练可观测的经典难题，候选根因包括——
  - **straggler**：某个 rank 慢（降频、坏卡、数据倾斜）拖累集合通信。
  - **checkpoint 阻塞**：周期性存盘卡住 step，表现为规律尖峰。
  - **thermal throttling**：个别卡过热降频。
  - **collective 长尾**：网络抖动导致某次 all-reduce 特别慢。
  - 排查手段：对齐各 rank 的 step time、看 clock/温度、看 checkpoint 时间点是否和尖峰重合、看 NCCL 耗时分布。

## 9. 推理常见瓶颈与观测

推理分 prefill 和 decode 两个性质截然不同的阶段（见第 3 节 roofline 分析）。（流程细节见 [大模型推理流程.md](./大模型推理流程.md)。）

**prefill 阶段瓶颈**：
- **长 prompt 的 attention**：注意力随序列长度平方增长，长 prompt 的 prefill 很重（Flash Attention 缓解）。
- **batch 与 KV 写入**：prefill 要把整段 prompt 的 KV 算出来写进 cache，长 prompt 占显存大。
- **排队**：prefill 抢占计算资源，大 prefill 会阻塞其他请求的 decode（chunked prefill 可缓解）。
- 观测抓手：TTFT、queue time、prefill kernel 耗时。

**decode 阶段瓶颈**：
- **KV 读写带宽**：memory-bound 本质，每 token 都要读全部权重和 KV，带宽是天花板。
- **小 batch 低利用率**：见 3.3/3.4，小 batch decode 是在浪费 GPU。
- **调度开销**：每步的 Python 调度、采样、kernel launch 开销（CUDA Graph 缓解）。
- **采样 / 流式**：top-k/top-p 采样和流式返回的 CPU 开销、detokenize。
- 观测抓手：TPOT/ITL、running batch、HBM 带宽、GPU 算力利用 vs 带宽利用的落差。

**MoE 推理瓶颈**（混合专家，Mixture of Experts）：
- **路由（routing）**：gate 网络决定每个 token 去哪些 expert，路由计算本身有开销。
- **token dispatch / combine**：把 token 分发到对应 expert、算完再收回，涉及大量数据重排。
- **负载不均（load imbalance）**：热门 expert 收到过多 token 而其他闲置，热门 expert 成瓶颈，整体被拖慢。
- **all-to-all 通信**：expert 分布在不同卡上时，dispatch/combine 走 all-to-all，是 MoE 特有的通信大户。
- 观测抓手：各 expert 的 token 数分布、all-to-all 耗时占比、路由 kernel 耗时。

## 10. 工具分层：每个工具回答什么问题、看哪一层

不同工具对应可观测栈的不同层次。用错工具，就像拿显微镜看城市地图。核心原则：**从上层工具缩小范围，用下层工具给出物理解释。**

- **torch.profiler**：PyTorch 视角。给出每个 operator 和其底层 CUDA kernel 的 self/total CPU time 与 CUDA time、调用次数、CUDA memory 使用。可用 `record_function` 给代码段打标签，把耗时归因到你关心的逻辑块。回答"**哪个算子/kernel 占了时间、CPU 还是 GPU 耗时**"。
- **Nsight Systems（nsys）**：整机时间线视角。把 CPU 线程、GPU stream、kernel、memcpy、NCCL、同步点画在同一条时间轴上。最擅长发现**空洞、同步点、CPU 瓶颈、通信与计算的重叠关系**。回答"**各阶段/各设备之间的时序关系，时间花在哪、为什么有空洞**"。
- **Nsight Compute（ncu）**：单 kernel 显微镜。对一个 kernel 深入分析：compute-bound 还是 memory-bound、occupancy、Tensor Core 利用、各级内存带宽、warp 停顿原因。回答"**这个 kernel 为什么慢、卡在算力还是带宽**"。代价是采样很慢，只适合锁定目标后精修。
- **DCGM Exporter**：集群长期视角。把 GPU 利用率/显存/功耗/温度/时钟/ECC/Xid 导出到 Prometheus，用 Grafana 看板长期监控和告警。回答"**集群里哪块卡不健康、利用率/显存/温度趋势如何**"。
- **vLLM / SGLang metrics**：框架业务视角。暴露请求数、队列长度、running/waiting、token 吞吐、KV cache 命中率、TTFT/TPOT、preemption 等。回答"**服务是否满足 SLO、要不要扩容、瓶颈在排队还是生成**"。

| 工具 | 回答的问题 | 适合场景 | 看哪一层 |
|---|---|---|---|
| vLLM/SGLang metrics | SLO 是否达标、要不要扩容 | 线上服务监控、容量规划 | 服务/阶段层 |
| DCGM Exporter | 卡是否健康、资源趋势 | 集群长期监控、告警 | GPU 资源层 |
| torch.profiler | 哪个算子/kernel 占时间 | 开发期定位热点算子 | operator/kernel 层 |
| Nsight Systems | 时间花哪、为何有空洞 | 端到端时序、CPU/通信瓶颈 | 阶段↔资源↔kernel 关系 |
| Nsight Compute | 单 kernel 为何慢 | 锁定目标后精修 kernel | kernel 微观层 |

### 10.1 面向专家系统的最小事件模型（补充）

工具回答的是“怎么看”，专家系统还需要“看什么”。如果采集层没有把训练 step、推理请求和 GPU trace 对齐，后面规则再复杂也只能做模糊猜测。建议至少建立下面三类事件。

**训练 step 事件**：

```text
step_id
rank_id / node_id / gpu_id
data_start_ts / data_end_ts
forward_start_ts / forward_end_ts
backward_start_ts / backward_end_ts
comm_start_ts / comm_end_ts
optimizer_start_ts / optimizer_end_ts
loss / grad_norm / lr
allocated_memory / reserved_memory / peak_memory
tokens_per_step / step_time / tokens_per_second
```

这些字段能回答：step 慢在数据、前向、反向、通信还是优化器；OOM 峰值发生在哪段；straggler 是哪个 rank；loss 异常是否和性能异常同一时刻发生。

**推理请求事件**：

```text
request_id
request_received_ts
admitted_ts
prefill_start_ts / prefill_end_ts
first_token_sent_ts
decode_step_ts[]
finished_ts
prompt_tokens / output_tokens / max_tokens
kv_blocks_allocated / kv_blocks_freed
prefix_cache_hit_tokens
preempted / swapped / recomputed_tokens
```

这些字段能回答：TTFT 高是 queue 还是 prefill；TPOT 高是否发生在 decode；KV 容量是否限制 admission；prefix cache 有没有实际省掉 prefill；请求结束后 KV 是否正确释放。

**GPU / kernel 事件**：

```text
kernel_name
stream_id
kernel_start_ts / kernel_end_ts
operator_name / record_function tag
sm_util / tensor_core_util
hbm_read_bytes / hbm_write_bytes / hbm_bandwidth
dram_throughput / l2_hit_rate / occupancy
memcpy_h2d / memcpy_d2h
nccl_op_type / nccl_bytes / nccl_duration
clock / power / temperature / ecc / xid
```

这些字段能回答：某阶段慢的物理原因是算力、带宽、通信、CPU launch gap、同步点还是硬件健康问题。

事件模型的关键不是字段越多越好，而是**能 join**：

```text
request_id / step_id
  → 阶段事件
  → operator tag
  → kernel 时间线
  → GPU 资源计数器
  → 诊断规则
```

没有这个关联，专家系统只能做“看板级告警”；有了这个关联，才能做“阶段级归因”和“规则级建议”。

### 10.2 工具使用顺序：从服务现象到 kernel 证据（补充）

一个务实的工具链顺序：

```text
1. 先看服务/训练指标
   推理：TTFT、TPOT、queue time、KV usage、tokens/s、p99
   训练：loss、step time、tokens/s、MFU、grad norm、OOM、rank time

2. 再看阶段拆分
   推理：queue / prefill / decode / KV allocation / streaming
   训练：data / forward / backward / communication / optimizer

3. 再看资源指标
   SM、Tensor Core、HBM、显存容量、CPU、PCIe/NVLink/RDMA、温度/频率

4. 最后看 kernel
   用 nsys 找时间线问题，用 ncu 解释单 kernel 为什么慢
```

对应到工具：

```text
线上持续监控：vLLM/SGLang metrics + DCGM + Prometheus/Grafana
阶段归因：框架内 record_function / engine event tracing
时间线分析：Nsight Systems / PyTorch Profiler timeline
kernel 解释：Nsight Compute / roofline
长期规则：专家系统把以上信号汇总成状态机 + 因果规则
```

原则很简单：**先证明问题属于哪个阶段，再证明这个阶段受哪个资源限制，最后才证明哪个 kernel 或配置造成资源限制**。跳过阶段归因直接看 ncu，通常会花大量时间优化一个不是主瓶颈的 kernel。

## 11. 排障方法论 + 场景 Playbook

**核心方法论（务必内化的标准顺序）**：

```text
① 现象   : 用户/服务指标出问题 (TTFT↑ / TPOT↑ / tokens/s↓ / OOM / step 抖动)
② 阶段   : 定位是哪个阶段 (排队 queue / prefill / decode / 数据加载 / 通信)
③ 资源   : 定位是哪种资源紧 (算力 / 显存 / HBM带宽 / CPU / 网络通信)
④ kernel : 下钻到具体 kernel 看效率 (compute vs memory bound / occupancy / TC 利用)
```

先用服务指标缩小到阶段，再用资源指标缩小到资源类型，最后用 Nsight Compute 下钻。**永远不要跳过②直接看 GPU 利用率。**

### Playbook 1：TTFT 高但 TPOT 正常

- **逐层推理**：TPOT 正常说明 decode 健康，问题在"首 token 之前"= 排队 或 prefill。
- **可能根因**：queue time 高（并发超容量、waiting 队列长）；prefill 重（prompt 太长、batch 过大、prefix cache 未命中导致重复计算）；大 prefill 阻塞调度。
- **验证手段**：看 queue time 与 prefill 耗时的拆分；看 waiting requests；看 cache hit rate；开 chunked prefill 观察是否改善。

### Playbook 2：TPOT 高但 TTFT 正常

- **逐层推理**：首 token 快说明排队和 prefill 没问题，问题在 decode 阶段。
- **可能根因**：decode memory-bound 且 batch 太小（带宽没被摊薄）；也可能 batch 太大导致每步变长；KV cache 过大读取慢；采样/detokenize CPU 开销；kernel launch 开销（未用 CUDA Graph）。
- **验证手段**：看 running batch 大小与 tokens/s 关系；看 HBM 带宽利用；Nsight Systems 看 decode 步间是否有 CPU 空洞；确认是否启用 CUDA Graph。

### Playbook 3：GPU 利用率高但 tokens/s 低

- **逐层推理**：利用率高只说明有 kernel 在跑（回顾第 4 节）。tokens/s 低说明这些 kernel 没产出——要么 memory-bound，要么在做无用功。
- **可能根因**：小 batch decode（深度 memory-bound）；大量 padding 浪费算力；shape 不对齐导致 Tensor Core 用不上；kernel 在跑但都是低算术强度算子。
- **验证手段**：算 MFU（低则实锤低效）；Nsight Compute 看关键 kernel 是 memory-bound 还是 compute-bound、Tensor Core 利用率；检查 batch 组织和 padding 比例。

### Playbook 4：GPU 利用率低但请求排队

- **逐层推理**：有请求在等（waiting > 0）却没喂满 GPU，说明瓶颈不在 GPU 算力，而在"把活儿送上 GPU"的路径。
- **可能根因**：CPU 侧瓶颈（tokenize、调度、采样跟不上，GPU 时间线有空洞）；调度策略保守没有把 waiting 请求拼进 batch；显存不足无法扩大 batch（频繁 preemption）；数据/请求预处理慢。
- **验证手段**：Nsight Systems 看 GPU 空洞与 CPU 是否忙；看显存占用是否顶格、preemption 是否频繁；检查 continuous batching 是否生效、max batch 配置。

### Playbook 5：训练 step time 抖动

- **逐层推理**：step time 时快时慢，先分清是"所有 rank 一起抖"还是"个别 rank 拖后腿"。
- **可能根因**：straggler（某 rank 降频/坏卡/数据倾斜拖累 all-reduce）；checkpoint 周期性阻塞；数据加载偶发慢；网络抖动导致 collective 长尾；thermal throttling。
- **验证手段**：对齐各 rank step time 找最慢者；看该时刻 clock/温度是否降频；看尖峰是否与 checkpoint 周期重合；看 NCCL collective 耗时分布和 data loading 耗时。

### Playbook 6：训练显存 OOM

- **逐层推理**：显存 = 权重 + 优化器状态 + 激活 + KV/临时 + 碎片。先看是哪部分撑爆的。
- **可能根因**：batch/序列过大导致激活爆（前向段显存峰值）；优化器状态没切分（未用 ZeRO/FSDP）；碎片化；某个算子临时分配过大；显存泄漏（每 step 递增）。
- **验证手段**：torch profiler / memory snapshot 看显存构成与峰值时刻；开梯度检查点减激活；上 ZeRO/FSDP 切优化器状态；观察显存是否随 step 单调上涨（泄漏信号）。

### 11.1 训练/推理统一诊断矩阵（补充）

下面这张表把“现象→阶段→资源→验证→动作”压成统一格式，可以直接作为专家系统规则库的骨架。

| 现象 | 优先归因阶段 | 优先怀疑资源 | 验证指标 | 常见动作 |
|---|---|---|---|---|
| 训练 step time 整体变长 | forward/backward/comm/optimizer | compute / network / HBM | 阶段耗时拆分、MFU、NCCL 占比、HBM 带宽 | 先找占比最高阶段，再决定 kernel、通信或优化器方向 |
| 训练 step time 周期性尖峰 | checkpoint / data loading | storage / CPU / IO | checkpoint 时间点、DataLoader time、磁盘/网络 IO | 异步 checkpoint、数据预取、打包小文件 |
| 训练多 rank 同步等待 | communication | network / straggler GPU | rank step time、NCCL duration、clock/temp、RDMA error | 查慢 rank、网络链路、通信拓扑、降频卡 |
| 训练 OOM | forward activation / optimizer | memory capacity | peak memory 时刻、activation size、optimizer state、reserved vs allocated | gradient checkpointing、ZeRO/FSDP、减 batch/seq、处理碎片 |
| loss spike 同时 grad norm 暴涨 | training stability | numerical / data | loss、grad norm、lr、overflow、异常 batch | 降 LR、clip grad、查脏数据、查 fp16 overflow |
| TTFT 高且 queue 高 | inference waiting/admission | KV capacity / scheduler | waiting requests、KV usage、free blocks、preemption | 扩 KV、限并发、缩 max len、优化 admission |
| TTFT 高但 queue 正常 | prefill | compute / prefix cache | prompt length、prefill time、cache hit、SM/TC 利用 | prefix cache、chunked prefill、限制长 prompt |
| TPOT 高 | decode | HBM bandwidth / batch | HBM 带宽、active seq_len、decode batch size、ITL | 增大有效 batch、优化 decode kernel、限制上下文、KV quant |
| tokens/s 低但 GPU util 高 | decode / padding / inefficient kernel | HBM / low arithmetic intensity | MFU、roofline、padding ratio、TC util | continuous batching、减少 padding、shape 对齐、kernel 融合 |
| GPU util 低但 waiting 高 | scheduler / CPU / KV admission | CPU / memory capacity | CPU busy、kernel gap、waiting、KV free blocks | 优化调度、CUDA Graph、提高 admission、扩 KV |
| p99 延迟尖刺 | long-tail request / preemption / straggler | KV / scheduler / worker | prompt/output 分布、preemption、worker latency | 长短请求隔离、长度感知调度、减少抢占 |
| HBM 带宽高但 SM 低 | memory-bound kernel | HBM bandwidth | roofline、dram throughput、stall reason | 减少 bytes、fusion、FlashAttention、增大 batch |
| TC util 低但应是 GEMM | matmul shape/dtype | Tensor Core | dtype、shape 对齐、padding、kernel name | bf16/fp16/fp8、调整维度、选择合适 kernel |

这张表的用法不是机械匹配，而是确定排查优先级：先看最能解释现象的阶段，再用验证指标确认。专家系统里应该给出“置信度”和“下一步采集建议”，而不是只输出单一根因。

### 11.2 专家系统规则设计原则（补充）

做 LLM/GPU 可观测专家系统时，规则要避免三类常见问题。

**问题一：单指标误判**。

```text
错误规则：GPU utilization > 90% → GPU 算力瓶颈
问题：memory-bound kernel 也能让 utilization 很高。
更好规则：GPU utilization > 90% + MFU 低 + HBM bandwidth 高 + roofline 落在 memory-bound → 访存瓶颈。
```

**问题二：没有阶段上下文**。

```text
错误规则：HBM bandwidth 高 → 异常
问题：decode 阶段 HBM 高可能是正常瓶颈；prefill 阶段 HBM 高则可能是 attention/IO 问题。
更好规则：先标注阶段。decode HBM 高 → 看 TPOT 和 batch；prefill HBM 高 → 看 FlashAttention、seq_len、attention kernel。
```

**问题三：只有结论，没有验证路径**。

```text
错误输出：可能是 CPU 瓶颈。
更好输出：疑似 CPU launch/scheduler 瓶颈；证据是 GPU timeline 存在周期性 gap、CPU scheduler 线程忙、kernel launch interval 增大；建议采集 Python profile 或启用 CUDA Graph 对比。
```

推荐规则结构：

```text
Rule {
  symptom:       用户/服务/训练现象
  scope:         训练 or 推理，单卡 or 多卡，单请求 or serving
  stage:         queue/prefill/decode/data/forward/backward/comm/optimizer
  conditions:    多个指标的组合条件
  confidence:    high/medium/low，取决于证据是否闭环
  explanation:   因果解释，说明为什么这些指标支持该结论
  verify_next:   下一步建议采集或查看的证据
  actions:       可执行优化方向
}
```

一个高质量专家系统的输出应该长这样：

```text
诊断：TPOT 升高主要来自 decode memory-bound，而不是算力不足。
证据：TTFT 正常；decode 阶段 HBM bandwidth 接近峰值；SM/TC 利用率低；active seq_len p95 从 4K 上升到 16K；queue time 未升高。
建议：检查长上下文请求占比，限制 max_model_len 或做队列隔离；评估 KV quant；提高有效 decode batch；确认 decode attention kernel 是否为优化版本。
```

这类输出才真正接近 msight/nsight expert system 的价值：把底层计数器翻译成阶段化、可验证、可执行的工程判断。

## 12. 层级追踪图：任何现象都能落到某一层

建立"从业务目标一路到 GPU/kernel/通信"的心智，是这份文档的最终目的。

**一次推理请求的层级追踪**：

```text
业务目标: 用户提问，要快速拿到流畅回答 (SLO: TTFT<1s, TPOT<50ms)
  │
① 服务层  : 请求进入 → 排队(queue) → 被调度进 batch
  │          指标: queue time, waiting/running requests
② 阶段层  : ├─ prefill: 整段 prompt 过模型，写 KV cache   → 决定 TTFT
  │          └─ decode : 逐 token 生成，读权重+KV         → 决定 TPOT
③ 资源层  : prefill→算力(compute-bound); decode→HBM带宽(memory-bound)
  │          显存: 权重 + KV cache (PagedAttention 管理)
④ kernel  : GEMM(Tensor Core) / FlashAttention kernel / sampling kernel
  │          指标: kernel 耗时, TC 利用, occupancy, HBM 带宽
⑤ 通信    : 张量并行时 attention/FFN 后有 all-reduce/all-gather
             (单卡则无此层)
```

**一次训练 step 的层级追踪**：

```text
业务目标: 在预算内尽快把 loss 训下去 (关注 MFU 与 step time)
  │
① 数据层  : DataLoader 取 batch (CPU/IO)              → step 起始可能空等
② 前向    : 各层 GEMM + attention + norm，产生激活     → 激活显存爬升
③ 反向    : 计算梯度，激活显存回落                     → 算力/显存双高峰
④ 通信    : all-reduce(梯度) / reduce-scatter / all-gather → 通信占比
  │          straggler 在此拖累全体
⑤ 优化器  : 更新参数，读写 optimizer state             → 显存大户
  │
资源/kernel 层贯穿②③⑤: SM/Tensor Core 利用、HBM 带宽、NCCL 耗时、clock/温度
可观测总账: step time = 数据 + 前向 + 反向 + 通信 + 优化器 + 气泡/同步
```

拿到任何现象，就沿着这两张图自上而下走：先问"卡在哪个编号"，再问"那一层的哪个指标异常"，最后下钻验证。

### 12.1 从 Nsight/msight timeline 到 LLM 阶段标签（补充）

做专家系统时，最关键的一步是把原始 timeline 自动标注成 LLM 语义阶段。没有阶段标签，kernel 只是零散事件；有了阶段标签，kernel 才能变成可解释的因果链。

**训练 timeline 的阶段识别**：

```text
Data loading / H2D
  特征：GPU 空洞在 step 开头，CPU DataLoader/IO 忙，可能有 memcpy H2D。

Forward
  特征：GEMM、attention、norm、embedding/lm_head 等 kernel 前向出现；
       显存随激活保存逐步上升。

Backward
  特征：kernel 顺序大致反向出现，梯度相关 kernel 增多；
       激活显存逐步释放。

Communication
  特征：NCCL all-reduce / reduce-scatter / all-gather；
       rank 等待和 collective 长尾明显。

Optimizer
  特征：AdamW/multi-tensor apply 类 kernel；
       读写参数、梯度、m/v，常偏 memory-bound。
```

**推理 timeline 的阶段识别**：

```text
Queue / admission
  特征：请求已到达但 GPU 没 kernel；waiting 增长；scheduler CPU 逻辑忙。

Prefill
  特征：较大的 attention/GEMM kernel 组；耗时随 prompt tokens 增长；
       KV usage 阶跃上升。

Decode
  特征：小 kernel 组按 token 循环重复；Q 长度=1；
       HBM 带宽压力明显，SM/TC 可能不高。

Sampling / postprocess
  特征：CPU 或小 GPU kernel；top-k/top-p、detokenize、streaming；
       通常不是主耗时，但可能造成小 gap。

KV management
  特征：block allocation/free、preemption、swap/recompute；
       和 queue time、p99 延迟强相关。
```

阶段标注可以从三类信号来：

```text
显式标注：record_function、NVTX range、engine event trace
模式识别：kernel name、NCCL op、memcpy、重复 decode loop
指标对齐：queue time、prefill/decode latency、KV usage、rank step time
```

建议在代码里主动加 NVTX/record_function 标签，而不是完全依赖 kernel 名称猜测：

```text
train/data
train/forward
train/backward
train/communication
train/optimizer
infer/admission
infer/prefill
infer/decode
infer/sampling
infer/kv_alloc
infer/kv_free
```

这样 msight/nsight 的专家系统可以先根据 range 建立阶段边界，再在阶段内做 roofline、通信、CPU gap、显存峰值等规则判断。阶段标签是把“性能工具”升级成“LLM 性能专家系统”的分水岭。

## 13. 常见误区表

| 误区 | 为什么错 | 正确认知 |
|---|---|---|
| GPU 利用率高 = 跑得高效 | 利用率只表示有 kernel 在跑，不代表算力用满 | 看 MFU、SM/TC 利用、带宽；memory-bound 时利用率高但产出低 |
| 一上来看 GPU 利用率排障 | 跳过了阶段定位，无法解释用户痛点 | 自上而下：现象→阶段→资源→kernel |
| 高 occupancy = 高性能 | occupancy 只是能否隐藏延迟，不代表算力/带宽用满 | occupancy 要和 throughput 一起看 |
| decode 慢是因为算力不够 | decode 是 memory-bound，瓶颈是带宽不是算力 | 增大 batch 提高算术强度，而非堆算力 |
| operator 就是一个 kernel | 一个 operator 可能是多 kernel，或多算子被融合 | profiler 里区分 operator 与 kernel |
| tokens/s 低就加卡/换强卡 | 若瓶颈是 CPU/带宽/小 batch，加算力无用 | 先定位瓶颈层再决定扩什么 |
| 测 GPU 耗时直接计时 | kernel 异步，测到的是 launch 时间 | 先 `torch.cuda.synchronize()` 再计时 |
| Tensor Core 会自动吃满 | 需低精度 + shape 对齐，否则用不上或 padding 浪费 | 检查 dtype 和维度对齐 |
| step time 抖动是随机的 | 通常有确定根因 | 查 straggler/checkpoint/降频/collective 长尾 |
| Flash Attention 减少了计算量 | 它减少的是 HBM 读写，FLOPs 基本不变 | 提高算术强度，从 memory-bound 缓解 |

## 14. 自测题

先自己答，再对照前文。能讲出"原理"而不只是"结论"才算过。

1. 为什么排障要自上而下，而不是先看 GPU 利用率？（§1）
2. warp 是什么？warp divergence 为什么伤性能？（§2.1）
3. Tensor Core 要吃满需要哪两个条件？为什么 LayerNorm 用不上它？（§2.2）
4. 把 GPU 存储层级从快到慢排序，并说明"为什么搬数据比算数据贵"。（§2.3）
5. 高 occupancy 为什么不等于高效率？它到底解决什么问题？（§2.4）
6. 写出算术强度的定义，并解释 roofline 拐点的横坐标是什么。（§3.1/3.2）
7. 为什么 prefill 是 compute-bound 而单请求 decode 是 memory-bound？（§3.3）
8. 从算术强度角度解释 continuous batching 为什么能提吞吐。（§3.4）
9. MFU 和 GPU utilization 的区别？为什么可能利用率 95% 而 MFU 只有 30%？（§4）
10. TTFT 和 TPOT 各自主要由哪个阶段决定？（§5.1）
11. kernel launch 间隔大通常说明什么？（§5.2/7.1）
12. 列举 GPU utilization 的三个局限。（§5.3）
13. 什么是 rank straggler？它为什么能拖慢整个训练 step？（§5.4）
14. 从 roofline 角度解释 Flash Attention 为什么快。它减少的是 FLOPs 还是 bytes？（§6）
15. `.item()` 为什么会打断异步流水？测 GPU 耗时正确姿势是什么？（§7.2）
16. CUDA Graph 消除的是什么开销？为什么 decode 阶段特别需要它？（§7.3）
17. 一个 operator 和一个 kernel 是一一对应的吗？举例说明。（§7.4）
18. 训练 step time 抖动，列出至少四个可能根因及各自的验证手段。（§8/Playbook 5）
19. MoE 推理特有的瓶颈有哪些？为什么会有 all-to-all 通信？（§9）
20. "GPU 利用率高但 tokens/s 低"，请按现象→阶段→资源→kernel 走一遍排查。（Playbook 3）
21. torch.profiler、Nsight Systems、Nsight Compute 三者分别回答什么问题、看哪一层？（§10）
22. "GPU 利用率低但请求排队"最可能的瓶颈层是哪里？怎么验证？（Playbook 4）

补充题（面向 msight/nsight 专家系统）：

23. 为什么专家系统规则不能只依赖 GPU utilization？请给出至少三个误判场景。
24. 设计一条“decode memory-bound”的规则，写出触发条件、归因阶段、验证指标和建议动作。
25. 设计一条“训练 straggler”的规则，写出如何定位慢 rank，以及如何区分降频、网络和数据倾斜。
26. 如果 TTFT 高、TPOT 正常、KV usage 贴顶，你如何判断是 queue/admission 问题还是 prefill 计算问题？
27. 如果训练 step time 抖动，但 loss 和 grad norm 正常，你会优先查哪些性能链路？
28. 什么是“阶段标签”？为什么没有阶段标签时，kernel timeline 很难直接产生高质量诊断？
29. 训练和推理的 timeline 结构有什么本质不同？为什么训练更周期性、推理更请求驱动？
30. 如果 nsys 显示 GPU timeline 有周期性 gap，你如何判断是 CPU launch、同步点、DataLoader 还是 scheduler 问题？
31. 如果 ncu 显示某 attention kernel memory-bound，你如何判断这是否值得优化，而不是被其他阶段掩盖？
32. 请把一个专家系统输出写完整：诊断结论、证据、置信度、下一步验证、建议动作。

## 15. 完成标准

学完这份文档，你应当能够：

- **建立分层心智**：拿到任何现象，能自上而下走"现象→阶段→资源→kernel"，而不是条件反射看 GPU 利用率。
- **讲透 roofline**：能用算术强度解释任意算子是 compute-bound 还是 memory-bound，并据此解释 decode 慢、continuous batching 有用、Flash/Paged Attention 为何快。
- **区分两个利用率**：能清楚说明 MFU 与 GPU utilization 的差别，并知道低效率藏在哪些环节。
- **每个指标讲原理**：对服务/框架/GPU/通信/存储各层指标，都能回答"它说明什么、为什么、异常时指向哪一层"。
- **理解 CUDA 异步模型**：能解释 GPU 时间线空洞的成因，识别同步陷阱，说清 CUDA Graph 和 kernel 融合的价值。
- **选对工具**：面对不同问题，能选择正确的工具并知道它看哪一层。
- **独立跑 playbook**：对六个典型场景，能独立完成"现象→逐层推理→根因→验证"的排障闭环。
- **落到硅片**：不满足于"利用率高"，能追问"算子真正跑在显卡上的效率"，这正是岗位核心能力。

面向你的专家系统背景，还应额外做到：

- **建立事件模型**：能说清训练 step、推理请求、GPU kernel 三类事件分别需要哪些字段，为什么这些字段能支撑归因。
- **写出阶段标签**：能为训练标注 data/forward/backward/communication/optimizer，为推理标注 queue/prefill/decode/sampling/KV management。
- **设计规则模板**：任意规则都能写出 symptom、scope、stage、conditions、confidence、explanation、verify_next、actions。
- **避免单指标误判**：看到 GPU utilization、HBM bandwidth、occupancy、SM utilization 任一指标，都知道必须结合阶段和其他指标解释。
- **统一训练和推理诊断**：能把训练 step 诊断与推理请求生命周期诊断放进同一套“现象→阶段→资源→kernel→动作”的框架。
- **输出可执行结论**：专家系统结论不止是“可能慢”，而是能给出证据链、置信度、下一步验证和优化方向。

参考：[大模型训练流程.md](./大模型训练流程.md) ｜ [大模型推理流程.md](./大模型推理流程.md)

## 16. 面向专家系统的可观测规则草案（补充）

本节把前面的指标、roofline、工具和 playbook 转成更接近 msight/nsight expert system 的规则骨架。实际落地时，规则需要结合你们平台的指标名、采样窗口和阈值校准。

### 16.1 训练规则

```text
规则：训练 step time 上升，且 NCCL 占比同步上升
归因：communication 瓶颈
证据：comm_time / step_time 上升；NCCL all-reduce 或 reduce-scatter 耗时增加；SM 利用率在通信段下降；多个 rank 等待 collective 完成。
验证：检查 rank 间 step time 分布、NCCL op size、NVLink/RDMA 带宽、RDMA error、是否存在慢 rank。
动作：优化通信拓扑，调整 DP/TP/FSDP 切分，启用通信计算重叠，排查网络或慢卡。
```

```text
规则：训练 step time 抖动，某个 rank 总是落后
归因：rank straggler
证据：同一 step 内慢 rank 的 forward/backward/comm 时间均偏长或某一段明显偏长；其他 rank 等待。
验证：查看该 rank 的 clock、temperature、power、ECC/Xid、data loading time、样本长度分布。
动作：隔离坏卡/降频卡，均衡数据，检查节点网络，必要时重启或迁移 rank。
```

```text
规则：训练 OOM 发生在 forward 后段，且 peak memory 随 batch×seq 增长
归因：activation 显存过高
证据：显存曲线在 forward 逐层爬升，backward 释放；参数/优化器状态相对固定；增大 seq_len 后峰值明显上升。
验证：memory snapshot、activation checkpointing 对比实验、batch/seq scaling。
动作：开启 gradient checkpointing，减小 micro batch 或 seq_len，使用 Flash Attention，调整并行策略。
```

```text
规则：loss spike 与 grad norm 暴涨同时出现，但 step time 无明显异常
归因：训练数值/数据问题优先，不是性能瓶颈
证据：loss、grad norm、overflow/NaN 指标异常；GPU 指标无同步异常。
验证：检查 LR schedule、异常 batch、fp16 loss scaling、数据样本。
动作：降学习率、梯度裁剪、过滤脏数据、改 bf16 或调整 loss scaling。
```

### 16.2 推理规则

```text
规则：TTFT 高，queue time 高，GPU 利用率不高
归因：admission/KV 容量瓶颈，而非 GPU 算力瓶颈
证据：waiting requests 增加；KV usage 贴顶；free blocks 低；GPU timeline 没有对应 prefill kernel。
验证：KV block 分配日志、max_num_seqs、max_model_len、preemption/recompute。
动作：增加 KV 空间、降低并发上限、缩短上下文、隔离长请求、优化 admission。
```

```text
规则：TTFT 高，queue time 正常，prefill time 与 prompt length 强相关
归因：prefill compute-bound
证据：prefill kernel 占 TTFT 大头；SM/TC 利用较高；prompt token p95/p99 增大；prefix cache hit 低。
验证：按 prompt length 分桶统计 TTFT，检查 prefix cache 命中和 FlashAttention kernel。
动作：启用 prefix cache、chunked prefill，限制超长 prompt，优化 prefill batch tokens。
```

```text
规则：TPOT 高，HBM 带宽高，SM/TC 利用低
归因：decode memory-bound
证据：decode 阶段 Q 长度=1，小 kernel 循环；HBM 接近瓶颈；active seq_len 高；TTFT/queue 正常。
验证：seq_len 分布、decode batch size、KV bytes/token、decode attention kernel 类型。
动作：提高有效 batching、限制长上下文、KV quant、优化 decode kernel、考虑 PD 分离。
```

```text
规则：p99 TPOT 尖刺与 prefill 大 kernel 重叠
归因：长 prefill 干扰 decode
证据：ITL 尖刺时 timeline 出现长 prefill；decode 请求等待；chunked prefill 未开启或 chunk 太大。
验证：prefill/decode 调度时间线、chunked prefill 配置、请求长度分布。
动作：开启/调小 chunked prefill，提升 decode 优先级，长短请求隔离，考虑 PD 分离。
```

### 16.3 GPU/kernel 规则

```text
规则：GPU utilization 高，但 MFU 低，HBM bandwidth 高
归因：memory-bound 工作负载
证据：GPU 长时间有 kernel；MFU 低；dram throughput 高；ncu roofline 落在斜线段。
验证：定位对应阶段是 decode、attention、optimizer 还是 elementwise；检查 bytes/FLOPs。
动作：减少 HBM 读写、kernel fusion、FlashAttention、增大 batch、改善数据布局。
```

```text
规则：Tensor Core utilization 低，但热点算子应为 GEMM
归因：dtype/shape/kernel 选择问题
证据：matmul kernel TC 利用低；dtype 非 fp16/bf16/fp8；维度未对齐；存在 padding 浪费或 fallback kernel。
验证：检查模型 dtype、矩阵 M/N/K、kernel name、padding ratio。
动作：启用混合精度，调整 batch/hidden/head 维度对齐，选择优化 kernel 或编译路径。
```

```text
规则：GPU timeline 周期性空洞，CPU 线程繁忙
归因：CPU launch/scheduler/data pipeline 瓶颈
证据：kernel 间 gap 增大；CPU 调度、tokenizer、DataLoader 或 Python 线程忙；SM 空闲。
验证：torch profiler CPU time、nsys CPU thread timeline、是否存在 `.item()`/同步点、CUDA Graph 是否启用。
动作：减少同步，启用 CUDA Graph，优化 tokenizer/DataLoader，移动采样或调度热点。
```

```text
规则：clock 降低且 temperature/power 异常，性能同步下降
归因：thermal/power throttling 或硬件健康问题
证据：GPU clock 下降；temperature 接近阈值或 power cap；step time/TPOT 同步变差。
验证：DCGM 时序、风扇/散热、节点位置、ECC/Xid。
动作：硬件运维排查，降载或迁移任务，隔离问题卡。
```

### 16.4 规则输出格式建议

推荐专家系统输出固定包含五段：

```text
结论：最可能的瓶颈阶段和资源类型。
证据：列出支持该结论的指标组合，而不是单个指标。
置信度：高/中/低，并说明缺失哪些证据会降低置信度。
下一步验证：建议用户继续看哪个 trace、指标或分桶统计。
建议动作：给出工程上可执行的调参、调度、kernel、系统或硬件处理方向。
```

示例：

```text
结论：当前 TPOT 上升更可能来自 decode memory-bound，而不是 GPU 算力不足。
证据：TTFT 和 queue time 正常；decode 阶段 HBM 带宽接近峰值；SM/TC 利用率较低；active seq_len p95 上升；KV usage 高但未触发 preemption。
置信度：高。
下一步验证：按 seq_len 分桶统计 TPOT，并检查 decode attention kernel 是否为优化实现。
建议动作：限制超长上下文或做长短请求隔离；提高有效 decode batch；评估 KV quant；必要时采用 PD 分离。
```

这类输出比“GPU 利用率异常”更有价值，因为它把现象、阶段、资源、证据和动作闭环了。
