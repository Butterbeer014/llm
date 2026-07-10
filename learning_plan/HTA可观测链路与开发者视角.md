# HTA 可观测链路与开发者视角（新人上手版）

> 交叉引用：[大模型可观测与GPU可观测.md](./大模型可观测与GPU可观测.md) ｜ [tasks/07_PyTorchProfiler与Operator到Kernel.md](./tasks/07_PyTorchProfiler与Operator到Kernel.md) ｜ [tasks/08_GPU可观测指标地图与工具分层.md](./tasks/08_GPU可观测指标地图与工具分层.md)

## 0. 这份文档解决什么问题

前面那份《大模型可观测与GPU可观测》是"排障者视角"——拿到指标怎么推因果。这份是**"HTA 开发者视角"**：你现在坐在一个做 Holistic Trace Analysis（类 HTA）的组里，要往这个工具本身加分析、修 bug、改解析。那你必须回答的不是"decode 为什么慢"，而是：

```text
一条 trace 从 GPU 上的一次 kernel 执行，到最后 HTA 输出的一张"idle time breakdown"图，中间经过了哪些环节？
每个环节的数据长什么样、字段是什么、谁生产、谁消费？
HTA 的每个分析功能，底层到底在这份数据上做了什么计算？
我要新增一个分析，需要 join 哪些字段、按什么粒度聚合？
```

一句话：**排障者消费结论，你生产结论。你要懂的是数据链路和算法，而不只是指标语义。**

本文按 **是什么 → 数据/字段 → 意义/怎么改** 三段式展开，术语首次出现给中英文对照。

## 1. 全链路总览：一次 kernel 执行如何变成一个分析结论

先建立整条链路的心智图。这是你入职第一周必须能默画出来的图：

```text
① 硬件执行层    : GPU 上真实跑了一个 kernel / memcpy / NCCL 通信
        │         （物理事件：什么时候开始、什么时候结束、在哪个 stream）
        ▼
② 采集层 CUPTI  : NVIDIA 的 CUPTI (CUDA Profiling Tools Interface) 从驱动侧
        │         拿到 kernel/runtime/memcpy 的时间戳和元数据
        ▼
③ 框架采集层    : PyTorch Profiler (底层是 Kineto 库) 把 CUPTI 事件 +
        │         CPU 侧的 operator/python 调用 合并成统一事件流
        ▼
④ 序列化层      : 导出成 Chrome Trace 格式的 JSON (.json / .json.gz)
        │         每个 rank 一个文件，这是 HTA 的输入
        ▼
⑤ HTA 解析层    : 读 JSON → 解析成 DataFrame (trace parsing)
        │         建立 symbol table、给事件分类、join CPU↔GPU
        ▼
⑥ HTA 分析层    : 在 DataFrame 上跑各种分析 (temporal breakdown、
        │         idle breakdown、kernel breakdown、comm overlap ...)
        ▼
⑦ 输出层        : 表格 / Plotly 图 / 增强 trace，交给用户或专家系统
```

**开发者的活主要在 ⑤⑥⑦**，但你必须理解 ①②③④，否则你不知道手里 DataFrame 的每一列**是怎么来的、可不可信、缺失时意味着什么**。

**关键认知**：HTA 不采集数据，它是**离线分析器（offline analyzer）**。它消费的是别人（PyTorch Profiler / Kineto）已经采好的 trace。所以你 80% 的困惑最终都要回到"输入这份 JSON 里到底有没有这个字段、这个字段准不准"。

## 2. 采集侧：Kineto / CUPTI 是数据的源头（你要懂到什么程度）

你不一定要写 CUPTI 代码，但要懂它给了什么、丢了什么。

### 2.1 CUPTI：GPU 事件的唯一真相来源

**是什么**：CUPTI 是 NVIDIA 提供的性能采集接口。GPU 上的 kernel 执行、内存拷贝、CUDA runtime 调用（如 `cudaLaunchKernel`）都由 CUPTI 打上时间戳报出来。**没有 CUPTI，就没有 GPU 侧的 timeline。**

**数据/字段**：CUPTI 报出的核心是几类 activity：
- `CUPTI_ACTIVITY_KIND_KERNEL`：一个 GPU kernel 的执行区间（start/end、device、stream、grid/block、寄存器数）。
- `CUPTI_ACTIVITY_KIND_RUNTIME`：一次 CPU 侧的 CUDA API 调用（如 `cudaLaunchKernel`、`cudaMemcpyAsync`）。
- `CUPTI_ACTIVITY_KIND_MEMCPY / MEMSET`：显存拷贝/置位。
- **correlation id（关联 ID）**：CUPTI 给每一对"CPU 侧 runtime 调用"和"它触发的 GPU 侧 kernel"打上**同一个 correlation id**。这是后面能把 CPU launch 和 GPU 执行连起来的物理基础，**记住这个词，它是整条链路里最重要的 join key**。

**意义/怎么用**：当 HTA 里某个 kernel 关联不到发起它的 CPU operator，根因往往在这里——correlation id 缺失或采集窗口没覆盖到。

### 2.2 Kineto：把 CPU 世界和 GPU 世界缝在一起

**是什么**：Kineto 是 PyTorch 的性能采集库（`torch.profiler` 底层就是它）。它做两件事：(1) 记录 CPU 侧的 PyTorch operator、Python 调用、用户 `record_function` 标签；(2) 通过 CUPTI 拿 GPU 侧事件；(3) 用 correlation id 把两边缝起来，导出统一的 Chrome Trace。

**数据/字段**：Kineto 引入了一个关键东西——**flow event（流事件）**，category 常见叫 `ac2g`（async CPU to GPU）。它是一条从"CPU launch 事件"指向"GPU kernel 事件"的**有向连线**，Chrome Trace 里用 `ph: "s"`（flow start）和 `ph: "f"`（flow finish）表示，靠 correlation id 配对。

**意义/怎么用**：这就是为什么 HTA 能画出"这个 GPU 空洞是因为 CPU 那边在忙 X"——它顺着 flow event/correlation id 反查到了发起方。你要新增任何"CPU↔GPU 归因"类分析，都得靠这套连线。

## 3. 核心中的核心：Chrome Trace 格式与字段（必须背下来）

这一节是你日常 debug 打开 JSON 第一眼要看的东西。**读不懂这份 JSON，就没法在 HTA 里干活。**

### 3.1 整体结构

导出的 trace 是一个 JSON，核心是 `traceEvents` 数组，每个元素是一个事件：

```json
{
  "traceEvents": [
    {
      "ph": "X",                    // 事件类型：X=完整区间事件(最常见)
      "name": "ampere_sgemm_128x64", // 事件名(kernel名/operator名)
      "cat": "kernel",              // category(分类)，见下表
      "pid": 0,                     // process id，GPU trace里常用来编码 device
      "tid": 7,                     // thread id，常用来编码 stream 或 CPU线程
      "ts": 1234567.8,              // 开始时间戳(微秒)
      "dur": 42.3,                  // 持续时间(微秒)
      "args": {                     // 关键元数据都在这
        "correlation": 998877,      // ← 关键 join key
        "stream": 7,
        "device": 0,
        "grid": [128,1,1],
        "block": [256,1,1]
      }
    }
  ],
  "distributedInfo": { "rank": 3, "world_size": 8 }
}
```

**要记住的字段**：`ph`、`cat`、`ts`、`dur`、`pid`、`tid`、`args.correlation`、`args.stream`、`args.device`。HTA 解析后，这些基本一一对应成 DataFrame 的列。

### 3.2 category（分类）——HTA 一切分析的分类基础

`cat` 字段把事件分成几大类，HTA 的很多分析本质就是"按 category 分桶后聚合时间"：

| category | 含义 | 在哪条时间线 | HTA 用它干什么 |
|---|---|---|---|
| `cpu_op` | PyTorch operator（aten::mm 等） | CPU | 找发起 kernel 的算子、frequent pattern |
| `cuda_runtime` / `runtime` | CUDA API 调用（cudaLaunchKernel） | CPU | 算 kernel launch 开销、连 correlation |
| `kernel` | GPU 上真正执行的 kernel | GPU | 算 compute 时间、kernel breakdown |
| `gpu_memcpy` | 显存拷贝 (H2D/D2H/D2D) | GPU | 算 memory 时间、memcpy 带宽 |
| `gpu_memset` | 显存置位 | GPU | 归入 memory 类 |
| `kernel`(NCCL) | NCCL 通信 kernel（名字含 nccl/allreduce 等） | GPU | 算 communication 时间、comm/compute overlap |
| `python_function` | Python 调用栈 | CPU | 归因到用户代码 |
| `user_annotation` | `record_function`/NVTX 打的标签 | CPU | 划分 prefill/decode/forward 等阶段 |
| `ac2g` / flow | CPU→GPU 连线 | 跨线 | 反查 kernel 的发起方 |

**开发者要点**：HTA 区分"GPU 时间花在计算、通信还是访存"，靠的就是 category + kernel 名字模式匹配（NCCL kernel 通过名字识别成通信）。你要加一类新事件的处理，第一步永远是"它的 cat 是什么、名字有什么规律"。

### 3.3 correlation id：把两条时间线缝起来的针

再强调一次，因为它太重要：

**原理**：CPU 上一个 `cudaLaunchKernel`（cat=`cuda_runtime`）事件和 GPU 上被它启动的 kernel（cat=`kernel`）事件，**带同一个 `args.correlation`**。HTA 解析时对这个字段做 join，就得到了"每个 GPU kernel 是被哪个 CPU 调用、进而被哪个 PyTorch operator 发起的"。

**这条 join 支撑了至少三个分析**：
- **Frequent CUDA Kernel Patterns**：kernel → correlation → 上溯到 cpu_op，才能统计"哪个 operator 最常启动哪些 kernel"。
- **Kernel launch 归因**：CPU launch 事件的结束 到 GPU kernel 的开始 之间的间隔，就是 launch 延迟/排队。
- **Critical path**：要在 CPU 和 GPU 事件间连边，靠的就是这套关联。

**你会踩的坑**：correlation id 在**单个 rank 内**唯一，跨 rank 会重复。多卡分析时不能只用 correlation 做全局 key，要 `(rank, correlation)` 组合。

## 4. HTA 解析层：JSON 是怎么变成 DataFrame 的

这是你改代码最常碰的一层。

**流程**：
```text
读 .json/.json.gz
  → 解析 traceEvents 成一张大 DataFrame（每行一个事件）
  → 建 symbol table：把重复出现的 name/cat 字符串编码成整数 id（省内存，trace 动辄百万行）
  → 分类：给每行标上 stream / device / category 归一化后的类型
  → CPU↔GPU 关联：用 correlation 把 launch 和 kernel 连成对
  → 多 rank：每个 rank 一个 DataFrame，用 trace 目录/文件名区分 rank
```

**开发者要点**：
- HTA 内部大量用 **symbol table（符号表）**——因为 kernel 名字是长字符串且高度重复，直接存字符串会爆内存。你在 DataFrame 里看到的常是 `name_id`（整数），要 join 回符号表才拿到人类可读名字。改分析时忘了这步，输出全是数字。
- trace 可能**很大**（几百 MB、上千万事件）。任何 O(n²) 的写法都会炸。聚合优先用向量化 / groupby，别写 Python 循环遍历事件。
- 时间戳单位是**微秒（μs）**，且是**采集机器的本地时钟**。多 rank 之间时钟**可能没对齐**，做跨 rank 的绝对时间比较前要小心（这是"comm overlap / straggler"分析里的经典陷阱）。

## 5. HTA 各分析功能拆解：底层到底在算什么

这是本文的重心。对每个功能，讲清楚 **它输出什么 → 用哪些字段怎么算 → 你要改它要动哪里**。

### 5.1 Temporal Breakdown（时间构成分解）

**输出**：每个 rank 的 GPU 时间被拆成四类占比——**计算(computation) / 通信(communication) / 内存(memory) / 空闲(idle)**。

**怎么算**：
```text
对每个 GPU stream 上的事件按 category 分组：
  computation  = 所有非通信 kernel 的 dur 之和
  communication= 名字匹配 NCCL/通信的 kernel 的 dur 之和
  memory       = gpu_memcpy + gpu_memset 的 dur 之和
  idle         = 该 rank 的 trace 总时间跨度 − 上面三类被占用的时间
```

**开发者要点**：idle 是**减出来的**，不是直接测的。所以 idle 的准确度取决于"总时间跨度"怎么定义（trace 首尾？某个标注区间？）。这是你调这个功能时最容易出分歧的地方。

### 5.2 Idle Time Breakdown（空闲时间归因）

**输出**：把上面那块 idle 进一步分成三类——**host wait（等 CPU）/ kernel wait（等前一个 kernel，即 launch 间隙太小算不上真空闲）/ unknown**。

**怎么算（核心逻辑）**：对 GPU stream 上相邻两个 kernel 之间的空隙，看这段空隙里 CPU 在干嘛：
```text
对每个 idle gap（前一个 kernel 结束 → 后一个 kernel 开始）：
  找到后一个 kernel 的 launch 事件（靠 correlation）
  如果 launch 发生在 gap 之后 → GPU 在等 CPU 发指令 → host wait
  如果 launch 已经在排队、只是短间隙     → kernel wait
  连不上 launch                          → unknown
```

**开发者要点**：这个分析**极度依赖 correlation id 和 flow event 的完整性**。如果 trace 采集时 CPU 侧记录不全，大量 gap 会落进 unknown，用户就会来问你"为什么全是 unknown"——答案通常在采集配置，不在 HTA。

### 5.3 Kernel Breakdown（热点 kernel）

**输出**：每个 rank 上耗时最长的 kernel 排名，以及按 kernel 类型（计算/通信/内存）的时间分布；跨 rank 看某类 kernel 的耗时分布（Kernel Duration Distribution）。

**怎么算**：按 `name_id` groupby，对 `dur` 求 sum / count / mean，排序取 top。跨 rank 就是把各 rank 的同名 kernel 放一起看分布。

**开发者要点**：这是最直接的 groupby 聚合，最容易上手。注意"同一个 kernel 名"在不同 shape 下性能差异巨大，纯按名字聚合会把不同 shape 混在一起——想细分要带上 grid/block 或 input shape（如果 trace 里有）。

### 5.4 Communication–Computation Overlap（通信计算重叠率）

**输出**：通信时间中有多大比例和计算**在时间上重叠**了。重叠越多，说明通信被计算"藏住"了，训练效率越高。

**怎么算**：
```text
对每个 rank：
  取所有 communication kernel 的时间区间 [start, end]
  取所有 computation kernel 的时间区间
  计算通信区间里，同时有计算在跑的那部分时长
  overlap% = 重叠时长 / 通信总时长
```
本质是**区间交集（interval overlap）**计算，通常用扫描线（sweep line）或区间树，别写双重循环。

**开发者要点**：这是判断"通信是不是暴露成瓶颈"的关键指标（对应上一份文档里的 all-reduce 占比、通信-计算重叠）。要注意通信和计算可能在**不同 stream**上并行，overlap 计算是跨 stream 的时间轴求交，不是同一条线上前后关系。

### 5.5 CUDA Kernel Launch Statistics（启动开销统计）

**输出**：三类问题 kernel 的分布——**duration 极小的 kernel**（多到 launch 开销都比执行久）、**duration 极大的 kernel**、**launch 到执行间隔过长的 kernel**。

**怎么算**：对每对 (launch 事件, kernel 事件)（靠 correlation 连起来）：
```text
launch_overhead = kernel.start − launch.end   （GPU 等了多久才开跑）
kernel_dur      = kernel.dur
按阈值分桶：短 kernel、长 kernel、launch 间隔大的 kernel
```

**开发者要点**：这直接对应上一份文档 §7.3 的"CPU launch 瓶颈 / 该上 CUDA Graph"。你会用它来给出"这个负载 kernel 太碎、launch 开销占比高"的诊断。阈值是可调参数，别写死。

### 5.6 Frequent CUDA Kernel Patterns（高频 kernel 模式）

**输出**：哪个 PyTorch/用户 operator 最频繁地启动了哪些 kernel 序列。

**怎么算**：kernel → correlation → 上溯到 cpu_op（父 operator），统计 (operator, kernel) 组合的频次，找高频模式。

**开发者要点**：又一次依赖 correlation 的 CPU↔GPU 关联。它回答"优化哪个算子收益最大"（因为它启动的 kernel 最多）。

### 5.7 Augmented Counters（增强计数器 / 派生指标）

**输出**：往 trace 里**回写**一些派生的时间序列，比如**每个 stream 的 memcpy 带宽**、**每个 stream 上未完成（outstanding）的操作数**（队列深度）。产出一份"增强版 trace"可再导回 Chrome/Perfetto 看。

**怎么算**：
```text
memcpy 带宽 = memcpy 的字节数 / dur   （字节数从 args 拿）
outstanding ops = 在时间 t，已 launch 但未完成的 kernel 计数
                = 对每个事件的 start/end 做 +1/−1 扫描线
```

**开发者要点**：这类是"生产新信号"的活，是你从"用现有分析"进阶到"造分析"的典型练手项。核心技巧还是扫描线。

### 5.8 Trace Diff（trace 对比）

**输出**：两份 trace（如优化前 vs 优化后、正常 rank vs 慢 rank）的差异——哪些 kernel 变多/变少、变快/变慢。

**怎么算**：两边各自按 kernel 聚合，再对齐做差（count diff、duration diff）。难点是**对齐**：kernel 名字/顺序可能变，要做匹配。

**开发者要点**：这是回归分析和 straggler 定位的利器。"慢 rank vs 快 rank 的 trace diff"能直接指出慢在哪类 kernel。

### 5.9 Critical Path Analysis（关键路径分析，实验性）

**输出**：把整个执行建成一张 DAG（有向无环图），求关键路径，判断整体是 **CPU-bound / GPU compute-bound / communication-bound**，并能把关键路径可视化。

**怎么算**：
```text
把事件建成图节点，边有两类：
  时序边：同一 stream/线程上前后事件
  依赖边：CPU launch → GPU kernel（correlation）、同步点、通信依赖
求从头到尾最长路径 = 关键路径
关键路径上哪类事件占比最大 → 系统整体瓶颈类型
```

**开发者要点**：这是 HTA 里算法最重的分析，也是最能体现"holistic（整体）"的地方——它不看单点，而看"哪条链决定了端到端时间"。理解它需要图算法基础。这也是你从"分桶聚合"跃迁到"真正的性能建模"的分水岭。

### 5.10 CUPTI Counter Analysis（硬件计数器归因，实验性）

**输出**：把 kernel 级的硬件性能计数器（如访存量、算力利用）归因到 PyTorch operator，辅助 roofline 分析。

**怎么算**：需要采集时额外开 CUPTI counter，trace 里带上 per-kernel 的硬件计数器，再 join 回 operator。

**开发者要点**：这是 HTA 触达"硅片级"的入口，直接连上另一份文档的 roofline。数据依赖最重（要专门的采集配置），能落地的场景有限，但价值最高。

## 6. 一张对照表：功能 ↔ 依赖字段 ↔ 核心算法

拿到任何一个功能需求，先查这张表，就知道该关心哪些数据、用什么算法套路。

| 功能 | 关键输入字段 | 核心算法套路 | 最容易出问题的地方 |
|---|---|---|---|
| Temporal Breakdown | cat, dur, stream | 按 category groupby 求和 | idle = 总跨度减出来，跨度定义有歧义 |
| Idle Time Breakdown | kernel gap, correlation, launch ts | 相邻 kernel 间隙分类 | correlation 缺失 → 全 unknown |
| Kernel Breakdown | name_id, dur | groupby + topN | 不同 shape 同名混在一起 |
| Comm-Compute Overlap | cat, start, end, stream | 跨 stream 区间求交(扫描线) | 时钟对齐、多 stream |
| Kernel Launch Stats | correlation, launch/kernel ts+dur | 配对求间隔 + 阈值分桶 | 阈值写死、launch 连不上 |
| Frequent Patterns | correlation, cpu_op, kernel | CPU↔GPU 上溯 + 频次统计 | 父算子归属 |
| Augmented Counters | args(bytes), start/end | 扫描线求带宽/队列深度 | 字节字段缺失 |
| Trace Diff | 两份聚合结果 | 聚合后对齐做差 | kernel 匹配/对齐 |
| Critical Path | 全部事件 + 依赖边 | 建 DAG 求最长路 | 依赖边建模、图规模 |
| CUPTI Counters | per-kernel HW counter | counter join operator | 需专门采集配置 |

**规律看出来了吗**：绝大多数分析的底层只有三种套路——**(1) 按 category/name groupby 聚合、(2) 靠 correlation 做 CPU↔GPU join、(3) 扫描线/区间运算**。你把这三样吃透，HTA 里 80% 的分析都能读懂和上手改。

## 7. 新人开发者的核心知识清单（按优先级）

按"你入职后被指派任务时，用到的频率"排序：

**第一优先（天天用，不懂寸步难行）**：
1. Chrome Trace 事件格式：ph / cat / ts / dur / pid / tid / args（§3.1）。
2. category 的语义分类，尤其 cpu_op / cuda_runtime / kernel / gpu_memcpy / NCCL kernel（§3.2）。
3. correlation id 如何连接 CPU launch 与 GPU kernel（§3.3）——**这是最高频的 join**。
4. DataFrame + symbol table 的组织方式，向量化/groupby 而非循环（§4）。

**第二优先（做具体分析时用）**：
5. 三种核心算法套路：groupby 聚合、correlation join、扫描线区间运算（§6）。
6. computation / communication / memory / idle 的划分逻辑（§5.1、§5.2）。
7. 多 rank trace 的组织：每 rank 一个文件、correlation 跨 rank 会重复、时钟不一定对齐（§4）。

**第三优先（进阶 / 特定任务）**：
8. NCCL 通信 kernel 如何靠名字识别、comm-compute overlap 的区间求交（§5.4）。
9. 关键路径的 DAG 建模与图算法（§5.9）。
10. CUPTI counter → roofline 的硬件归因链路（§5.10），需要回看另一份文档的 roofline 部分。

**贯穿始终的心态**：遇到分析结果不对，先问**"是输入 trace 的问题还是我的算法问题"**。HTA 是消费者，很多"bug"其实是采集侧（Kineto 配置、CUPTI 缺字段、采集窗口）的问题。学会用一个最小 trace 手动核对，是你最值钱的调试技能。

## 8. 一条端到端例子：把"decode 很慢"追到 HTA 里

把整条链路串起来，感受开发者视角和排障者视角的差别。

**排障者说**："TPOT 高，怀疑 decode memory-bound。"

**HTA 开发者要做的**：
```text
1. 用户给你一份 decode 阶段的 Kineto trace（.json.gz）。
2. HTA 解析成 DataFrame：百万级事件，含 kernel/runtime/memcpy/nccl。
3. 跑 Temporal Breakdown：看这段时间 computation vs idle 占比。
   → 若 idle 高，跑 Idle Breakdown：是 host wait（CPU launch 跟不上）
     还是 kernel wait？decode 小 kernel 多，常是 host wait / launch 开销大。
4. 跑 Kernel Launch Stats：确认是不是大量极短 kernel + launch 间隔大
   → 实锤"kernel 太碎、该上 CUDA Graph"。
5. 跑 Kernel Breakdown：看 attention/GEMM kernel 的绝对耗时，
   结合 shape 判断 memory-bound（这一步要 CUPTI counter 才能真正确认算力/带宽）。
6. 输出：不是"decode 慢"，而是"decode 阶段 GPU idle 40% 且以 host wait 为主，
   kernel 平均 dur 8μs 但相邻 launch 间隔 15μs，属 CPU launch 瓶颈，
   建议启用 CUDA Graph；证据来自 idle breakdown + launch stats。"
```

看出区别了吗：**排障者给结论，你给的是"从哪份数据、跑了哪个分析、看了哪几列、得出证据链"**。你的价值是让 §16（另一份文档）那套"结论+证据+置信度+下一步"能真正从原始 trace 自动生成出来。

## 9. 自测题（能讲出"数据从哪来、怎么算"才算过）

1. 画出从 GPU kernel 执行到 HTA 输出一张图的完整链路，标出每层谁生产数据。（§1）
2. correlation id 是什么？它连接哪两类事件？缺了它哪些分析会失效？（§3.3、§6）
3. Chrome Trace 里 `cat` 有哪些常见取值？HTA 怎么用它区分计算/通信/内存？（§3.2）
4. Temporal Breakdown 里的 idle 是测出来的还是算出来的？这带来什么坑？（§5.1）
5. Idle Time Breakdown 怎么区分 host wait 和 kernel wait？依赖哪个字段？（§5.2）
6. Comm-Compute Overlap 本质是什么运算？为什么要跨 stream？（§5.4）
7. HTA 里最常用的三种算法套路是什么？各举一个用到它的功能。（§6）
8. 多 rank 分析时，为什么不能只用 correlation 做全局 key？（§3.3、§4）
9. symbol table 是干嘛的？不用它会怎样？（§4）
10. 用户抱怨 idle breakdown 全是 unknown，你先怀疑哪一层？为什么？（§5.2、§7）
11. Critical Path 分析比其他分析"高级"在哪？它回答什么单点分析回答不了的问题？（§5.9）
12. 把"decode 慢"从一份 trace 追到一个带证据的诊断，你会依次跑哪些 HTA 分析？（§8）

## 10. 完成标准

学完这份文档，你应当能：

- **默画全链路**：从 CUPTI → Kineto → Chrome Trace JSON → HTA 解析 → 分析 → 输出，说清每层的数据形态和职责。
- **读懂 trace JSON**：拿到一份 .json，能指出 kernel、launch、memcpy、通信事件，并用 correlation 手动把一对 CPU/GPU 事件连起来。
- **拆解任一 HTA 功能**：说清它输出什么、用哪些字段、什么算法、最容易在哪出错。
- **归纳算法套路**：把大多数分析归到 groupby 聚合 / correlation join / 扫描线区间运算 三类。
- **分清责任边界**：遇到异常结果，能判断是输入 trace（采集侧）问题还是 HTA 算法问题。
- **衔接排障视角**：能把这份"数据链路"和另一份"因果推理"接起来，理解自己造的分析最终服务于什么诊断。

参考：[大模型可观测与GPU可观测.md](./大模型可观测与GPU可观测.md)（排障者视角、roofline、专家系统规则）｜ [tasks/07_PyTorchProfiler与Operator到Kernel.md](./tasks/07_PyTorchProfiler与Operator到Kernel.md)（operator↔kernel）｜ [tasks/08_GPU可观测指标地图与工具分层.md](./tasks/08_GPU可观测指标地图与工具分层.md)（工具分层）
