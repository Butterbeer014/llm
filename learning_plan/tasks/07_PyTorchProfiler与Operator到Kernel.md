# 任务 07：PyTorch Profiler 与 Operator 到 Kernel

## 1. 任务目标

- 这次学习结束后，你应该能解释 `torch.profiler` 能看到哪一层信息。
- 你应该能区分 PyTorch operator 和 CUDA kernel 不是一一对应关系。
- 你应该能用 `record_function` 给训练或推理阶段打标，方便在 profiler 结果里定位业务阶段。
- 你应该能知道 timeline 空洞、同步点、CPU/GPU copy 这些现象为什么会影响 GPU 利用率。

## 2. 你要先回答的问题

- 这个任务在整个学习路线里解决什么问题？
  - 它解决“已经知道 serving 指标，但还不知道如何从框架和算子层面定位时间花在哪里”的问题。
- 它和上一个任务、下一个任务怎么衔接？
  - 上一个任务 06 讲的是 vLLM/SGLang 请求路径和 TTFT、TPOT、tokens/s 等服务指标。
  - 这个任务 07 讲的是：当指标异常时，如何进入 PyTorch operator / CUDA kernel 层看时间分布。
  - 下一个任务会自然进入 GPU 可观测指标地图，比如 SM utilization、HBM bandwidth、显存、DCGM、Nsight。

## 3. 必须掌握的知识点

这一节不能只写“要记住什么”，还必须写清楚“为什么这么说”。

### 3.1 核心概念与理论支撑

#### 知识点 1：`torch.profiler` 主要回答“时间花在哪些 PyTorch operator 上”

- 结论：
  - PyTorch profiler 可以采集 CPU activity。
  - 在有 CUDA 的环境里，它也可以采集 CUDA activity。
  - 它适合先定位哪个 operator、哪个代码阶段最耗时。
- 理论依据：
  - 训练和推理程序最终由大量框架 operator 组成。
  - 如果不知道时间花在哪里，就无法判断瓶颈是在数据、模型、CPU 调度还是 GPU 计算。
- 材料支撑：
  - 官方文档约定：`torch.profiler` 提供 CPU/CUDA activity、算子耗时、内存统计、trace 导出等能力。
- 学习要求：
  - 你必须能跑出 profiler 的 top operator 表。
  - 你必须能解释 `self CPU time` 和 `CPU total` 的区别。

#### 知识点 2：`record_function` 用来把业务阶段映射到 profiler 结果里

- 结论：
  - `record_function("name")` 可以给一段代码打标。
  - profiler 输出中会出现这个名字，方便你把业务阶段和底层 operator 对齐。
- 理论依据：
  - 只有 operator 表时，很难看出某个 operator 属于 prefill、decode、loss、optimizer 还是数据处理。
  - 手动阶段标记能减少定位成本。
- 材料支撑：
  - 官方文档约定：PyTorch profiler 支持 `record_function` 标记用户代码范围。
- 学习要求：
  - 你必须能给 `forward`、`loss`、`backward`、`optimizer_step` 这几个阶段打标。

#### 知识点 3：PyTorch operator 和 CUDA kernel 不是一一对应关系

- 结论：
  - 一个 PyTorch operator 可能触发一个或多个 CUDA kernel。
  - 多个操作也可能被编译器或框架融合成更少的 kernel。
  - 有些 operator 可能只在 CPU 上执行。
- 理论依据：
  - operator 是框架层抽象，kernel 是设备上执行的具体实现。
  - 两者处在不同抽象层，不能强行一一映射。
- 材料支撑：
  - 深度学习工程共识：框架 operator、backend library call、CUDA kernel 是分层关系。
  - 官方 profiler / Nsight 文档：不同工具观察不同层级。
- 学习要求：
  - 你必须能解释为什么 profiler 表里看到的 `aten::matmul` 不等于“就只有一个 GPU kernel”。

#### 知识点 4：同步点会让 CPU 等 GPU，导致时间线出现等待

- 结论：
  - CUDA 执行通常是异步的，CPU 发起 kernel 后不一定等待 GPU 完成。
  - `.item()`、显式 `torch.cuda.synchronize()`、GPU 到 CPU 的数据拷贝等操作可能触发同步。
- 理论依据：
  - 异步执行能提高吞吐，但一旦程序需要 GPU 结果回到 CPU，就必须等待前面的 GPU 工作完成。
  - 不必要的同步会破坏流水线，让 GPU 或 CPU 出现等待。
- 材料支撑：
  - CUDA/PyTorch 工程共识：GPU 异步执行与同步点是性能分析基本概念。
- 学习要求：
  - 你必须知道频繁 `.item()` 会让训练/推理测时变得不可靠。
  - 你必须知道 GPU profiling 时要警惕隐藏同步。

#### 知识点 5：timeline 空洞不一定是 GPU 慢，可能是 CPU 没及时喂活

- 结论：
  - GPU 时间线出现空洞，可能说明 GPU 在等 CPU、数据、调度或同步。
  - GPU 利用率低但请求排队时，瓶颈常常不在 GPU 算力本身。
- 理论依据：
  - GPU 是被 CPU/框架调度驱动的设备。
  - 如果 tokenizer、scheduler、DataLoader、Python 逻辑或网络阻塞，GPU 可能没有足够工作可执行。
- 材料支撑：
  - Nsight Systems / PyTorch profiler 工程实践共识：timeline 用来观察 CPU/GPU 协同关系。
- 学习要求：
  - 你必须能把服务层现象和 profiler 现象连起来：queue time、CPU 阻塞、kernel launch 间隔、GPU idle。

### 3.2 哪些内容属于“默认正确的基础真理”

- profiler 是定位耗时分布的工具，不是自动给出优化答案：工程共识
- operator 属于框架层，kernel 属于设备执行层：工程共识
- CUDA 执行通常是异步的：CUDA/PyTorch 官方行为与工程共识
- 同步点会让 CPU 等待 GPU：CUDA/PyTorch 官方行为与工程共识
- timeline 空洞需要结合 CPU、GPU、数据和调度一起解释：工程共识

### 3.3 你必须能自己讲清楚的话

```text
PyTorch profiler 先帮我看到时间花在哪些 operator 和代码阶段上；record_function 可以把 forward、loss、backward、optimizer 这些业务阶段标出来。有 CUDA 时，还能进一步看到 CUDA activity。但 PyTorch operator 不等于 CUDA kernel，一个 operator 可能展开成多个 kernel，也可能被融合。分析 GPU 利用率时，要特别注意同步点、CPU 没及时喂活、数据拷贝和 kernel launch 间隔。
```

### 3.4 常见误区

- 误区 1：profiler 表里最慢的 operator 就一定是唯一瓶颈
  - 不对。还要看调用次数、输入形状、CPU/GPU timeline、同步和数据加载。
- 误区 2：PyTorch operator 和 CUDA kernel 一一对应
  - 不对。它们属于不同抽象层。
- 误区 3：只要 GPU 利用率低，就说明模型太小
  - 不对。也可能是 CPU、调度、数据加载、同步或 batch 参数导致 GPU 没活干。
- 误区 4：`.item()` 只是取一个数字，不影响性能
  - 不对。在 CUDA 环境里它可能触发同步。

## 4. 推荐材料

### 4.1 必读

- PyTorch Profiler Recipe
  - https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- `torch.profiler` API
  - https://docs.pytorch.org/docs/stable/profiler.html
- PyTorch Performance Tuning Guide
  - https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html

### 4.2 选读

- Nsight Systems User Guide
  - https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- Nsight Compute Profiling Guide
  - https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html

### 4.3 阅读要求

- PyTorch profiler recipe：重点看如何包住代码、输出 top operators、导出 trace。
- `torch.profiler` API：重点知道 `activities`、`record_shapes`、`profile_memory`、`record_function`。
- Performance Tuning Guide：先建立哪些代码习惯会引入同步和额外开销的直觉。
- Nsight 文档：只建立工具分层，不要求现在会完整使用。

## 5. 最小代码示例

配套脚本路径：

- [learning_plan/code/task07_pytorch_profiler_operator_demo.py](C:/xuexi/llm/learning_plan/code/task07_pytorch_profiler_operator_demo.py)

核心代码如下：

```python
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    with record_function("forward"):
        pred = model(x)
    with record_function("loss"):
        loss = loss_fn(pred, y)
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer_step"):
        optimizer.step()

print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
```

如果在 Linux + NVIDIA GPU 环境中运行，可以把 `ProfilerActivity.CUDA` 加入 `activities`，再观察 CUDA time 和 kernel 相关信息。

## 6. 你要观察什么

- 输入是什么？
  - 一个小模型、一个 batch、一次训练 step。
- 中间发生了什么？
  - profiler 记录 CPU operator。
  - 有 CUDA 时也记录 CUDA activity。
  - `record_function` 标记了训练阶段。
- 输出是什么？
  - operator 耗时表。
  - 每个阶段的 profiler 条目。
  - 可选 trace 文件。
- 哪些变量最关键？
  - `self_cpu_time_total`
  - `cpu_time_total`
  - `self_cuda_time_total`
  - `cuda_time_total`
  - `record_shapes`

## 7. 学完后自测

1. `self CPU time` 和 `CPU total` 有什么区别？
2. `record_function` 解决什么问题？
3. 为什么 PyTorch operator 和 CUDA kernel 不是一一对应？
4. `.item()` 为什么可能造成同步？
5. GPU 利用率低但请求排队时，除了 GPU 算力不足，还可能有哪些原因？

## 8. 完成标准

- 能口头解释：
  - 你能解释 profiler 输出表的主要字段，并说清它处在哪个观测层级。
- 能手写最小代码：
  - 你能用 profiler 包住一次训练 step，并给关键阶段打标。
- 能指出常见错误：
  - 你能指出只看单个 operator、把 operator 当 kernel、忽略同步点的错误。

## 9. 后续衔接

- 学完这个，下一步进入：
  - Nsight Systems / Nsight Compute 分层
  - DCGM Exporter
  - GPU utilization / SM utilization / HBM bandwidth
  - 服务指标与 GPU 指标对齐
