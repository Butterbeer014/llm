# 学习文档索引

从现在开始，每个学习任务单独记录在一个独立文档中。

使用规则：

1. 一个学习任务对应一个文档。
2. 每个文档只解决一个明确目标，不混多个主题。
3. 每个文档至少包含：目标、必会概念、最小代码、检查题、完成标准。
4. 新任务创建时，先复制 `task_learning_note_template.md`，再补充具体内容。

当前任务列表：

综合复习（按训练 / 推理 / 可观测三条主线重构，重点讲原理和意义）：

- [大模型训练流程.md](./大模型训练流程.md) —— 面向 GPU 可观测/msight 背景，从一批文本到一次参数更新：训练 loop、Transformer、Flash Attention、显存、trace 映射
- [大模型推理流程.md](./大模型推理流程.md) —— 从 prompt 到流式输出：prefill/decode、KV cache、Flash/PagedAttention、serving 与调度
- [大模型可观测与GPU可观测.md](./大模型可观测与GPU可观测.md) —— 把现象落到层级：GPU 架构、roofline、指标因果链、排障 playbook
- [HTA可观测链路与开发者视角.md](./HTA可观测链路与开发者视角.md) —— 站在 HTA 开发者视角：从 CUPTI/Kineto 到 Chrome Trace JSON 到分析输出的完整数据链路、trace 字段、correlation id、每个分析功能的底层算法

更全局的系统视角与旧版综合笔记：

- [大模型训练推理到千卡集群全流程.md](./大模型训练推理到千卡集群全流程.md)
- [LLM训练与推理全流程复习笔记.md](./LLM训练与推理全流程复习笔记.md)（旧版，已被上面三份重构替代）

分任务笔记：

1. [01_机器学习最小心智模型.md](./tasks/01_机器学习最小心智模型.md)
2. [02_PyTorch最小训练闭环.md](./tasks/02_PyTorch最小训练闭环.md)
3. [03_PyTorch张量模块与训练推理模式.md](./tasks/03_PyTorch张量模块与训练推理模式.md)
4. [03_5_从线性层到最小LLM前向过程.md](./tasks/03_5_从线性层到最小LLM前向过程.md)
5. [04_Transformer最小结构与LLM直觉.md](./tasks/04_Transformer最小结构与LLM直觉.md)
6. [04_5_LLM最小训练流程与NextTokenLoss.md](./tasks/04_5_LLM最小训练流程与NextTokenLoss.md)
7. [05_LLM最小推理流程与KVCache.md](./tasks/05_LLM最小推理流程与KVCache.md)
8. [06_vLLM与SGLang请求路径和核心指标.md](./tasks/06_vLLM与SGLang请求路径和核心指标.md)
9. [07_PyTorchProfiler与Operator到Kernel.md](./tasks/07_PyTorchProfiler与Operator到Kernel.md)
10. [08_GPU可观测指标地图与工具分层.md](./tasks/08_GPU可观测指标地图与工具分层.md)
11. [09_LLM性能现象分层排障.md](./tasks/09_LLM性能现象分层排障.md)

后续我会按这个索引继续新增，不把不同任务混写在同一页里。
