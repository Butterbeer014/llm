try:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


# 统一选择运行设备，便于观察“同一段训练逻辑在 CPU / GPU 上的 profiler 输出”。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

activities = [ProfilerActivity.CPU]
if torch.cuda.is_available():
    activities.append(ProfilerActivity.CUDA)

torch.manual_seed(0)

x = torch.randn(64, 32, device=device) #初始化一个输入张量x，形状为64x32
y = torch.randn(64, 8, device=device) #初始化一个目标张量y，形状为64x8

# 一个最小两层 MLP，足够产生 matmul、激活、反向传播、优化器更新等常见算子。
model = torch.nn.Sequential(
    torch.nn.Linear(32, 64),
    torch.nn.ReLU(),#ReLU激活函数
    torch.nn.Linear(64, 8),
).to(device) #将模型移动到指定设备上

loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

print("device =", device)
print("profiler activities =", [activity.name for activity in activities])

# profile(...) 会在上下文内拦截 PyTorch 运算并累计统计。
# record_function(...) 则人为给一段代码打标签，方便在表格和 trace 里按阶段查看。
with profile(
    activities=activities,
    record_shapes=True,
    profile_memory=True,
    with_stack=False,
    acc_events=True,
) as prof:
    for step in range(5):
        with record_function("train_step"):
            with record_function("forward"):
                pred = model(x)

            with record_function("loss"):
                loss = loss_fn(pred, y)

            # zero_grad 也值得打点，因为大模型里它并非完全“免费”。
            with record_function("zero_grad"):
                optimizer.zero_grad(set_to_none=True)

            with record_function("backward"):
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

if torch.cuda.is_available():
    torch.cuda.synchronize()

print("\nTop operators by self CPU time:")
# self_cpu_time_total 只看算子自身耗时，不含它调用的子算子，更适合定位热点。
print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=12,
    )
)

if torch.cuda.is_available():
    print("\nTop operators by self CUDA time:")
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=12,
        )
    )
else:
    print("\nCUDA is not available in this environment; only CPU activity was recorded.")

trace_path = "learning_plan/code/task07_profiler_trace.json"
# 导出的 Chrome trace 可在 chrome://tracing 或 Perfetto 中看时间线。
prof.export_chrome_trace(trace_path)
print("\nChrome trace exported to", trace_path)
