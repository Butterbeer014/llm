try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


# 这组样本使用二维输入，目标关系设为 y = 2*x1 + 3*x2 + 1。
# 这样可以把注意力放在“特征维度如何流经模块”上，而不是一元线性关系本身。
x = torch.tensor(
    [
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 0.0],
        [0.0, 4.0],
    ],
    dtype=torch.float32,
)
y = torch.tensor([[9.0], [8.0], [7.0], [13.0]], dtype=torch.float32)

print("x.shape =", x.shape)
print("y.shape =", y.shape)
print("x.dtype =", x.dtype)
print("x.device =", x.device)

# TensorDataset 把特征和标签按样本维度绑定；
# DataLoader 再把它们按 batch 切出来，这里每次取 2 条样本。
dataset = TensorDataset(x, y)
dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

# Sequential 是最简单的“按顺序串层”写法：
# 第一层把 2 维输入映射到 8 维隐藏表示，再交给后续层处理。
model = torch.nn.Sequential(
    torch.nn.Linear(2, 8),  # 输入维度为 2，输出维度为 8
    torch.nn.ReLU(),  # 8 个神经元，每个神经元的输出范围为 [0, +inf)
    torch.nn.Dropout(p=0.5),  # 50% 的概率随机丢弃神经元
    torch.nn.Linear(8, 1),  # 输出维度为 1，对应一个标量回归结果
)

print("parameter count =", sum(p.numel() for p in model.parameters()))
print("first weight shape =", model[0].weight.shape)  # (8, 2)

# 一个 batch 的形状通常是 [batch_size, feature_dim]。
batch_x, batch_y = next(iter(dataloader))
print("batch_x.shape =", batch_x.shape, "batch_y.shape =", batch_y.shape)  # (2, 2), (2, 1)

# train() 会把模块切到训练模式。
# 这里最关键的变化来自 Dropout：同一输入前向两次，输出往往不同。
model.train()
train_out_1 = model(batch_x)
train_out_2 = model(batch_x)

print("model.training after train() =", model.training)
print("train_out_1.requires_grad =", train_out_1.requires_grad)
print("train mode outputs equal =", torch.allclose(train_out_1, train_out_2))

# eval() 会关闭 Dropout / BatchNorm 的训练行为，但不会自动关闭梯度。
# 所以推理阶段通常还会配合 no_grad() 或 inference_mode()。
model.eval()
with torch.no_grad():
    eval_out_1 = model(batch_x)
    eval_out_2 = model(batch_x)

print("model.training after eval() =", model.training)
print("eval_out_1.requires_grad =", eval_out_1.requires_grad)
print("eval mode outputs equal =", torch.allclose(eval_out_1, eval_out_2))

# inference_mode() 比 no_grad() 更激进，专门为推理路径设计。
with torch.inference_mode():
    infer_out = model(batch_x)

print("inference_mode output shape =", infer_out.shape)
