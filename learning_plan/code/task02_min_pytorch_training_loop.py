try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


# 训练样本：
# x 是输入，y 是期望输出。
# 这组样本背后的规律是 y = 2x + 1。
x = torch.tensor([[1.0], [2.0], [3.0]])
y = torch.tensor([[3.0], [5.0], [7.0]])

# 一层线性模型：pred = weight * x + bias。
# PyTorch 会自动为这个模型创建可训练参数 weight 和 bias。
model = torch.nn.Linear(1, 1)

# MSELoss 用来衡量预测值和目标值差了多少。
# 训练的目标就是让这个 loss 逐步变小。
loss_fn = torch.nn.MSELoss()

# SGD 是优化器，它会根据梯度更新模型参数。
# lr 是学习率，控制每次参数更新的步子有多大。
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print("input shape:", x.shape, "dtype:", x.dtype, "device:", x.device)

for step in range(20):
    # 1. forward：
    # 把输入 x 送进当前模型，得到预测结果 pred。
    # 这一步只计算输出，不会更新参数。
    pred = model(x)

    # 2. loss：
    # 比较预测结果 pred 和标准答案 y。
    # loss 是一个标量，表示当前模型错了多少。
    loss = loss_fn(pred, y)

    # 3. 清空旧梯度：
    # PyTorch 默认会累积梯度，所以每一轮训练前要先清空上一轮的梯度。
    optimizer.zero_grad()

    # 4. backward：
    # 根据 loss 反向计算每个参数的梯度。
    # 执行完这一行后，model.weight.grad 和 model.bias.grad 里会有梯度值。
    loss.backward()

    # 在 optimizer.step() 之前读取梯度，
    # 这样可以观察优化器接下来会根据什么信号更新参数。
    weight_grad = model.weight.grad.item() # 权重梯度
    bias_grad = model.bias.grad.item() # 偏置梯度

    # 5. optimizer.step：
    # 真正更新 weight 和 bias 的是这一步。
    optimizer.step()

    # 读取更新后的参数，观察模型是否正在逼近 y = 2x + 1。
    weight = model.weight.item()
    bias = model.bias.item()

    print(
        f"step={step:02d} "
        f"loss={loss.item():.4f} "
        f"weight_grad={weight_grad:.4f} "
        f"bias_grad={bias_grad:.4f} "
        f"weight={weight:.4f} "
        f"bias={bias:.4f}"
    )
