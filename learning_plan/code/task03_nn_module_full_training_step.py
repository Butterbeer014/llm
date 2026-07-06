try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


# 这个类就是“用 nn.Module 自己写一个模型”的最小例子。
# 对照 task02:
# - task02 直接写的是 model = torch.nn.Linear(1, 1)
# - 这里把同样的 Linear 层包进一个 Module 里
# 这样做的目的不是改变数学公式，而是学习 PyTorch 里更标准的模型组织方式。
class SimpleRegressor(torch.nn.Module):
    def __init__(self):
        # super().__init__() 会先把父类 nn.Module 初始化好。
        # 没有这一行，后面的层就不能被 PyTorch 正确注册到模型里。
        super().__init__()

        # 在 __init__() 里定义“模型里有哪些层”。
        # 这里仍然只放一个线性层，所以它和 task02 的数学形式完全一样:
        # pred = weight * x + bias
        self.linear = torch.nn.Linear(1, 1) # 输入维度为 1，输出维度为 1

    def forward(self, x):
        # 在 forward() 里定义“输入 x 如何流过这些层得到输出”。
        # 因为这里只有一个线性层，所以直接返回 self.linear(x)。
        # 以后模型复杂了，就会在这里写多层前向过程。
        return self.linear(x)


# 训练数据仍然沿用最简单的一元线性关系 y = 2x + 1。
# 对照 task02:
# - task02 直接把 x 和 y 整体喂给 model
# - 这里也先定义整体数据，但后面会交给 DataLoader 分 batch
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]], dtype=torch.float32)

# TensorDataset 的作用: 把输入 x 和标签 y 按样本一一配对。
# 配对之后，dataset[i] 取出来的就是第 i 个样本的 (x_i, y_i)。
dataset = TensorDataset(x, y)

# DataLoader 的作用: 不再一次性把全部数据喂给模型，而是按 batch 迭代提供数据。
# 这里 batch_size=2，表示每次训练只取 2 条样本。
# 对照 task02:
# - task02 的前向是 pred = model(x)
# - 这里会变成 pred = model(batch_x)
dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

# 这里实例化我们自己写的 Module。
# 注意: 现在 model 不再是“直接一个 Linear 对象”，而是“一个包含 Linear 层的模型对象”。
model = SimpleRegressor()

# 损失函数和 task02 一样，仍然是均方误差。
loss_fn = torch.nn.MSELoss()

# 优化器和 task02 一样，仍然是 SGD。
# 关键点在 model.parameters():
# 因为 self.linear 已经注册进了 nn.Module，
# 所以优化器能自动拿到它里面的 weight 和 bias。
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print("model parameter count =", sum(p.numel() for p in model.parameters()))

# epoch 表示“把整个数据集完整训练一遍”的次数。
# 因为这里一共有 4 个样本，batch_size=2，
# 所以每个 epoch 会跑 2 个 batch。
for epoch in range(20):
    # train() 是把模型切到训练模式。
    # 这个例子里没有 Dropout / BatchNorm，所以行为变化不明显；
    # 但标准训练代码仍然应该在训练前写上 model.train()。
    model.train()
    print(f"\n=== epoch {epoch} ===")

    # 从 dataloader 里一批一批取数据。
    # batch_x 是这一批输入，batch_y 是这一批标签。
    # 对照 task02:
    # - task02 用的是整块 x、y
    # - 这里用的是 batch_x、batch_y
    for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
        # 1. forward
        # 这一步和 task02 的 pred = model(x) 完全同角色，
        # 只是现在输入从整块 x 变成了一个 batch。
        pred = model(batch_x)

        # 2. loss
        # 比较当前预测 pred 和当前这批标签 batch_y 的差距。
        loss = loss_fn(pred, batch_y)

        # 3. zero_grad
        # 清空上一轮留下的梯度。
        # 对照 task02: 这一步完全一样。
        optimizer.zero_grad()

        # 4. backward
        # 根据 loss 反向传播，计算模型参数的梯度。
        # 执行后，model.linear.weight.grad 和 model.linear.bias.grad 里就有值了。
        loss.backward()

        # 这里把梯度单独读出来打印，是为了帮助你观察:
        # “loss.backward() 到底给参数算出了什么更新信号”
        weight_grad = model.linear.weight.grad.item()
        bias_grad = model.linear.bias.grad.item()

        # 5. optimizer.step
        # 用刚才算出的梯度去更新参数。
        # 对照 task02: 这一步也完全一样。
        optimizer.step()

        print(
            f"batch={batch_idx} "
            f"batch_x_shape={tuple(batch_x.shape)} "
            f"pred_shape={tuple(pred.shape)} "
            f"loss={loss.item():.4f} "
            f"weight_grad={weight_grad:.4f} "
            f"bias_grad={bias_grad:.4f} "
            f"weight={model.linear.weight.item():.4f} "
            f"bias={model.linear.bias.item():.4f}"
        )

# 训练结束后，切到 eval 模式，表示下面要做的是推理/评估，不是训练。
model.eval()

# no_grad() 表示下面这段前向计算不需要构建计算图，也不需要梯度。
# 常见推理代码基本都是 model.eval() + torch.no_grad() 配套使用。
with torch.no_grad():
    # 这里把全部 x 再送进模型，看看学到的最终效果。
    final_pred = model(x)

print("\nfinal prediction:")
print(final_pred,) # 预测值
print(y) # 真实值
print(final_pred - y) # 预测值与真实值的差值
