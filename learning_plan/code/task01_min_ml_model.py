samples = [
    (1.0, 3.0),  # 训练样本: x=1 时，希望模型输出 y=3
    (2.0, 5.0),  # 这些点都满足 y = 2x + 1
    (3.0, 7.0),
]

w = 0.0  # 线性模型中的权重(weight)，控制 x 对结果的影响强度
b = 0.0  # 偏置(bias / intercept)，表示在 x=0 时模型的基础输出
lr = 0.1  # 学习率(learning rate)，决定每次参数更新时走多大一步

print("Training target: fit y = 2x + 1 from samples")
print(f"initial w={w:.4f} b={b:.4f} lr={lr:.4f}")
print()

for step in range(20):  # 训练 20 轮；每一轮都完整看一遍全部样本
    dw = 0.0  # 累积权重 w 的梯度
    db = 0.0  # 累积偏置 b 的梯度
    loss = 0.0  # 累积本轮总损失

    for x, y in samples:
        pred = w * x + b  # 线性模型: 预测值 = wx + b
        err = pred - y  # 误差 = 预测值 - 真实值；为正说明预测偏大
        loss += err * err  # 使用平方误差，误差越大，惩罚越重
        dw += 2 * err * x  # loss 对 w 的导数: d((wx+b-y)^2)/dw = 2 * err * x
        db += 2 * err  # loss 对 b 的导数: d((wx+b-y)^2)/db = 2 * err

    loss /= len(samples)  # 求平均损失，避免样本数变化时数值尺度不一致
    dw /= len(samples)  # 求平均梯度，相当于批量梯度下降(batch gradient descent)
    db /= len(samples)

    w -= lr * dw  # 梯度下降: 参数沿“让损失下降”的方向更新
    b -= lr * db

    print(
        f"step={step:02d} loss={loss:.6f} dw={dw:.6f} db={db:.6f} "
        f"w={w:.6f} b={b:.6f}"
    )

print()
print(f"final w={w:.6f} b={b:.6f}")  # 训练后参数应逐步接近真实答案 w=2, b=1
print("Expected trend: w -> 2, b -> 1, loss -> smaller")
