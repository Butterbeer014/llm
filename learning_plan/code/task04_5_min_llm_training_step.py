try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


class TinyDecoderBlock(torch.nn.Module):
    """A minimal decoder-only Transformer block."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_size: int) -> None:
        super().__init__()
        # hidden_size:
        # 每个 token 在网络内部的向量维度，也就是 hidden state 的最后一维 H。
        # 维度越大，单个 token 能承载的信息通常越多，但参数量和计算量也越高。
        self.attn_norm = torch.nn.LayerNorm(hidden_size)
        self.attn = torch.nn.MultiheadAttention(
            embed_dim=hidden_size,
            # num_heads:
            # 把一个 token 的 hidden 向量拆成几个 attention 头并行计算。
            # 要求 hidden_size 能被 num_heads 整除。
            # 每个头的维度 = hidden_size / num_heads。
            num_heads=num_heads,
            dropout=0.0,
            # batch_first=True:
            # 说明输入张量形状按 [batch, seq, hidden] 组织，
            # 这样更贴近我们理解 LLM 时常用的 [B, T, H] 记法。
            batch_first=True,
        )
        self.mlp_norm = torch.nn.LayerNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            # 第一层线性层把 hidden_size 扩到 mlp_size。
            # 这是 Transformer block 里前馈网络的“升维”部分。
            torch.nn.Linear(hidden_size, mlp_size),
            torch.nn.GELU(),
            # 第二层再把 mlp_size 投回 hidden_size，
            # 保证 block 输出形状仍然是 [B, T, H]。
            torch.nn.Linear(mlp_size, hidden_size),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        # hidden_states.shape = [B, T, H]
        # B: batch size，一次喂几条序列
        # T: sequence length，一条序列里有多少个 token
        # H: hidden size，每个 token 的向量维度
        normed = self.attn_norm(hidden_states)
        attn_out, _ = self.attn(
            query=normed,
            key=normed,
            value=normed,
            # causal_mask.shape = [T, T]
            # 上三角为 True，表示当前位置不能看未来 token。
            # 这是 decoder-only LLM 成立的关键，否则训练时会偷看答案。
            attn_mask=causal_mask,
            need_weights=False,
        )
        # 残差连接：保留原表示，再叠加 attention 计算出的修正量。
        hidden_states = hidden_states + attn_out
        # MLP 对每个位置的表示继续做非线性变换。
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        return hidden_states


class TinyTrainingLLM(torch.nn.Module):
    """A tiny decoder-only model used to demonstrate next-token training."""

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        hidden_size: int,
        num_heads: int,
        mlp_size: int,
    ) -> None:
        super().__init__()
        # token_embedding:
        # 把离散 token id 映射成连续向量。
        # 参数表形状是 [vocab_size, hidden_size]。
        self.token_embedding = torch.nn.Embedding(vocab_size, hidden_size)
        # position_embedding:
        # 告诉模型“第几个位置”的信息。
        # 参数表形状是 [max_seq_len, hidden_size]。
        self.position_embedding = torch.nn.Embedding(max_seq_len, hidden_size)
        self.block = TinyDecoderBlock(hidden_size, num_heads, mlp_size)
        self.final_norm = torch.nn.LayerNorm(hidden_size)
        # lm_head:
        # 把每个位置的 hidden state 从 H 投影回词表大小 V，
        # 得到对整个词表的原始分数 logits。
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids.shape = [B, T]
        # 这里的每个整数都表示一个 token 在词表中的编号。
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(batch_size, seq_len)
        # positions.shape = [B, T]
        # 对 batch 中每条样本都生成 0..T-1 的位置编号。

        # token embedding + position embedding
        # 从 [B, T] 进入 [B, T, H] 的关键一步。
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(
            positions
        )

        # causal_mask.shape = [T, T]
        # diagonal=1 表示主对角线以上都是 True，即未来位置不可见。
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )

        hidden_states = self.block(hidden_states, causal_mask)
        hidden_states = self.final_norm(hidden_states)
        # logits.shape = [B, T, V]
        # 含义是：每个 batch、每个位置，对整个词表 V 中每个 token 的分数。
        logits = self.lm_head(hidden_states)
        return logits


torch.manual_seed(0)

# vocab_size:
# 词表大小，表示模型总共有多少种 token 可选。
vocab_size = 16
# max_seq_len:
# 位置编码支持的最大序列长度。输入长度不能超过它。
max_seq_len = 6
# hidden_size:
# token 在网络内部的向量维度 H。
hidden_size = 16
# num_heads:
# attention 头数。这里 16 / 4 = 4，说明每个 head_dim = 4。
num_heads = 4
# mlp_size:
# Transformer block 里前馈网络的中间维度。
# 通常会比 hidden_size 更大，用来提升表达能力。
mlp_size = 32

model = TinyTrainingLLM(
    vocab_size=vocab_size,
    max_seq_len=max_seq_len,
    hidden_size=hidden_size,
    num_heads=num_heads,
    mlp_size=mlp_size,
)
# AdamW:
# 真实 LLM 训练里非常常见的优化器。
# lr 是学习率，控制每次参数更新的步长大小。
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# 一条最小训练样本。
# 训练目标是：让前面位置去预测后一个 token。
input_ids = torch.tensor([[1, 5, 7, 3, 9]])

print("=== LLM 最小训练 step ===")
print("input_ids.shape =", tuple(input_ids.shape))
print("input_ids =", input_ids)

# model.train():
# 切到训练模式。这个脚本里没有 dropout，
# 但标准训练代码里仍然应该显式写上。
model.train()
# zero_grad():
# 清空上一轮遗留梯度。PyTorch 默认梯度会累积，不清空会串轮次。
optimizer.zero_grad()

# 1. forward
# 把 input_ids 送进模型，得到每个位置对词表的分数 logits。
logits = model(input_ids)
# 2. shift_logits
# 去掉最后一个位置的输出，因为它后面没有“下一个 token 标签”可监督。
shift_logits = logits[:, :-1, :]
# 3. shift_labels
# 去掉第一个 token，只保留“真正要被预测的目标 token”。
shift_labels = input_ids[:, 1:]

# 为什么这样对齐：
# 输入:        [1, 5, 7, 3, 9]
# 预测目标:      5  7  3  9
# 对应为：
# 位置0输出预测5，位置1输出预测7，位置2输出预测3，位置3输出预测9
loss_before_step = F.cross_entropy(
    # reshape(-1, vocab_size):
    # 把 [B, T-1, V] 展平成 [(B*(T-1)), V]
    # 表示“这么多个待监督位置，每个位置都有一个词表分数向量”。
    shift_logits.reshape(-1, vocab_size),
    # reshape(-1):
    # 把 [B, T-1] 展平成 [(B*(T-1))]
    # 每个位置对应一个正确 token id。
    shift_labels.reshape(-1),
)

print("logits.shape =", tuple(logits.shape))
print("shift_logits.shape =", tuple(shift_logits.shape))
print("shift_labels.shape =", tuple(shift_labels.shape))
print("shift_labels =", shift_labels)
print("loss_before_step =", round(loss_before_step.item(), 6))

# 4. backward
# 根据 loss 反向传播，计算所有可训练参数的梯度。
loss_before_step.backward()

# 这里特地打印 lm_head 的梯度范数，
# 用来证明 loss 已经真的传到了输出层参数。
lm_head_grad_norm = model.lm_head.weight.grad.norm().item()
print("lm_head.grad_norm =", round(lm_head_grad_norm, 6))

# 先保存 step 前的参数，后面用于验证参数确实变了。
token_embedding_before = model.token_embedding.weight.detach().clone()
lm_head_before = model.lm_head.weight.detach().clone()

# 5. optimizer.step()
# 根据刚才算出的梯度，真正更新参数。
optimizer.step()

# no_grad():
# 这里只是验证 step 后 loss 是否变化，不需要构建新的梯度图。
with torch.no_grad():
    logits_after_step = model(input_ids)
    shift_logits_after_step = logits_after_step[:, :-1, :]
    loss_after_step = F.cross_entropy(
        shift_logits_after_step.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
    )

token_embedding_delta = (
    model.token_embedding.weight.detach() - token_embedding_before
).norm().item()
lm_head_delta = (model.lm_head.weight.detach() - lm_head_before).norm().item()

# 如果下面两个 delta 是非零，说明参数真的被 optimizer.step() 改动了。
print("token_embedding.weight_delta_norm =", round(token_embedding_delta, 6))
print("lm_head.weight_delta_norm =", round(lm_head_delta, 6))
print("loss_after_step =", round(loss_after_step.item(), 6))

# 下面切到推理视角，对比“训练关心所有位置，推理只关心最后一个位置”。
model.eval()
with torch.no_grad():
    inference_logits = model(input_ids)
    # 推理时通常只取最后一个位置的 logits，
    # 因为它表示“看完整个当前上下文后，下一个 token 的分数”。
    next_token_logits = inference_logits[:, -1, :]
    next_token_id = torch.argmax(next_token_logits, dim=-1)

print()
print("=== 和推理视角对比 ===")
print("next_token_logits.shape =", tuple(next_token_logits.shape))
print("next_token_id =", next_token_id.item())
