try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


class TinyLLMBridge(torch.nn.Module):
    """一个只保留关键路径的最小 LLM 过渡模型。"""
    #vocab_size: 词表大小。简称 V。
    #hidden_size: 隐藏层维度，简称 H。
    #batch_size: 批量大小，简称 B。
    #seq_len: 序列长度，简称 T。

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        # Embedding 的参数表形状是 [vocab_size, hidden_size]。
        # 你可以先把它理解成：
        # “给每个 token id 准备一个可学习向量”。
        self.token_embedding = torch.nn.Embedding(vocab_size, hidden_size)

        # 这里故意只用线性层来模拟“中间处理层”，
        # 这样你可以先沿着自己熟悉的 Linear 思路看懂主链。
        self.hidden_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.activation = torch.nn.ReLU()

        # lm_head 本质上也是一个线性层：
        # 它把每个位置的 hidden state 投影到整个词表大小。
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # token_ids 的形状通常是 [batch_size, seq_len]。
        # 每个元素都是一个离散的 token 编号。
        embedded = self.token_embedding(token_ids)

        # 经过 Embedding 后，每个 token id 都会变成一个 hidden 向量，
        # 所以形状从 [B, T] 变成 [B, T, H]。
        hidden_states = self.activation(self.hidden_proj(embedded))

        # lm_head 会对“每个位置”的 hidden state 都做一次线性投影，
        # 最终得到 [B, T, V]，也就是每个位置对整个词表的打分。
        logits = self.lm_head(hidden_states)
        return hidden_states, logits


torch.manual_seed(0)

batch_size = 2
seq_len = 4
vocab_size = 10
hidden_size = 6

# 这里假装 tokenizer 已经把文本转成 token id。
# 例如第一条样本有 4 个 token，编号分别是 1、3、5、2。
token_ids = torch.tensor(
    [
        [1, 3, 5, 2],
        [4, 4, 6, 7],
    ],
    dtype=torch.long,
)

model = TinyLLMBridge(vocab_size=vocab_size, hidden_size=hidden_size)

hidden_states, logits = model(token_ids) # 前向计算

# 推理阶段最关键的一步：
# 只取最后一个位置的 logits，表示“看完当前上下文后，下一个 token 的分数”。
next_token_logits = logits[:, -1, :] # [B, V]

# 为了让输出更直观，这里用 softmax 把分数变成概率，
# 再用 argmax 模拟最简单的 greedy 选词。
next_token_probs = torch.softmax(next_token_logits, dim=-1) # [B, V]
next_token_id = torch.argmax(next_token_probs, dim=-1) # [B, ]

print("token_ids.shape =", tuple(token_ids.shape))
print("token_ids =")
print(token_ids)
print()

print("embedding weight shape =", tuple(model.token_embedding.weight.shape))
print("hidden_states.shape =", tuple(hidden_states.shape))
print("logits.shape =", tuple(logits.shape))
print()

# 这里单独看第一条样本最后一个位置的词表分数，
# 你可以把它理解成：“下一个 token 的候选打分表”。
print("next_token_logits.shape =", tuple(next_token_logits.shape))
print("next_token_logits[0] =")
print(next_token_logits[0].detach().round(decimals=3))
print()

print("next_token_probs[0] =")
print(next_token_probs[0].detach().round(decimals=3))
print("next_token_id =", next_token_id.tolist())
