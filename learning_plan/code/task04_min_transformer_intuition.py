try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


class TinyDecoderBlock(torch.nn.Module):
    """A minimal decoder-only Transformer block."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_size: int) -> None:
        super().__init__()
        self.attn_norm = torch.nn.LayerNorm(hidden_size)
        self.attn = torch.nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.mlp_norm = torch.nn.LayerNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, mlp_size),
            torch.nn.GELU(),
            torch.nn.Linear(mlp_size, hidden_size),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 先做 LayerNorm，再进 attention。
        # 你现在不用深究 Pre-LN 和 Post-LN 的历史，
        # 先记住它的作用是让数值更稳定。
        normed = self.attn_norm(hidden_states)

        # self.attention 的输入和输出都还是 [B, T, H]。
        # attention 做的事不是改掉张量总形状，
        # 而是“更新每个位置的表示，让它能参考历史上下文”。
        attn_out, attn_weights = self.attn(
            query=normed,
            key=normed,
            value=normed,
            attn_mask=causal_mask,
            need_weights=True,
        )

        # 残差连接可以先直观理解成：
        # “保留原来的表示，再叠加这一层新算出来的修正量”。
        hidden_states = hidden_states + attn_out

        # MLP 负责对每个位置的向量继续做非线性变换。
        # 它不负责“看前文”，那是 attention 的工作；
        # 它负责“把当前这个位置的表示加工得更有表达力”。
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        return hidden_states, attn_weights


torch.manual_seed(0)

batch_size = 1
seq_len = 4 # 序列长度，简称 T。
vocab_size = 12 # 词表大小。简称 VV。
hidden_size = 8 # 隐藏层维度，简称 H。
num_heads = 2 # 多头数，简称 N。
mlp_size = 32 # MLP 层的维度，简称 M。

# 在真实 LLM 中，这是 tokenizer 把文本切成 token id 之后的结果。
# 现在可以把它先理解成：
# “一条样本里有 4 个 token，它们的编号分别是 1、5、7、3”。
token_ids = torch.tensor([[1, 5, 7, 3]])

# position ids 用来告诉模型：
# “虽然 token 都变成了向量，但第 0 个位置和第 3 个位置不是一回事”。
positions = torch.arange(seq_len).unsqueeze(0).expand(batch_size, seq_len)

# token embedding 提供“词本身的向量表示”，
# position embedding 提供“这个 token 在序列里的位置表示”。
token_embedding = torch.nn.Embedding(vocab_size, hidden_size)
position_embedding = torch.nn.Embedding(seq_len, hidden_size)# [V, H]
block = TinyDecoderBlock(hidden_size, num_heads, mlp_size) 
# 最小的 decoder block，用于更新每个位置的表示，让它能参考历史上下文表示。

final_norm = torch.nn.LayerNorm(hidden_size)
lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False) #将hidden_sizeH映射到vocab_sizeV

# 这是从 [B, T] 进入 [B, T, H] 的关键一步。
# 你可以把它看成：
# token id 先查表变成向量，再把位置信息加进去。
hidden_states = token_embedding(token_ids) + position_embedding(positions)

# 上三角为 True 表示“未来位置不可见”。
# 这保证第 i 个 token 只能看见 0..i 的上下文，符合自回归生成约束。
causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)

# 经过一个最小 decoder block 后，hidden_states 的形状仍然是 [B, T, H]，
# 但每个位置里的向量内容已经更新过了。
hidden_states, attention_weights = block(hidden_states, causal_mask)

# 最后一层归一化在很多 Transformer 结构里都会出现。
hidden_states = final_norm(hidden_states)

# lm_head 本质上就是一个线性层：
# 它把每个位置的 hidden state 从 hidden_size 投影到 vocab_size，
# 于是得到 [B, T, V] 的 logits。
logits = lm_head(hidden_states) #在最后一个时间步，代表“看到完整前缀后，下一个 token 的分数”。

# logits 的最后一个时间步，代表“看到完整前缀后，下一个 token 的分数”。
# 注意这里先是分数，不是概率。
next_token_logits = logits[:, -1, :]
next_token_probs = torch.softmax(next_token_logits, dim=-1)
next_token_id = torch.argmax(next_token_probs, dim=-1)

print("=== 主链输出：先只看从输入到下一个 token ===")
print("token_ids.shape =", tuple(token_ids.shape))
print("token_ids =", token_ids)
print("positions.shape =", tuple(positions.shape))
print("token_embedding.weight.shape =", tuple(token_embedding.weight.shape))
print("position_embedding.weight.shape =", tuple(position_embedding.weight.shape))

# hidden_states 仍然保留每个位置的向量表示，
# 所以形状是 [batch, seq, hidden]。
print("hidden_states.shape =", tuple(hidden_states.shape))
print("logits.shape =", tuple(logits.shape))
print("next_token_logits.shape =", tuple(next_token_logits.shape))
print("next_token_probs =", next_token_probs.round(decimals=3))
print("next_token_id =", next_token_id.item())

print()
print("=== attention 细节：最后再看这个 ===")

# 这里返回的是每个 query 位置对每个 key 位置的注意力权重。
# 形状是 [B, T, T]，因为“每个位置都要看序列里所有可见位置”。
print("causal_mask.shape =", tuple(causal_mask.shape))
print("attention_weights.shape =", tuple(attention_weights.shape))
print("attention_weights[0] =")
print(attention_weights[0].round(decimals=3))
