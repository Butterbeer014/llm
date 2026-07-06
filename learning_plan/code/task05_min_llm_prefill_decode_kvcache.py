try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


class TinyKVDecoderBlock(torch.nn.Module):
    """A minimal decoder block that exposes multi-head KV cache shapes."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_size: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.attn_norm = torch.nn.LayerNorm(hidden_size)
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        self.mlp_norm = torch.nn.LayerNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, mlp_size),
            torch.nn.GELU(),
            torch.nn.Linear(mlp_size, hidden_size),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, S, H] -> [B, heads, S, head_dim]
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # 把多头结果拼回 hidden_size，便于后续线性层处理。
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.hidden_size)

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 注意力分数形状是 [B, heads, q_len, k_len]。
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if causal:
            q_len = q.size(-2)
            k_len = k.size(-2)
            mask = torch.triu(
                torch.ones(q_len, k_len, dtype=torch.bool, device=q.device),
                diagonal=1,
            )
            scores = scores.masked_fill(mask.view(1, 1, q_len, k_len), float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return context, weights

    def prefill(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # prefill 一次性处理整个 prompt，因此 q/k/v 都覆盖完整上下文。
        normed = self.attn_norm(hidden_states)
        q = self._split_heads(self.q_proj(normed))
        k = self._split_heads(self.k_proj(normed))
        v = self._split_heads(self.v_proj(normed))

        context, weights = self._attention(q, k, v, causal=True)
        attn_out = self.out_proj(self._merge_heads(context))

        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        # cache 保存的是“按头拆开后的 K/V”，后续 decode 直接复用。
        cache = {"k": k, "v": v}
        return hidden_states, cache, weights

    def decode_one(
        self,
        hidden_states: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # decode_one 只处理 1 个新 token，因此 q/new_k/new_v 的 seq_len 都是 1。
        normed = self.attn_norm(hidden_states)
        q = self._split_heads(self.q_proj(normed))
        new_k = self._split_heads(self.k_proj(normed))
        new_v = self._split_heads(self.v_proj(normed))

        # 把新 token 的 K/V 追加到历史 cache 后面，形成更长上下文。
        k = torch.cat([cache["k"], new_k], dim=2)
        v = torch.cat([cache["v"], new_v], dim=2)

        # During single-token decode there is no future token in cache, so no causal mask is needed.
        context, weights = self._attention(q, k, v, causal=False)
        attn_out = self.out_proj(self._merge_heads(context))

        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        new_cache = {"k": k, "v": v}
        return hidden_states, new_cache, weights


class TinyKVDecoderOnlyLM(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        mlp_size: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        self.token_embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = torch.nn.Embedding(max_seq_len, hidden_size)
        self.block = TinyKVDecoderBlock(hidden_size, num_heads, mlp_size)
        self.final_norm = torch.nn.LayerNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def _embed(self, token_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(token_ids) + self.position_embedding(position_ids)

    def prefill(
        self,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        batch, seq_len = token_ids.shape
        # prompt 中每个位置都要拿到自己的位置编码。
        position_ids = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        position_ids = position_ids.expand(batch, seq_len)

        hidden_states = self._embed(token_ids, position_ids)
        hidden_states, cache, weights = self.block.prefill(hidden_states)
        logits = self.lm_head(self.final_norm(hidden_states))
        return logits, cache, weights

    def decode_one(
        self,
        token_ids: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        if token_ids.shape[1] != 1:
            raise ValueError("decode_one expects exactly one new token")

        batch = token_ids.shape[0]
        # cache 已经有多少历史 token，新 token 的 position_id 就从那里继续。
        cache_len = cache["k"].shape[2]
        position_ids = torch.full(
            (batch, 1),
            fill_value=cache_len,
            dtype=torch.long,
            device=token_ids.device,
        )

        hidden_states = self._embed(token_ids, position_ids)
        hidden_states, cache, weights = self.block.decode_one(hidden_states, cache)
        logits = self.lm_head(self.final_norm(hidden_states))
        return logits, cache, weights


def greedy_sample(next_token_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # 教学脚本里用贪心采样，避免额外引入 top-k / temperature 等概念。
    probs = torch.softmax(next_token_logits, dim=-1)
    next_token = torch.argmax(probs, dim=-1, keepdim=True)
    return next_token, probs


torch.manual_seed(0)

vocab_size = 16
hidden_size = 8
num_heads = 2
mlp_size = 32
max_seq_len = 16
max_new_tokens = 4

model = TinyKVDecoderOnlyLM(
    vocab_size=vocab_size,
    hidden_size=hidden_size,
    num_heads=num_heads,
    mlp_size=mlp_size,
    max_seq_len=max_seq_len,
)
model.eval()

# 在真实推理服务中，这一步来自 tokenizer 对 prompt 的编码。
prompt_token_ids = torch.tensor([[2, 5, 1, 9]])

with torch.no_grad():
    print("prompt_token_ids.shape =", tuple(prompt_token_ids.shape))
    print("prompt_token_ids =", prompt_token_ids)

    # prefill 输出整个 prompt 各位置的 logits，同时建立首份 KV cache。
    prefill_logits, cache, prefill_attention = model.prefill(prompt_token_ids)

    print("\n[prefill]")
    print("prefill_logits.shape =", tuple(prefill_logits.shape))
    print("prefill_cache_k.shape =", tuple(cache["k"].shape))
    print("prefill_cache_v.shape =", tuple(cache["v"].shape))
    print("prefill_attention_head0 =")
    print(prefill_attention[0, 0].round(decimals=3))

    next_token_logits = prefill_logits[:, -1, :]
    next_token, next_token_probs = greedy_sample(next_token_logits)
    generated_tokens = [next_token.item()]

    print("\n[first sampling from prefill logits]")
    print("next_token_logits.shape =", tuple(next_token_logits.shape))
    print("next_token_probs =", next_token_probs.round(decimals=3))
    print("first_generated_token =", next_token.item())

    print("\n[decode]")
    for step in range(1, max_new_tokens):
        # 之后每一步只喂“上一步采样出的一个 token”，这就是自回归 decode。
        decode_logits, cache, decode_attention = model.decode_one(next_token, cache)
        next_token_logits = decode_logits[:, -1, :]
        next_token, _ = greedy_sample(next_token_logits)
        generated_tokens.append(next_token.item())

        print(
            f"step={step} "
            f"decode_logits.shape={tuple(decode_logits.shape)} "
            # cache_len 持续增长，体现 KV cache 会随上下文延长而膨胀。
            f"cache_k.shape={tuple(cache['k'].shape)} "
            f"cache_len={cache['k'].shape[2]} "
            f"next_token={next_token.item()}"
        )

    print("\ngenerated_tokens =", generated_tokens)
