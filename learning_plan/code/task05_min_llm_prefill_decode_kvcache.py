try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script requires PyTorch. Install it first, then rerun."
    ) from exc


class TinyKVDecoderBlock(torch.nn.Module):
    """一个最小 Transformer Decoder Block，重点展示 attention 和 KV cache。

    这个类只负责“一层 block 内部发生什么”：
    1. 对 hidden_states 做 LayerNorm
    2. 通过 q_proj/k_proj/v_proj 生成 Q/K/V。
    3. 做 causal self-attention。
    4. 把 attention 结果通过 out_proj 映射回 hidden_size。
    5. 残差连接后，再过 MLP/FFN。

    它不关心 token id、词表、位置编码、logits、采样。
    也就是说，它接收的是已经 embedding 后的连续向量 [B, S, H]，
    输出的也是同样语义的连续向量 [B, S, H]。

    KV cache 属于 attention 内部状态，所以放在这个 block 里最容易观察：
    cache["k"] / cache["v"] 的形状都是 [B, heads, cache_len, head_dim]。
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_size: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        # hidden_size 是每个 token 的向量维度，也就是模型内部的 d_model。
        # num_heads 是 attention 头数；每个头只处理 hidden_size 的一部分。
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        # Attention 子层：LayerNorm + Q/K/V 投影 + 输出投影。
        # q_proj/k_proj/v_proj 都是线性层，把同一个 hidden_states 投影成不同角色：
        # Q 用来“查询我要看谁”，K 用来“被别人匹配”，V 用来“真正被聚合的信息”。
        self.attn_norm = torch.nn.LayerNorm(hidden_size)
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        # MLP/FFN 子层：这是 attention 之后对每个 token 独立做的非线性变换。
        # 它不会在 token 之间通信；跨 token 的信息混合主要发生在 attention。
        # 常见大模型中 FFN/MLP 通常占据大量参数，MoE 也是主要替换这个部分。
        self.mlp_norm = torch.nn.LayerNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, mlp_size),
            torch.nn.GELU(),
            torch.nn.Linear(mlp_size, hidden_size),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # 输入 x: [B, S, H]
        # B=batch size，S=序列长度，H=hidden_size。
        # 多头 attention 要把 H 拆成 heads * head_dim：
        # [B, S, H] -> [B, S, heads, head_dim] -> [B, heads, S, head_dim]
        # 这样每个 head 可以独立计算自己的注意力分数。
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # attention 计算后的 context 形状是 [B, heads, S, head_dim]。
        # 这里把多个 head 拼回一个 hidden_size：
        # [B, heads, S, head_dim] -> [B, S, heads, head_dim] -> [B, S, H]
        # 拼回后才能接 out_proj 和后续 MLP。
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
        # q: [B, heads, q_len, head_dim]
        # k: [B, heads, k_len, head_dim]
        # v: [B, heads, k_len, head_dim]
        # 分数 scores: [B, heads, q_len, k_len]
        # 每个 query token 都会和所有可见的 key token 算相似度。
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if causal:
            # prefill 一次性处理整个 prompt，序列中第 i 个 token 不能看到 i 之后的 token。
            # 因此需要上三角 causal mask，把“未来位置”的分数设为 -inf。
            q_len = q.size(-2)
            k_len = k.size(-2)
            mask = torch.triu(
                torch.ones(q_len, k_len, dtype=torch.bool, device=q.device),
                diagonal=1,
            )
            scores = scores.masked_fill(mask.view(1, 1, q_len, k_len), float("-inf"))

        # softmax 后，每个 query token 对所有可见 key token 得到一组权重。
        # context 是按这些权重对 V 做加权求和的结果。
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return context, weights

    def prefill(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # prefill 阶段：一次性把整个 prompt 喂进模型。
        # hidden_states: [B, prompt_len, H]
        # 这里 q/k/v 都覆盖完整 prompt，所以 q_len = k_len = prompt_len。
        normed = self.attn_norm(hidden_states)
        q = self._split_heads(self.q_proj(normed))
        k = self._split_heads(self.k_proj(normed))
        v = self._split_heads(self.v_proj(normed))

        # 因为 prompt 中每个位置是并行计算的，需要 causal mask 防止看到未来 token。
        context, weights = self._attention(q, k, v, causal=True)
        attn_out = self.out_proj(self._merge_heads(context))

        # 标准 decoder block 结构：attention 残差 + MLP 残差。
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))

        # cache 保存的是“按 head 拆开后的 K/V”，不是 Q。
        # 原因：decode 未来每步都会产生新的 Q，但历史 token 的 K/V 不变，可以复用。
        # prefill 结束后，cache_len = prompt_len。
        cache = {"k": k, "v": v}
        return hidden_states, cache, weights

    def decode_one(
        self,
        hidden_states: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # decode 阶段：每次只处理“刚生成的 1 个新 token”。
        # hidden_states: [B, 1, H]
        # 新 token 只会产生 1 个 Q、1 个 K、1 个 V。
        normed = self.attn_norm(hidden_states)
        q = self._split_heads(self.q_proj(normed))
        new_k = self._split_heads(self.k_proj(normed))
        new_v = self._split_heads(self.v_proj(normed))

        # 把新 token 的 K/V 接到历史 cache 后面。
        # 拼接维度 dim=2 是序列长度维：
        # old cache: [B, heads, old_len, head_dim]
        # new_k/v:   [B, heads, 1,       head_dim]
        # new cache: [B, heads, old_len+1, head_dim]
        k = torch.cat([cache["k"], new_k], dim=2)
        v = torch.cat([cache["v"], new_v], dim=2)

        # 单 token decode 时，cache 里只包含“历史 token + 当前 token”，没有未来 token。
        # 所以这里不需要 causal mask。
        # 当前 token 的 Q 会看见完整 cache 中的 K/V：prompt + 已生成 token + 当前 token。
        context, weights = self._attention(q, k, v, causal=False)
        attn_out = self.out_proj(self._merge_heads(context))

        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))
        new_cache = {"k": k, "v": v}
        return hidden_states, new_cache, weights


class TinyKVDecoderOnlyLM(torch.nn.Module):
    """一个最小 decoder-only 语言模型外壳。

    这个类负责“语言模型推理流程的外层组织”：
    1. 把 token id 变成 token embedding。
    2. 加上 position embedding。
    3. 调用 TinyKVDecoderBlock 做 Transformer block 计算。
    4. final_norm 后用 lm_head 输出词表 logits。
    5. 在 prefill/decode 时维护 position_id 和 cache_len 的关系。

    和 TinyKVDecoderBlock 的区别：
    - TinyKVDecoderBlock 看不懂 token id，只处理连续向量 hidden_states。
    - TinyKVDecoderOnlyLM 看得懂 token id，负责 embedding 和 logits。
    - TinyKVDecoderBlock 体现“层内部怎么算”。
    - TinyKVDecoderOnlyLM 体现“推理请求怎么流过模型”。

    真实大模型通常有很多层 block，这里只放 1 层，方便观察 KV cache 形状。
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        mlp_size: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        # token_embedding: 把离散 token id 映射成连续向量。
        # 输入 token_ids 形状 [B, S]，输出 [B, S, H]。
        self.token_embedding = torch.nn.Embedding(vocab_size, hidden_size)

        # position_embedding: 告诉模型每个 token 在序列中的位置。
        # decoder-only 模型自回归生成时，新 token 的 position_id 要接在 cache_len 后面。
        self.position_embedding = torch.nn.Embedding(max_seq_len, hidden_size)

        # 真实 LLM 会堆叠很多个 decoder block；这里为了教学只用一个。
        self.block = TinyKVDecoderBlock(hidden_size, num_heads, mlp_size)

        # final_norm + lm_head 把最后的 hidden_states 转成词表 logits。
        # logits 的最后一维大小是 vocab_size，表示每个词的未归一化分数。
        self.final_norm = torch.nn.LayerNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def _embed(self, token_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # token embedding 表示“这个词是谁”。
        # position embedding 表示“这个词在第几个位置”。
        # 两者相加后，模型既知道 token 内容，也知道 token 顺序。
        return self.token_embedding(token_ids) + self.position_embedding(position_ids)

    def prefill(
        self,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # LM 级别的 prefill：输入是 prompt token ids，而不是 hidden_states。
        # token_ids: [B, prompt_len]
        batch, seq_len = token_ids.shape

        # prompt 中每个位置都要有自己的 position_id：0, 1, 2, ... prompt_len-1。
        position_ids = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        position_ids = position_ids.expand(batch, seq_len)

        # 1. token ids -> embeddings
        # 2. embeddings -> decoder block
        # 3. block output -> logits
        hidden_states = self._embed(token_ids, position_ids)
        hidden_states, cache, weights = self.block.prefill(hidden_states)
        logits = self.lm_head(self.final_norm(hidden_states))

        # logits: [B, prompt_len, vocab_size]
        # 真实生成第一个新 token 时，只会用 logits[:, -1, :]，也就是 prompt 最后位置的预测。
        return logits, cache, weights

    def decode_one(
        self,
        token_ids: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        # LM 级别的 decode_one：输入是“上一步采样出的 1 个 token id”。
        # 注意不是把整个历史序列再喂一遍，因为历史 K/V 已经在 cache 里了。
        if token_ids.shape[1] != 1:
            raise ValueError("decode_one expects exactly one new token")

        batch = token_ids.shape[0]

        # cache_len 表示模型已经见过多少个 token。
        # 新 token 的位置编号正好等于 cache_len：
        # prompt_len=4 时，prefill 已有位置 0,1,2,3；第一个 decode token 的位置就是 4。
        cache_len = cache["k"].shape[2]
        position_ids = torch.full(
            (batch, 1),
            fill_value=cache_len,
            dtype=torch.long,
            device=token_ids.device,
        )

        # 只 embed 当前这 1 个新 token，然后交给 block.decode_one。
        # block 会把这个 token 的新 K/V 拼到历史 cache 中。
        hidden_states = self._embed(token_ids, position_ids)
        hidden_states, cache, weights = self.block.decode_one(hidden_states, cache)
        logits = self.lm_head(self.final_norm(hidden_states))

        # logits: [B, 1, vocab_size]
        # 下一轮采样会从这个 logits 中选出下一个 token。
        return logits, cache, weights


def greedy_sample(next_token_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # 教学脚本里用贪心采样：直接选概率最大的 token。
    # 真实推理服务常见还有 temperature、top-k、top-p 等采样策略。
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
    vocab_size=vocab_size, #vocab_size简称V
    hidden_size=hidden_size, #hidden_size简称H
    num_heads=num_heads,
    mlp_size=mlp_size,
    max_seq_len=max_seq_len,
)
model.eval()

# 在真实推理服务中，这一步来自 tokenizer 对 prompt 文本的编码。
# 这里直接手写 token id，避免引入 tokenizer 的额外概念。
prompt_token_ids = torch.tensor([[2, 5, 1, 9]])

with torch.no_grad():
    print("prompt_token_ids.shape =", tuple(prompt_token_ids.shape))
    print("prompt_token_ids =", prompt_token_ids)

    # 整体推理流程分两段：
    # 1. prefill：一次性处理整个 prompt，产出首份 KV cache。
    # 2. decode：之后每轮只处理 1 个新 token，并持续扩展 KV cache。

    # prefill 输出整个 prompt 各位置的 logits，同时建立首份 KV cache。
    # cache_len 会等于 prompt_len。
    prefill_logits, cache, prefill_attention = model.prefill(prompt_token_ids)

    print("\n[prefill]")
    print("prefill_logits.shape =", tuple(prefill_logits.shape))
    print("prefill_cache_k.shape =", tuple(cache["k"].shape))
    print("prefill_cache_v.shape =", tuple(cache["v"].shape))
    print("prefill_attention_head0 =")
    print(prefill_attention[0, 0].round(decimals=3))

    # 第一个生成 token 来自 prefill 的最后一个位置。
    # 因为自回归语言模型的语义是：用 prompt 最后位置的输出预测下一个 token。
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
        # 如果没有 KV cache，每一步都要把 prompt + 已生成 token 全部重新算一遍。
        # 有了 KV cache，历史 token 的 K/V 直接复用，只为当前 token 新算 Q/K/V。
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
