# --- The Transformer Architecture ---
# Inspired by: 
# Karpathy's (as always) video on GPT-2: http://youtube.com/watch?v=kCc8FmEb1nY
# Attention is all you need (of course): https://arxiv.org/abs/1706.03762
# 
# Ths script implements the complete Transformer Architecture, as defined by the 2017 paper;

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# internal imports
from .common import MLP

# setting up device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class KVCache:
    """Stores past (K, V) tensors per (layer, head) across autoregressive decode steps.

    Pre-allocates (B, max_seq_len, head_size) buffers lazily on the first update for each
    head so decode steps write in-place instead of reallocating on every token.
    """
    def __init__(self, max_seq_len: int):
        self.max_seq_len = max_seq_len
        self._k: dict[tuple[int, int], torch.Tensor] = {}
        self._v: dict[tuple[int, int], torch.Tensor] = {}
        self._len: dict[tuple[int, int], int] = {}

    def seq_len(self, layer_idx: int, head_idx: int) -> int:
        return self._len.get((layer_idx, head_idx), 0)

    def update(
        self,
        layer_idx: int,
        head_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, head_idx)
        B, T_new, H = k_new.shape
        if key not in self._k:
            self._k[key] = torch.empty(B, self.max_seq_len, H, dtype=k_new.dtype, device=k_new.device)
            self._v[key] = torch.empty(B, self.max_seq_len, H, dtype=v_new.dtype, device=v_new.device)
            self._len[key] = 0

        start = self._len[key]
        end = start + T_new
        self._k[key][:, start:end, :] = k_new
        self._v[key][:, start:end, :] = v_new
        self._len[key] = end
        return self._k[key][:, :end, :], self._v[key][:, :end, :]

    def update_fused(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched 4D KV-cache update for fused multi-head attention: (B, n_heads, T_new, head_size)."""
        key = (layer_idx, 0)
        B, n_heads, T_new, H = k_new.shape
        if key not in self._k:
            self._k[key] = torch.empty(B, n_heads, self.max_seq_len, H, dtype=k_new.dtype, device=k_new.device)
            self._v[key] = torch.empty(B, n_heads, self.max_seq_len, H, dtype=v_new.dtype, device=v_new.device)
            self._len[key] = 0

        start = self._len[key]
        end = start + T_new
        self._k[key][:, :, start:end, :] = k_new
        self._v[key][:, :, start:end, :] = v_new
        self._len[key] = end
        return self._k[key][:, :, :end, :], self._v[key][:, :, :end, :]


# --- Attention Head ---
class AttentionHead(nn.Module):
    """Single head of Attention"""
    def __init__(self, emb_dim: int, head_size: int, context_size: int, dropout: float = 0.2):
        super().__init__()
        # The authors use a fixed d_model = 512. That is our "head_size"
        # This is a fixed dim throughout the whole attention module. As per the paper:
        # >>> "To facilitate these residual connections, all sub-layers in the model, \
        # >>> as well as the embedding layers, produce outputs of dimension d_model = 512."
        self.head_size = head_size
        self.block_size = context_size
        self.k = nn.Linear(emb_dim, head_size, bias=False)
        self.q = nn.Linear(emb_dim, head_size, bias=False)
        self.v = nn.Linear(emb_dim, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        cos, sin = self.precompute_freqs_cis(context_size)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

        # self.register_buffer(
        #     'tril',
        #     torch.tril(torch.ones(self.block_size,self.block_size))
        # )
    
    # --- Rotary Position Embedding (RoPE) ---
    # The RoPE implementation follow the original paper from 2023 (https://arxiv.org/pdf/2104.09864),
    # where authors propose the RoFormer. The main intuition behind RoPE is that you rotate each token
    # based on it's relative position. As the authors propose, when compared to the original implementation 
    # in "Attention is All you Need" paper, we move from the additive implementation to a multiplicative one. 
    # This ensures that the norm of the embedding remains the same, and position is encoded through rotation.
    def precompute_freqs_cis(self, T, theta: int=10000):
        """Implements the Rotary Position Embedding (RoPE)
        For this specific implementation of RoPE, I followed the instructions 
        presented in this video: http://youtube.com/watch?v=V8r__fXx7tU

        There is actually a twist in this implementation when compared to the video: Hugging Face transformers
        has a different perspective on calculating RoPE. It precomputes the Rotation Matrix during initialization
        and apply it on the forward pass.
        
        Args:
            T: temporal component (sequence length)
            theta: this is a hyperparameter. In both implementations, Vaswani et al. [2017] and
            RoPE, authors use it as 10000. Theta controls how fast the pairs of tokens will rotate. A bigger theta
            makes it rotate slower, a smaller theta, make them rotate faster.
        """
        # assert that the Embedding Dimension is divisible by two. The original implementation extrapolates
        # the 2D case for rotation and actually rotates each component of the embedding in blocks of 2. They
        # do not add much of an explanation, nor does the video. The video explains the Reasons for this, not 
        # the intuition:
        # 1. Efficient & fast 
        # 2. Parameter free (in 3D there a much more ways you can rotate something and you can actually "learn" this as well)
        # 3. Interpretable
        # 4. Tests made, trying to learn hiugher order rotation, does not bring any gains.
        assert self.head_size % 2 == 0

        # For the actual implementation, what we are going to do here is: We'll use the angular frequency formula 
        # in order to calculate HOW MUCH each term must rotate. Formula is given by: w_k = 1/theta^{2k/d}, where 
        # - w_k is the angular frequency
        # - d is the head_size
        # - k is the index of the pair we are selecting, where k in [0, d/2-1]
        freqs = 1 / (theta**(torch.arange(0, self.head_size, 2, dtype=torch.float32, device=DEVICE) / self.head_size)) # (d/2)

        # calculating the actual rotation for each position. Equivalent to m x \theta
        t = torch.arange(0, T, device=DEVICE)                   # (T)
        freqs = torch.outer(t, freqs)                           # (T, d/2) 
        freqs_cis = torch.repeat_interleave(freqs, 2, dim=-1)   # (T, d)

        # defining the rotation matrix
        cos = torch.cos(freqs_cis)  # (T, d)
        sin = torch.sin(freqs_cis)  # (T, d)

        return cos, sin
     
    def _rotate_half(self, x):
        """Implementing the computational efficient realization of rotary matrix multiplication

        This shows on original paper (https://arxiv.org/pdf/2104.09864), section 3.4.2
        """
        x1 = x[..., 0::2] # Even Indices          (B, T, C/2)
        x2 = x[..., 1::2] # Odd indices           (B, T, C/2)
        out = torch.stack([-x2, x1], dim=-1)    # (B, T, C/2, 2)

        return out.flatten(-2)                  # (B, T, C)

    def rope(self, q, k, cos, sin):
        """Apply rope to Query and Key values"""
        cos = cos.unsqueeze(0).to(q.dtype)
        sin = sin.unsqueeze(0).to(q.dtype)
        q_emb = (q * cos) + (self._rotate_half(q) * sin)
        k_emb = (k * cos) + (self._rotate_half(k) * sin)

        return q_emb, k_emb

    def forward(self, x, kv_cache: KVCache | None = None, layer_idx: int = 0, head_idx: int = 0):
        """Implementation of the forward pass of the Attention Head
        
        This implementation is true to the 'Attention is all you need' paper, following
        the same steps:
        >>> Matmul(Q, K) = weights -> Scale(weights) -> Mask(weights) -> Softmax(weights) -> Matmul(wei, V)
        """
        B, T, C = x.shape
        # Key, Query first go through a Linear transformation. 
        K = self.k(x) # (B, T, C) -> batch, context window, channels (embeddings)
        Q = self.q(x)
        V = self.v(x)

        # As per the original paper, authors propose that RoPE is added directly at the attention head:
        # >>> "Since RoPE injects position information by rotation, which keeps the norm of hidden representations unchanged, 
        # >>> we can combine RoPE with linear attention by multiplying the rotation matrix with the outputs of the non-negative functions.""
        start_pos = kv_cache.seq_len(layer_idx, head_idx) if kv_cache is not None else 0
        Q, K = self.rope(Q, K, self.cos[start_pos : start_pos + T], self.sin[start_pos : start_pos + T])

        if kv_cache is not None:
            K, V = kv_cache.update(layer_idx, head_idx, K, V)

        # # Matmul(Q, K) = weights and Scale(weights)
        # # following the paper implementation, after the Matmul, the weights
        # # are scaled, dividing by sqrt(d_keys).
        # wei = Q @ K.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)

        # # Masking(weights)
        # # Since this implementation is for the decoder, it is necessary to apply the 
        # # masking on the "future" information, which means the tokens that are still to come.
        # # Karpathy's implementation uses the torch.register_buffer() function.
        # tril = torch.tril(torch.ones(T, T, device=x.device))
        # wei = wei.masked_fill(tril == 0, float("-inf"))

        # # Softmax(weights)
        # wei = F.softmax(wei, -1) # apply softmax to the Channel dim, so we get the probs for the embeddings

        # # Adding a dropout after computing the Softmax;
        # # This simulates that we destroy some tracks of communication, forcing the network to learn
        # # more robust representations.
        # wei = self.dropout(wei)

        # # Matmul(weights, V)
        # V = self.v(x) # (B, T, C)
        # out = wei @ V # (B, T, T) @ (B, T, C) -> (B, T, C)
        # During cached decode (T == 1), Q is the single newest token attending to all cached
        # K/V positions 0..start_pos, so is_causal must be False (PyTorch SDPA aligns causal
        # masks top-left, which would mask out every key > 0 when T_q == 1 and T_k > 1).
        out = F.scaled_dot_product_attention(
            Q, K, V,
            is_causal=(T > 1),
            dropout_p=self.dropout.p if self.training else 0.0
        )

        return out

# --- Multi-Head Attention ---
class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads: int, emb_dim: int, head_size: int, context_size: int, dropout: float = 0.2):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead(emb_dim, head_size, context_size) for _ in range(n_heads)])
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self._qkv_weight: torch.Tensor | None = None

    def fuse_heads(self) -> None:
        """Packs per-head Q/K/V weights into one fused (3*C, C) matrix for fast eval/inference.

        Stored as a non-parameter attribute so state_dict keys and parameter counts remain
        unchanged. Call after `.to(device)` and `.eval()`.
        """
        w_q = torch.cat([h.q.weight.detach() for h in self.heads], dim=0)
        w_k = torch.cat([h.k.weight.detach() for h in self.heads], dim=0)
        w_v = torch.cat([h.v.weight.detach() for h in self.heads], dim=0)
        self._qkv_weight = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
        self._n_heads = len(self.heads)
        self._head_size = self.heads[0].head_size

    def _forward_fused(self, x, kv_cache: KVCache | None = None, layer_idx: int = 0):
        B, T, C = x.shape
        H, D = self._n_heads, self._head_size

        qkv = F.linear(x, self._qkv_weight)
        Q, K, V = qkv.split(C, dim=-1)
        Q = Q.view(B, T, H, D).transpose(1, 2)
        K = K.view(B, T, H, D).transpose(1, 2)
        V = V.view(B, T, H, D).transpose(1, 2)

        start = kv_cache.seq_len(layer_idx, 0) if kv_cache is not None else 0
        cos = self.heads[0].cos[start : start + T].to(Q.dtype)[None, None, :, :]
        sin = self.heads[0].sin[start : start + T].to(Q.dtype)[None, None, :, :]
        rot = self.heads[0]._rotate_half
        Q = (Q * cos) + (rot(Q) * sin)
        K = (K * cos) + (rot(K) * sin)

        if kv_cache is not None:
            K, V = kv_cache.update_fused(layer_idx, K, V)

        out = F.scaled_dot_product_attention(Q, K, V, is_causal=(T > 1), dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.linear(out))

    def forward(self, x, kv_cache: KVCache | None = None, layer_idx: int = 0):
        """Applying the Multi-Head Attention in parallel
        
        The idea is to run the attention mechanism on the input in parallel. With this implementation,
        the net will learn different aspects of the input in each layer. As the authors state:

        >>> "Multi-head attention allows the model to jointly attend to information from different representation
        >>> subspaces at different positions. With a single attention head, averaging inhibits this."
        """
        if self._qkv_weight is not None and not self.training:
            return self._forward_fused(x, kv_cache=kv_cache, layer_idx=layer_idx)

        out = torch.cat(
            [h(x, kv_cache=kv_cache, layer_idx=layer_idx, head_idx=i) for i, h in enumerate(self.heads)],
            dim=-1,
        ) # concatenate on the last dim, Channels
        # applying the linear projection, as stated by the authors
        out = self.linear(out)
        out = self.dropout(out)

        return out

# --- Transformer Block ---
class Block(nn.Module):
    def __init__(self, n_heads: int, emb_dim: int, context_size: int):
        """Implementation of the Transformer block. 
        
        Inspired by Karpathy, this implementation does not have the "second" multi-head attention
        presented in the original architecture. This only implements the Masked Attention.
        """
        super().__init__()
        head_size = emb_dim//n_heads

        # "core" of the transformer
        self.self_attention = MultiHeadAttention(n_heads, emb_dim, head_size, context_size)
        self.ffwd = MLP(in_dim=emb_dim, out_dim=emb_dim, hidden_dim=4*emb_dim, hidden_layers=1) # simpe ffwd net

        # normalization
        self.layer_norm1 = nn.LayerNorm(emb_dim)
        self.layer_norm2 = nn.LayerNorm(emb_dim)
    
    def forward(self, x, kv_cache: KVCache | None = None, layer_idx: int = 0):
        # Use gradient checkpointing whenever grads are enabled (including GRPO's eval-mode
        # backward pass) and no KV-cache is active; skip it during inference/generation.
        if torch.is_grad_enabled() and kv_cache is None:
            # adding the skip connections
            x = x + torch.utils.checkpoint.checkpoint(
                self.self_attention, self.layer_norm1(x), use_reentrant=False
            )
            x = x + torch.utils.checkpoint.checkpoint(
                self.ffwd, self.layer_norm2(x), use_reentrant=False
            )
        else:
            x = x + self.self_attention(self.layer_norm1(x), kv_cache=kv_cache, layer_idx=layer_idx)
            x = x + self.ffwd(self.layer_norm2(x))

        return x

# --- Transformer ---
class Transformer(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, context_size: int, n_layers: int, n_heads):
        super().__init__()
        # variables
        self.context_size = context_size
        self.head_size = emb_dim // n_heads
        self.embeddings = nn.Embedding(vocab_size, emb_dim)
        self.blocks = nn.Sequential(*[Block(n_heads, emb_dim, context_size) for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(emb_dim)
        self.linear = nn.Linear(emb_dim, vocab_size)

    def fuse_attention(self) -> "Transformer":
        """Fuses per-head Q/K/V weights across all blocks for fast eval/inference."""
        for block in self.blocks:
            block.self_attention.fuse_heads()
        return self
    
    def forward(self, idx, targets=None, kv_cache: KVCache | None = None):
        """Implementing the forward pass on the Transformer"""
        # the input to the transformer are the tokens, shaped (B, T), where B is the
        # batch size and T the temporal component (context window). As per the paper,
        # tokens are converted into embeddings. 
        B, T = idx.shape
        token_embeddings = self.embeddings(idx) # (B, T) -> (B, T, C) adding the channels (embeddings) dim
        # Generate the positional encoding embeddings. For this, we will simply initialize the embeddings
        # with the size of the temporal component, which will provide us a form of representing the position that the words have in the sentence.
        # The authors explain that since the transformer has no Recurrence nor Convolution, it is necessary to create means for the 
        # model to use the sequence order, hence, the positional encoding:
        # >>> "Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, 
        # >>> we must inject some information about the relative or absolute position of the tokens in the sequence.""
        #
        # In the paper, the authors use a Sine function to represent the positional encoding.
        # ==== UPDATE ====
        # The original implementation uses Sine. As per 2021 and beyond, the industry pattern is using RoPE, which is implemented directly in the attention
        # head. I left my legacy implementation here as a legacy demonstration of what I did before RoPE. The legacy implementation followed
        # Karpathy's video.
        # 
        # positional_encoding = self.pos_encoding(torch.arange(T, device=DEVICE)) # (B, T) -> (B, T, C) adds embeddings for the position
        # x = token_embeddings + positional_encoding
        x = token_embeddings
        for layer_idx, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_cache, layer_idx=layer_idx)
        x = self.layer_norm(x)
        logits = self.linear(x) # (B, T, C) -> (B, T, vocab_size)
        
        # This logic allows us to use the forward pass for training and for generating:
        # if targets are provided, the model will be trained. If targets are not passed, the model simply outputs
        # the logits, which are then used on softmax.
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(-1)

            loss = F.cross_entropy(logits, targets, ignore_index=-100) # ignores the masks -> Model does not learn from mask.

        return logits, loss

    def _top_p_filter(self, probs, top_p):
        """Nucleus (top-p) filtering: zeroes out the tail of the distribution beyond
        the smallest set of tokens whose cumulative probability exceeds top_p, then
        renormalizes so the remaining probabilities sum to 1.
        """
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # shift by sorted_probs so the token that first crosses top_p is kept (nucleus boundary)
        sorted_mask = cumulative_probs - sorted_probs > top_p
        sorted_probs[sorted_mask] = 0.0

        probs = torch.zeros_like(probs).scatter_(-1, sorted_indices, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs

    def generate(
        self,
        idx,
        max_new_tokens,
        top_p=None,
        eos_token_id=None,
        temperature=1.0,
        use_cache=True,
        on_first_token=None,
    ):
        """Implementing the inference pass of the transformer"""
        finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        loss = None
        kv_cache = None
        if use_cache:
            max_cache_len = min(idx.shape[1] + max_new_tokens, self.context_size)
            kv_cache = KVCache(max_seq_len=max_cache_len)

        for step in range(max_new_tokens):
            if kv_cache is not None and kv_cache.seq_len(0, 0) < self.context_size:
                # Step 0 (prefill): feed prompt (cropped to context_size).
                # Subsequent steps (decode): feed only the single newly generated token.
                idx_input = idx[:, -self.context_size:] if step == 0 else idx[:, -1:]
                logits, loss = self.forward(idx_input, kv_cache=kv_cache)
            else:
                # Uncached path (use_cache=False, or sequence grew past context_size
                # and needs the sliding window — drop cache so we stay exact).
                kv_cache = None
                idx_context = idx[:, -self.context_size:]
                logits, loss = self.forward(idx_context)

            # focus only on last time step
            logits = logits[:, -1, :] # (B, C)
            # softmax and sampling
            if temperature == 0:
                # temperature=0 is greedy decoding — dividing by it would be a div-by-zero
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_p is not None:
                    probs = self._top_p_filter(probs, top_p)
                next_token = torch.multinomial(probs, 1)
            # now we concatenate the next token on the sequence
            idx = torch.cat((idx, next_token), dim=-1)
            if step == 0 and on_first_token is not None:
                on_first_token()

            # stop once every sequence in the batch has produced the EOS token
            if eos_token_id is not None:
                finished |= (next_token.squeeze(-1) == eos_token_id)
                if finished.all():
                    break

        return idx, loss
