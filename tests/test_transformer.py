import torch
import unittest
import src.models.transformer as transformer
from src.models.transformer import *

transformer.DEVICE = "cpu"

# --- Test Hyperparameters ---
VOCAB_SIZE    = 100
EMB_DIM       = 32
CONTEXT_SIZE  = 16
N_HEADS       = 4
N_LAYERS      = 2
HEAD_SIZE     = EMB_DIM // N_HEADS  # 8
BATCH_SIZE    = 2

class TestAttentionHead(unittest.TestCase):

    def setUp(self):
        self.head = AttentionHead(EMB_DIM, HEAD_SIZE, CONTEXT_SIZE)
        self.x = torch.randn(BATCH_SIZE, CONTEXT_SIZE, EMB_DIM)

    def test_output_shape(self):
        out = self.head(self.x)
        self.assertEqual(out.shape, (BATCH_SIZE, CONTEXT_SIZE, HEAD_SIZE))

    def test_shorter_sequence(self):
        """T < context_size should work fine (tests the [:T, :T] tril slice)"""
        x_short = torch.randn(BATCH_SIZE, 5, EMB_DIM)
        out = self.head(x_short)
        self.assertEqual(out.shape, (BATCH_SIZE, 5, HEAD_SIZE))

    def test_rope_output_shape(self):
        cos, sin = self.head.precompute_freqs_cis(CONTEXT_SIZE)
        self.assertEqual(cos.shape, (CONTEXT_SIZE, HEAD_SIZE))
        self.assertEqual(sin.shape, (CONTEXT_SIZE, HEAD_SIZE))

    def test_rope_preserves_norm(self):
        """RoPE should not change the norm of Q and K"""
        Q = torch.randn(BATCH_SIZE, CONTEXT_SIZE, HEAD_SIZE)
        K = torch.randn(BATCH_SIZE, CONTEXT_SIZE, HEAD_SIZE)
        cos, sin = self.head.precompute_freqs_cis(CONTEXT_SIZE)
        Q_rot, K_rot = self.head.rope(Q, K, cos, sin)
        self.assertTrue(torch.allclose(Q.norm(dim=-1), Q_rot.norm(dim=-1), atol=1e-5))
        self.assertTrue(torch.allclose(K.norm(dim=-1), K_rot.norm(dim=-1), atol=1e-5))

    def test_causal_mask(self):
        """Future tokens must not influence past tokens — check attention is causal"""
        self.head.eval()
        x1 = torch.randn(1, CONTEXT_SIZE, EMB_DIM)
        x2 = x1.clone()
        x2[:, -1, :] = torch.randn(EMB_DIM)  # only change the last token
        out1 = self.head(x1)
        out2 = self.head(x2)
        # all positions except the last should be identical
        self.assertTrue(torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-6))


class TestMultiHeadAttention(unittest.TestCase):

    def setUp(self):
        self.mha = MultiHeadAttention(N_HEADS, EMB_DIM, HEAD_SIZE, CONTEXT_SIZE)
        self.x = torch.randn(BATCH_SIZE, CONTEXT_SIZE, EMB_DIM)

    def test_output_shape(self):
        out = self.mha(self.x)
        self.assertEqual(out.shape, (BATCH_SIZE, CONTEXT_SIZE, EMB_DIM))


class TestBlock(unittest.TestCase):

    def setUp(self):
        self.block = Block(N_HEADS, EMB_DIM, CONTEXT_SIZE)
        self.x = torch.randn(BATCH_SIZE, CONTEXT_SIZE, EMB_DIM)

    def test_output_shape(self):
        out = self.block(self.x)
        self.assertEqual(out.shape, (BATCH_SIZE, CONTEXT_SIZE, EMB_DIM))

    def test_residual_connection(self):
        """Output should not be identical to input — residual adds, not replaces"""
        out = self.block(self.x)
        self.assertFalse(torch.allclose(out, self.x))


class TestTransformer(unittest.TestCase):

    def setUp(self):
        self.model = Transformer(VOCAB_SIZE, EMB_DIM, CONTEXT_SIZE, N_LAYERS, N_HEADS)
        self.idx = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, CONTEXT_SIZE))
        self.targets = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, CONTEXT_SIZE))

    def test_forward_no_targets(self):
        logits, loss = self.model(self.idx)
        self.assertIsNone(loss)
        self.assertEqual(logits.shape, (BATCH_SIZE, CONTEXT_SIZE, VOCAB_SIZE))

    def test_forward_with_targets(self):
        logits, loss = self.model(self.idx, self.targets)
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0)

    def test_loss_decreases(self):
        """A single gradient step should reduce the loss"""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        _, loss_before = self.model(self.idx, self.targets)
        loss_before.backward()
        optimizer.step()
        optimizer.zero_grad()
        _, loss_after = self.model(self.idx, self.targets)
        self.assertLess(loss_after.item(), loss_before.item())

    def test_generate_shape(self):
        self.model.eval()
        idx_start = torch.randint(0, VOCAB_SIZE, (1, 1))
        out, _ = self.model.generate(idx_start, max_new_tokens=10)
        self.assertEqual(out.shape, (1, 11))  # 1 seed token + 10 generated

    def test_generate_stays_within_vocab(self):
        self.model.eval()
        idx_start = torch.randint(0, VOCAB_SIZE, (1, 1))
        out, _ = self.model.generate(idx_start, max_new_tokens=10)
        self.assertTrue((out >= 0).all() and (out < VOCAB_SIZE).all())

    def test_kv_cache_matches_uncached_logits(self):
        """Prefill + single-token cached decode must match a full uncached forward pass."""
        self.model.eval()
        seq = torch.randint(0, VOCAB_SIZE, (3, CONTEXT_SIZE))
        with torch.no_grad():
            full_logits, _ = self.model(seq)

            cache = KVCache(max_seq_len=CONTEXT_SIZE)
            prefill_len = 5
            prefill_logits, _ = self.model(seq[:, :prefill_len], kv_cache=cache)
            self.assertTrue(torch.allclose(prefill_logits, full_logits[:, :prefill_len, :], atol=1e-5))

            for pos in range(prefill_len, CONTEXT_SIZE):
                step_logits, _ = self.model(seq[:, pos : pos + 1], kv_cache=cache)
                self.assertTrue(
                    torch.allclose(step_logits, full_logits[:, pos : pos + 1, :], atol=1e-5),
                    f"Logit mismatch at decode position {pos}",
                )

    def test_kv_cache_generate_matches_uncached(self):
        """Greedy generate() with KV-cache must produce identical tokens to uncached,
        both within context_size and when crossing past context_size."""
        self.model.eval()
        prompt = torch.randint(0, VOCAB_SIZE, (3, 6))
        with torch.no_grad():
            # Within context_size (6 + 8 = 14 <= 16)
            out_cached, _ = self.model.generate(prompt, max_new_tokens=8, temperature=0, use_cache=True)
            out_uncached, _ = self.model.generate(prompt, max_new_tokens=8, temperature=0, use_cache=False)
            self.assertTrue(torch.equal(out_cached, out_uncached))

            # Crossing past context_size (6 + 14 = 20 > 16)
            out_cached_long, _ = self.model.generate(prompt, max_new_tokens=14, temperature=0, use_cache=True)
            out_uncached_long, _ = self.model.generate(prompt, max_new_tokens=14, temperature=0, use_cache=False)
            self.assertTrue(torch.equal(out_cached_long, out_uncached_long))

    def test_fused_attention_matches_unfused_logits_and_generate(self):
        """Fused QKV multi-head attention must match unfused logits (<1e-5) and produce
        bit-for-bit identical greedy generations without altering state_dict or param count."""
        self.model.eval()
        keys_before = list(self.model.state_dict().keys())
        params_before = sum(p.numel() for p in self.model.parameters())

        x = torch.randint(0, VOCAB_SIZE, (3, 10))
        prompt = torch.randint(0, VOCAB_SIZE, (3, 6))
        with torch.no_grad():
            unfused_logits, _ = self.model(x)
            unfused_gen, _ = self.model.generate(prompt, max_new_tokens=12, temperature=0, use_cache=True)

        self.model.fuse_attention()
        self.assertEqual(list(self.model.state_dict().keys()), keys_before)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), params_before)

        with torch.no_grad():
            fused_logits, _ = self.model(x)
            fused_gen, _ = self.model.generate(prompt, max_new_tokens=12, temperature=0, use_cache=True)

        self.assertTrue(torch.allclose(fused_logits, unfused_logits, atol=1e-5))
        self.assertTrue(torch.equal(fused_gen, unfused_gen))

unittest.main(argv=[""], exit=False, verbosity=2)