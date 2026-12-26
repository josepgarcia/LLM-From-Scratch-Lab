"""Pruebas para embeddings y atención causal (lección 03)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_lab.attention import (
    build_torch_multihead_attention,
    causal_self_attention_step,
    check_no_future_leakage_pure_python,
    count_attention_params,
    embed_tokens_and_positions,
    softmax_row,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestEmbeddingsAndAttentionPurePython(unittest.TestCase):
    def setUp(self) -> None:
        self.token_table = [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [-0.5, 0.5],
        ]
        self.pos_table = [
            [0.0, 0.1],
            [0.1, 0.0],
            [0.2, -0.1],
            [0.3, 0.2],
        ]
        self.w_q = [[1.0, 0.2], [-0.3, 1.0]]
        self.w_k = [[0.8, -0.2], [0.4, 0.9]]
        self.w_v = [[1.0, 0.0], [0.0, 1.0]]

    def test_positional_embeddings_differentiate_repeated_tokens(self) -> None:
        x = embed_tokens_and_positions([0, 1, 3, 0], self.token_table, self.pos_table)
        self.assertEqual(len(x), 4)
        self.assertNotEqual(x[0], x[3])
        self.assertAlmostEqual(x[0][0], 1.0, places=6)
        self.assertAlmostEqual(x[3][0], 1.3, places=6)

    def test_softmax_masks_minus_inf_to_exact_zero(self) -> None:
        probs = softmax_row([1.0, -math.inf, -math.inf])
        self.assertAlmostEqual(probs[0], 1.0, places=9)
        self.assertEqual(probs[1], 0.0)
        self.assertEqual(probs[2], 0.0)

    def test_causal_weights_have_zero_upper_triangle_and_sum_to_one(self) -> None:
        x = embed_tokens_and_positions([0, 1, 3, 0], self.token_table, self.pos_table)
        context, weights = causal_self_attention_step(
            x, self.w_q, self.w_k, self.w_v, causal=True
        )
        self.assertEqual(len(context), 4)
        self.assertEqual(len(weights), 4)
        for i, row in enumerate(weights):
            self.assertAlmostEqual(sum(row), 1.0, places=9)
            for j in range(i + 1, len(row)):
                self.assertEqual(row[j], 0.0, f"Peso futuro distinto de 0 en ({i}, {j})")

    def test_no_future_leakage_with_causal_mask_and_leakage_without_it(self) -> None:
        x = embed_tokens_and_positions([0, 1, 3, 0], self.token_table, self.pos_table)
        diff_causal = check_no_future_leakage_pure_python(
            x, self.w_q, self.w_k, self.w_v, cut=2, causal=True
        )
        diff_non_causal = check_no_future_leakage_pure_python(
            x, self.w_q, self.w_k, self.w_v, cut=2, causal=False
        )
        self.assertEqual(diff_causal, 0.0)
        self.assertGreater(diff_non_causal, 1e-3)

    def test_count_attention_params(self) -> None:
        self.assertEqual(count_attention_params(384, qkv_bias=False), 4 * 384 * 384)
        self.assertEqual(count_attention_params(768, qkv_bias=False), 4 * 768 * 768)
        self.assertEqual(count_attention_params(1024, qkv_bias=False), 4_194_304)
        self.assertEqual(
            count_attention_params(64, qkv_bias=True), 4 * (64 * 64 + 64)
        )


@unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno")
class TestPyTorchMultiHeadAttention(unittest.TestCase):
    def test_sdpa_and_manual_causal_mask_match_and_block_future(self) -> None:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(42)
        mha_manual = build_torch_multihead_attention(
            d_model=16, n_heads=4, context_length=8, dropout=0.0, use_sdpa=False
        )
        mha_sdpa = build_torch_multihead_attention(
            d_model=16, n_heads=4, context_length=8, dropout=0.0, use_sdpa=True
        )
        mha_sdpa.load_state_dict(mha_manual.state_dict())
        mha_manual.eval()
        mha_sdpa.eval()

        x = torch.randn(2, 6, 16)
        with torch.no_grad():
            y_manual = mha_manual(x)
            y_sdpa = mha_sdpa(x)
            self.assertEqual(tuple(y_manual.shape), (2, 6, 16))
            self.assertLess((y_manual - y_sdpa).abs().max().item(), 1e-5)

            x_future = x.clone()
            x_future[:, 3:, :] += 10.0
            y_future = mha_sdpa(x_future)
            self.assertLess((y_sdpa[:, :3, :] - y_future[:, :3, :]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
