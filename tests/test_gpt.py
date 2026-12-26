"""Pruebas para bloque Transformer y arquitectura MiniGPT (lección 04)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_lab.config import load_yaml
from llm_lab.gpt import (
    GPTConfig,
    build_torch_gpt,
    count_gpt_parameters,
    gelu_scalar,
    layer_norm_1d,
    pure_python_transformer_block,
)
from llm_lab.sanity import (
    assert_initial_loss_near_random,
    assert_no_future_leakage,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestGPTPurePython(unittest.TestCase):
    def test_layer_norm_zero_mean_unit_variance(self) -> None:
        normed = layer_norm_1d([2.0, 4.0, 6.0, 8.0])
        mean = sum(normed) / len(normed)
        var = sum((v - mean) ** 2 for v in normed) / len(normed)
        self.assertAlmostEqual(mean, 0.0, places=6)
        self.assertAlmostEqual(var, 1.0, places=4)

    def test_gelu_smooth_on_negatives_and_positive_for_positives(self) -> None:
        self.assertAlmostEqual(gelu_scalar(0.0), 0.0, places=6)
        self.assertLess(gelu_scalar(-0.5), 0.0)  # Gradiente/salida no colapsada como ReLU
        self.assertGreater(gelu_scalar(1.0), 0.8)

    def test_transformer_block_preserves_shape_and_causality(self) -> None:
        x = [[1.0, 0.2], [0.1, 1.0], [-0.4, 0.7]]
        w_q = [[0.8, 0.1], [-0.2, 0.9]]
        w_k = [[0.7, -0.3], [0.3, 0.8]]
        w_v = [[0.5, 0.2], [-0.1, 0.6]]
        w_o = [[0.6, 0.0], [0.0, 0.6]]
        w_fc1 = [[0.5, -0.4, 0.3, 0.2], [-0.2, 0.6, 0.4, -0.5]]
        w_fc2 = [[0.3, -0.2], [0.2, 0.4], [-0.1, 0.3], [0.4, 0.1]]

        out = pure_python_transformer_block(x, w_q, w_k, w_v, w_o, w_fc1, w_fc2)
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 2)

        x_future = [x[0], x[1], [9.0, -9.0]]
        out_future = pure_python_transformer_block(
            x_future, w_q, w_k, w_v, w_o, w_fc1, w_fc2
        )
        for pos in (0, 1):
            for a, b in zip(out[pos], out_future[pos]):
                self.assertAlmostEqual(a, b, places=9)

    def test_parameter_counts_match_gpt2_small_and_yaml_profiles(self) -> None:
        gpt2 = GPTConfig(
            vocab_size=50257,
            context_length=1024,
            d_model=768,
            n_layers=12,
            n_heads=12,
            qkv_bias=True,
            tie_weights=True,
        )
        stats = count_gpt_parameters(gpt2)
        self.assertEqual(stats["total"], 124_439_808)
        self.assertEqual(stats["total_without_tying"], 163_037_184)

        tiny_cfg = GPTConfig.from_yaml_config(
            load_yaml(REPO_ROOT / "configs" / "tinystories-spark.yaml")
        )
        tiny_stats = count_gpt_parameters(tiny_cfg)
        self.assertEqual(tiny_stats["total"], 13_980_672)

    def test_invalid_gpt_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(vocab_size=64, context_length=16, d_model=15, n_layers=2, n_heads=4)
        with self.assertRaises(ValueError):
            GPTConfig(vocab_size=True, context_length=16, d_model=16, n_layers=2, n_heads=4)  # type: ignore[arg-type]


@unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno")
class TestPyTorchMiniGPT(unittest.TestCase):
    def test_torch_gpt_shapes_param_count_sanity_and_generation(self) -> None:
        import torch  # type: ignore[import-not-found]

        cfg = GPTConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_layers=2,
            n_heads=4,
            qkv_bias=False,
            tie_weights=True,
        )
        model = build_torch_gpt(cfg)
        actual_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(actual_params, count_gpt_parameters(cfg)["total"])

        assert_no_future_leakage(model, vocab_size=cfg.vocab_size, seq_len=8)
        assert_initial_loss_near_random(model, vocab_size=cfg.vocab_size, seq_len=12)

        prompt = torch.randint(0, cfg.vocab_size, (1, 4))
        generated = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
        self.assertEqual(tuple(generated.shape), (1, 9))


if __name__ == "__main__":
    unittest.main()
