"""Pruebas para bucle de entrenamiento, checkpoints y presupuesto (lección 05)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_lab.gpt import GPTConfig, build_torch_gpt
from llm_lab.sanity import check_loss_near_baseline
from llm_lab.training import (
    effective_batch_tokens,
    estimate_training_hours,
    load_torch_checkpoint,
    run_torch_smoke_train,
    train_pure_python_with_resume,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestTrainingPurePython(unittest.TestCase):
    def test_budget_and_effective_batch_helpers(self) -> None:
        self.assertEqual(effective_batch_tokens(8, 512, 4), 16_384)
        self.assertAlmostEqual(estimate_training_hours(200_000_000, 25_000), 200_000_000 / 90_000_000, places=6)

        with self.assertRaises(ValueError):
            estimate_training_hours(True, 1000)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            effective_batch_tokens(0, 512, 1)

    def test_pure_python_initial_loss_overfit_and_exact_checkpoint_resume(self) -> None:
        v = 8
        pattern = [(i, (i + 1) % v) for i in range(v)]
        batches = [pattern for _ in range(40)]

        continuous = train_pure_python_with_resume(batches, vocab_size=v, lr=2.0, seed=42)
        ok_baseline, _ = check_loss_near_baseline(continuous["initial_loss"], vocab_size=v)
        self.assertTrue(ok_baseline)
        self.assertLess(continuous["final_loss"], 0.15)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt_step20.json"
            train_pure_python_with_resume(
                batches,
                vocab_size=v,
                lr=2.0,
                seed=42,
                checkpoint_path=ckpt,
                stop_after_step=20,
            )
            resumed = train_pure_python_with_resume(
                batches,
                vocab_size=v,
                lr=2.0,
                seed=42,
                resume_from=ckpt,
            )

        self.assertAlmostEqual(continuous["final_loss"], resumed["final_loss"], places=12)
        for row_a, row_b in zip(continuous["model"].logits, resumed["model"].logits):
            for a, b in zip(row_a, row_b):
                self.assertAlmostEqual(a, b, places=12)


@unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno")
class TestPyTorchSmokeTrain(unittest.TestCase):
    def test_smoke_train_and_checkpoint_reload(self) -> None:
        import torch  # type: ignore[import-not-found]

        cfg = GPTConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_layers=2,
            n_heads=4,
            tie_weights=True,
        )
        torch.manual_seed(0)
        model = build_torch_gpt(cfg)
        batches = [
            (
                torch.randint(0, cfg.vocab_size, (2, cfg.context_length)),
                torch.randint(0, cfg.vocab_size, (2, cfg.context_length)),
            )
            for _ in range(10)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "smoke.pt"
            stats = run_torch_smoke_train(
                model,
                batches,
                lr=1e-2,
                grad_accum_steps=2,
                device="cpu",
                checkpoint_path=ckpt,
            )
            self.assertEqual(stats["optimizer_steps"], 5)
            self.assertTrue(math.isfinite(stats["final_loss"]))
            self.assertGreater(stats["tokens_per_sec"], 0.0)
            self.assertTrue(ckpt.exists())

            reloaded = build_torch_gpt(cfg)
            payload = load_torch_checkpoint(ckpt, reloaded)
            self.assertEqual(payload["step"], 5)
            self.assertEqual(payload["data_index"], 10)


if __name__ == "__main__":
    unittest.main()
