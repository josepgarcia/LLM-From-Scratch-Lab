"""Batería mínima de pruebas de cordura para LLM Scratch Lab."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_lab.config import load_yaml, validate_experiment_config
from llm_lab.sanity import (
    DEFAULT_CHAT_SPECIAL_TOKENS,
    assert_checkpoint_resume_parity,
    assert_initial_loss_near_random,
    assert_no_future_leakage,
    assert_overfits_single_batch,
    assert_special_tokens_reserved,
    assert_tokenizer_roundtrip,
    build_causal_mask,
    check_loss_near_baseline,
    expected_initial_loss,
    verify_causal_mask_matrix,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestConfigProfiles(unittest.TestCase):
    def test_all_experiment_configs_are_valid(self) -> None:
        config_files = sorted((REPO_ROOT / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(config_files), 7)

        for cfg_path in config_files:
            with self.subTest(config=cfg_path.name):
                cfg = load_yaml(cfg_path)
                errors = validate_experiment_config(cfg)
                self.assertEqual(errors, [], f"Errores en {cfg_path.name}: {errors}")

                mix = cfg.get("data_mix_tokens")
                if mix is not None:
                    self.assertAlmostEqual(
                        sum(mix.values()),
                        1.0,
                        places=6,
                        msg=f"La mezcla de tokens en {cfg_path.name} no suma 1.0",
                    )

    def test_sft_requires_reserved_chat_tokens(self) -> None:
        cfg = load_yaml(REPO_ROOT / "configs" / "generalista-es-cpu-demo.yaml")
        cfg["tokenizer"]["special_tokens"] = ["<|bos|>", "<|eos|>"]
        errors = validate_experiment_config(cfg)
        self.assertTrue(
            any("tokens especiales" in err for err in errors),
            f"Se esperaba error por tokens especiales faltantes, obtenido: {errors}",
        )

    def test_invalid_types_and_null_sections_are_rejected_without_raising(self) -> None:
        base = load_yaml(REPO_ROOT / "configs" / "tinystories-cpu-demo.yaml")

        null_model = dict(base, model=None)
        errors = validate_experiment_config(null_model)
        self.assertTrue(
            any("'model'" in err for err in errors),
            f"Se esperaba error controlado para model=None, obtenido: {errors}",
        )

        bool_tokens = load_yaml(REPO_ROOT / "configs" / "tinystories-cpu-demo.yaml")
        bool_tokens["training"]["target_tokens"] = True
        errors = validate_experiment_config(bool_tokens)
        self.assertTrue(
            any("target_tokens" in err for err in errors),
            f"Se esperaba error para target_tokens=True, obtenido: {errors}",
        )

        bool_vocab = load_yaml(REPO_ROOT / "configs" / "tinystories-cpu-demo.yaml")
        bool_vocab["model"]["vocab_size"] = True
        bool_vocab["tokenizer"]["vocab_size"] = True
        errors = validate_experiment_config(bool_vocab)
        self.assertTrue(
            any("vocab_size" in err for err in errors),
            f"Se esperaba error para vocab_size=True, obtenido: {errors}",
        )

        bad_mix = load_yaml(REPO_ROOT / "configs" / "generalista-es-cpu-demo.yaml")
        bad_mix["data_mix_tokens"] = {"fineweb2_es": 0.7, "wikipedia_es": 0.7}
        errors = validate_experiment_config(bad_mix)
        self.assertTrue(
            any("data_mix_tokens" in err for err in errors),
            f"Se esperaba error para mezcla que no suma 1.0, obtenido: {errors}",
        )


class TestPurePythonSanity(unittest.TestCase):
    def test_causal_mask_blocks_future_positions(self) -> None:
        mask = build_causal_mask(5)
        verify_causal_mask_matrix(mask)

        broken = [list(row) for row in mask]
        broken[1][2] = True  # Fuga del futuro
        with self.assertRaises(AssertionError):
            verify_causal_mask_matrix(broken)

    def test_initial_loss_baseline_ln_vocab(self) -> None:
        self.assertAlmostEqual(expected_initial_loss(8192), math.log(8192), places=6)
        ok, baseline = check_loss_near_baseline(math.log(8192) + 0.1, vocab_size=8192)
        self.assertTrue(ok)
        self.assertAlmostEqual(baseline, math.log(8192), places=6)

        not_ok, _ = check_loss_near_baseline(0.5, vocab_size=8192)
        self.assertFalse(not_ok)

    def test_tokenizer_roundtrip_spanish_and_code(self) -> None:
        # Codificador UTF-8 byte-level como referencia mínima determinista
        encode = lambda text: list(text.encode("utf-8"))
        decode = lambda ids: bytes(ids).decode("utf-8")
        assert_tokenizer_roundtrip(encode, decode)

    def test_reserved_special_tokens(self) -> None:
        assert_special_tokens_reserved(
            [*DEFAULT_CHAT_SPECIAL_TOKENS, "<|system|>", "<|end_turn|>"]
        )
        with self.assertRaises(AssertionError):
            assert_special_tokens_reserved(["<|bos|>", "<|eos|>"])


class TestCheckEnvScript(unittest.TestCase):
    def test_check_env_json_output(self) -> None:
        script = REPO_ROOT / "scripts" / "check_env.py"
        result = subprocess.run(
            [sys.executable, str(script), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        for key in ("system", "disk", "packages", "nvidia_smi", "pytorch"):
            self.assertIn(key, payload)

    def test_pending_spark_checks_flags_disk_gpu_bf16_and_sdpa(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "check_env", REPO_ROOT / "scripts" / "check_env.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        pending = module.evaluate_pending_spark_checks(
            system={"machine": "aarch64"},
            disk={"free_gb": 5.0, "min_free_gb": 20.0, "meets_min_free_gb": False},
            nvidia={"available": True, "gpus": []},
            pytorch={
                "installed": True,
                "cuda_available": True,
                "bf16_supported": False,
                "sdpa_available": False,
            },
        )
        joined = "\n".join(pending)
        self.assertEqual(len(pending), 4, f"Pendientes inesperados: {pending}")
        self.assertIn("disco", joined.lower())
        self.assertIn("gpu", joined.lower())
        self.assertIn("bf16", joined.lower())
        self.assertIn("sdpa", joined.lower())

        ready = module.evaluate_pending_spark_checks(
            system={"machine": "aarch64"},
            disk={"free_gb": 200.0, "min_free_gb": 20.0, "meets_min_free_gb": True},
            nvidia={"available": True, "gpus": [{"name": "NVIDIA GB10"}]},
            pytorch={
                "installed": True,
                "cuda_available": True,
                "bf16_supported": True,
                "sdpa_available": True,
            },
        )
        self.assertEqual(ready, [])


@unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno")
class TestPyTorchSanity(unittest.TestCase):
    def _build_tiny_causal_lm(self, vocab_size: int = 32, d_model: int = 32):
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        class TinyCausalLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab_size, d_model)
                self.qkv = nn.Linear(d_model, 3 * d_model)
                self.proj = nn.Linear(d_model, d_model)
                self.drop = nn.Dropout(0.1)
                self.head = nn.Linear(d_model, vocab_size)

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                x = self.emb(idx)
                q, k, v = self.qkv(x).chunk(3, dim=-1)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self.drop(self.proj(attn))
                return self.head(x)

        return TinyCausalLM()

    def test_pytorch_five_sanity_checks(self) -> None:
        import torch  # type: ignore[import-not-found]

        vocab_size = 32
        model = self._build_tiny_causal_lm(vocab_size=vocab_size)
        assert_no_future_leakage(model, vocab_size=vocab_size, seq_len=8)
        assert_initial_loss_near_random(model, vocab_size=vocab_size, seq_len=16)
        assert_overfits_single_batch(
            self._build_tiny_causal_lm(vocab_size=vocab_size),
            vocab_size=vocab_size,
            steps=100,
            lr=1e-2,
            max_final_loss=0.25,
        )

        torch.manual_seed(7)
        batches = [
            (
                torch.randint(0, vocab_size, (2, 8)),
                torch.randint(0, vocab_size, (2, 8)),
            )
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            assert_checkpoint_resume_parity(
                model_factory=lambda: self._build_tiny_causal_lm(vocab_size=vocab_size),
                optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3),
                batches=batches,
                checkpoint_path=Path(tmp) / "ckpt.pt",
                split_step=2,
            )


if __name__ == "__main__":
    unittest.main()
