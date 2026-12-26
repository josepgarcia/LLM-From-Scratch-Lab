"""Lección 05 (Parte B) — Prueba de 20 pasos de MiniGPT y reanudación en PyTorch.

Archivo: code/fase1/05_smoke_gpt.py
Lección: docs/05-entrenamiento-cordura-y-checkpoints.md

Requiere PyTorch instalado (ver docker/README.md).
Cómo reproducirlo desde la raíz del repositorio:
- .venv único (portátil / Mac MPS): source .venv/bin/activate && python3 code/fase1/05_smoke_gpt.py
- Docker (CPU portátil):            docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/05_smoke_gpt.py
- Docker (NVIDIA DGX Spark CUDA):   docker compose -f docker/docker-compose.yml --profile spark run --rm spark python3 code/fase1/05_smoke_gpt.py
"""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from llm_lab.config import load_yaml
from llm_lab.gpt import GPTConfig, build_torch_gpt
from llm_lab.training import load_torch_checkpoint, run_torch_smoke_train


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = GPTConfig.from_yaml_config(load_yaml(ROOT / "configs" / "tinystories-cpu-demo.yaml"))
    model = build_torch_gpt(cfg)
    batches = []
    for _ in range(21):
        ids = torch.randint(0, cfg.vocab_size, (2, cfg.context_length + 1))
        batches.append((ids[:, :-1], ids[:, 1:]))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "paso20.pt"
        stats = run_torch_smoke_train(
            model,
            batches[:20],
            device=device,
            grad_accum_steps=1,
            use_bf16=(device == "cuda"),
            use_fused_adamw=(device == "cuda"),
            checkpoint_path=path,
        )
        print("Dispositivo:", device)
        for key in (
            "optimizer_steps",
            "tokens_seen",
            "tokens_per_sec",
            "initial_loss",
            "final_loss",
            "bf16_active",
            "peak_cuda_memory_mb",
        ):
            print(key, stats[key])

        # Restaurar el modelo y AdamW antes de procesar el siguiente lote.
        restored = build_torch_gpt(cfg).to(device)
        optimizer = torch.optim.AdamW(restored.parameters())
        state = load_torch_checkpoint(path, restored, optimizer, map_location="cpu")
        assert state["step"] == state["data_index"] == 20
        assert stats["tokens_seen"] == 20 * 2 * cfg.context_length
        assert optimizer.state
        for original, loaded in zip(model.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(original, loaded, rtol=0, atol=0)

        x, y = batches[state["data_index"]]
        restored.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=stats["bf16_active"]):
            logits = restored(x.to(device))
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.to(device).reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("Pérdida no finita al reanudar")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(restored.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
        print("Paso reanudado:", state["step"] + 1, "Pérdida:", loss.item())


if __name__ == "__main__":
    main()
