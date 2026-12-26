"""Lección 05 — Entrenamiento, pruebas de cordura y checkpoints.

Archivo: code/fase1/05_entrenar_cordura_demo.py
Lección: docs/05-entrenamiento-cordura-y-checkpoints.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase1/05_entrenar_cordura_demo.py
- CPU local (Windows):     py -3 code/fase1/05_entrenar_cordura_demo.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/05_entrenar_cordura_demo.py
- Docker (DGX Spark):      docker compose -f docker/docker-compose.yml --profile spark run --rm spark python3 code/fase1/05_entrenar_cordura_demo.py
"""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_lab.sanity import check_loss_near_baseline, expected_initial_loss
from llm_lab.training import (
    effective_batch_tokens,
    estimate_training_hours,
    train_pure_python_with_resume,
)


def main() -> None:
    V = 8
    lr = 2.0
    patron = [(i, (i + 1) % V) for i in range(V)]
    lotes = [patron for _ in range(40)]

    # Ejercicio: prueba lr=0.05 y lr=50.0 tras predecir el patrón de la curva.
    continua = train_pure_python_with_resume(lotes, vocab_size=V, lr=lr, seed=42)
    baseline = expected_initial_loss(V)
    cerca_azar, _ = check_loss_near_baseline(continua["initial_loss"], vocab_size=V)
    print(f"Referencia uniforme ln({V}): {baseline:.4f}")
    print(f"Pérdida inicial paso 1:       {continua['initial_loss']:.4f} (¿cerca de ln(V)? {cerca_azar})")
    print(f"Pérdida antes de actualizar en el paso 40:        {continua['final_loss']:.4f} (sobreajuste en un lote)")

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ckpt_step20.json"
        train_pure_python_with_resume(
            lotes, vocab_size=V, lr=lr, seed=42, checkpoint_path=ckpt, stop_after_step=20
        )
        reanudada = train_pure_python_with_resume(
            lotes, vocab_size=V, lr=lr, seed=42, resume_from=ckpt
        )

    diff_perdida = abs(continua["final_loss"] - reanudada["final_loss"])
    diff_pesos = max(
        abs(a - b)
        for row_a, row_b in zip(continua["model"].logits, reanudada["model"].logits)
        for a, b in zip(row_a, row_b)
    )
    assert continua["history"] == reanudada["history"]
    assert diff_pesos == 0.0
    print("\nParidad tras reanudar en paso 20 -> 40:")
    print(f"  Diferencia en pérdida final: {diff_perdida:.8f}")
    print(f"  Diferencia máxima en pesos:  {diff_pesos:.8f}")

    batch_tok = effective_batch_tokens(micro_batch_size=8, context_length=512, grad_accum_steps=4)
    horas_a = estimate_training_hours(target_tokens=200_000_000, tokens_per_sec=25_000)
    horas_c = estimate_training_hours(target_tokens=5_000_000_000, tokens_per_sec=10_000)
    print(f"\nBatch efectivo (8 x 512 x 4):  {batch_tok:,} tokens/paso")
    print(f"TinyStories 200M a 25k tok/s:  {horas_a:.2f} h")
    print(f"Tech ES 5000M a 10k tok/s:     {horas_c:.2f} h ({horas_c / 24:.2f} días)")


if __name__ == "__main__":
    main()
