"""Lección 04 — Bloque Transformer y arquitectura GPT mínima.

Archivo: code/fase1/04_gpt_demo.py
Lección: docs/04-bloque-transformer-y-gpt.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase1/04_gpt_demo.py
- CPU local (Windows):     py -3 code/fase1/04_gpt_demo.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/04_gpt_demo.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_lab.config import load_yaml
from llm_lab.gpt import (
    GPTConfig,
    count_gpt_parameters,
    gelu_scalar,
    layer_norm_1d,
    pure_python_transformer_block,
)


def main() -> None:
    # 1. LayerNorm sin escala ni desplazamiento aprendidos
    vec = [2.0, 4.0, 6.0, 8.0]
    normed = layer_norm_1d(vec)
    media = sum(normed) / len(normed)
    varianza = sum((v - media) ** 2 for v in normed) / len(normed)
    print("LayerNorm:", [round(v, 3) for v in normed])
    print(f"  media={media:.6f}, varianza={varianza:.6f}")

    # 2. Comparación ReLU vs GELU
    print("\nComparación ReLU vs GELU:")
    for val in (-2.0, -1.0, -0.5, 0.0, 1.0, 2.0):
        print(f"  x={val:5.1f} -> ReLU={max(0.0, val):6.3f} | GELU={gelu_scalar(val):6.3f}")

    # 3. Un bloque Transformer completo (Pre-Norm + atención causal + MLP GELU + residual)
    x = [[1.0, 0.2], [0.1, 1.0], [-0.4, 0.7]]
    w_q = [[0.8, 0.1], [-0.2, 0.9]]
    w_k = [[0.7, -0.3], [0.3, 0.8]]
    w_v = [[0.5, 0.2], [-0.1, 0.6]]
    w_o = [[0.6, 0.0], [0.0, 0.6]]
    w_fc1 = [[0.5, -0.4, 0.3, 0.2], [-0.2, 0.6, 0.4, -0.5]]  # expansión mini 2 -> 4
    w_fc2 = [[0.3, -0.2], [0.2, 0.4], [-0.1, 0.3], [0.4, 0.1]]

    out = pure_python_transformer_block(x, w_q, w_k, w_v, w_o, w_fc1, w_fc2)
    x_futuro = [x[0], x[1], [9.0, -9.0]]
    out_futuro = pure_python_transformer_block(x_futuro, w_q, w_k, w_v, w_o, w_fc1, w_fc2)
    fuga_pos0 = max(abs(a - b) for a, b in zip(out[0], out_futuro[0]))
    print(f"\nForma entrada: ({len(x)}, {len(x[0])}) -> Forma salida: ({len(out)}, {len(out[0])})")
    print("Salida bloque Transformer:", [[round(v, 3) for v in row] for row in out])
    print(f"Cambio en pos=0 al alterar pos=2 (fuga causal): {fuga_pos0:.6f}")

    # 4. Presupuesto real de parámetros desde los perfiles YAML del laboratorio
    print("\nRecuento exacto de parámetros:")
    for rel in ("configs/tinystories-cpu-demo.yaml", "configs/tinystories-spark.yaml"):
        cfg = GPTConfig.from_yaml_config(load_yaml(ROOT / rel))
        stats = count_gpt_parameters(cfg)
        print(
            f"  {rel}: {stats['total']:,} con weight tying "
            f"({stats['total_without_tying']:,} sin tying)"
        )

    gpt2_small = GPTConfig(
        vocab_size=50257,
        context_length=1024,
        d_model=768,
        n_layers=12,
        n_heads=12,
        qkv_bias=True,
        tie_weights=True,
    )
    stats_gpt2 = count_gpt_parameters(gpt2_small)
    print(
        f"  MiniGPT (qkv_bias=True): {stats_gpt2['total']:,} con tying "
        f"({stats_gpt2['total_without_tying']:,} sin tying)"
    )


if __name__ == "__main__":
    main()
