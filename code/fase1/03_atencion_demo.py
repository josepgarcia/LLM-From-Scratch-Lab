"""Lección 03 — Embeddings y atención causal.

Archivo: code/fase1/03_atencion_demo.py
Lección: docs/03-embeddings-y-atencion-causal.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase1/03_atencion_demo.py
- CPU local (Windows):     py -3 code/fase1/03_atencion_demo.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/03_atencion_demo.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_lab.attention import (
    causal_self_attention_step,
    check_no_future_leakage_pure_python,
    count_attention_params,
    embed_tokens_and_positions,
)


def main() -> None:
    # Vocabulario diminuto: 0="el", 1="gato", 2="perro", 3="y"
    vocab = {0: "el", 1: "gato", 2: "perro", 3: "y"}
    token_ids = [0, 1, 3, 0]  # "el gato y el"

    token_table = [
        [1.0, 0.0],   # 0: "el"
        [0.0, 1.0],   # 1: "gato"
        [0.5, 0.5],   # 2: "perro"
        [-0.5, 0.5],  # 3: "y"
    ]
    pos_table = [
        [0.0, 0.1],   # pos 0
        [0.1, 0.0],   # pos 1
        [0.2, -0.1],  # pos 2
        [0.3, 0.2],   # pos 3
    ]

    x = embed_tokens_and_positions(token_ids, token_table, pos_table)
    print("Embeddings (token + posición):")
    for pos, (tid, vec) in enumerate(zip(token_ids, x)):
        print(f"  pos={pos} ({vocab[tid]:>6}): {[round(v, 3) for v in vec]}")

    w_q = [[1.0, 0.2], [-0.3, 1.0]]
    w_k = [[0.8, -0.2], [0.4, 0.9]]
    w_v = [[1.0, 0.0], [0.0, 1.0]]

    contexto, pesos = causal_self_attention_step(x, w_q, w_k, w_v, causal=True)
    print("\nMatriz de pesos de atención causal (cada fila suma 1.0):")
    for pos, fila in enumerate(pesos):
        redondeada = [round(w, 3) for w in fila]
        print(f"  pos={pos}: {redondeada}  (suma={sum(fila):.3f})")

    print("\nVectores de contexto resultantes:")
    for pos, vec in enumerate(contexto):
        print(f"  Z[{pos}]: {[round(v, 3) for v in vec]}")

    diff_causal = check_no_future_leakage_pure_python(x, w_q, w_k, w_v, cut=2, causal=True)
    diff_sin_mascara = check_no_future_leakage_pure_python(x, w_q, w_k, w_v, cut=2, causal=False)
    print(f"\nCambio máximo en pos<2 al alterar el futuro (causal=True):  {diff_causal:.6f}")
    print(f"Cambio máximo en pos<2 al alterar el futuro (causal=False): {diff_sin_mascara:.6f}")

    # Ejercicio: comprueba también count_attention_params(1024) y pos_table a cero.
    for nombre, d_model in (("TinyStories (384)", 384), ("Generalista ES (768)", 768)):
        print(f"Parámetros MHA en {nombre}: {count_attention_params(d_model):,}")


if __name__ == "__main__":
    main()
