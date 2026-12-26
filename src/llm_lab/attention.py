"""Embeddings de token/posición y atención causal (referencia didáctica en Python + PyTorch)."""

from __future__ import annotations

import math
from typing import Any, Sequence


def matmul_2d(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Multiplica dos matrices 2D: (M, K) @ (K, N) -> (M, N)."""
    if not a or not b or not a[0] or not b[0]:
        raise ValueError("Las matrices no pueden estar vacías.")
    k_a = len(a[0])
    if len(b) != k_a:
        raise ValueError(
            f"Dimensiones incompatibles para multiplicación matricial: "
            f"({len(a)}, {k_a}) @ ({len(b)}, {len(b[0])})."
        )
    n_cols = len(b[0])
    out: list[list[float]] = []
    for row in a:
        if len(row) != k_a:
            raise ValueError("Todas las filas de la matriz izquierda deben tener igual longitud.")
        out_row: list[float] = []
        for col_idx in range(n_cols):
            acc = 0.0
            for k in range(k_a):
                acc += row[k] * b[k][col_idx]
            out_row.append(acc)
        out.append(out_row)
    return out


def transpose_2d(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Transpone una matriz 2D: (M, N) -> (N, M)."""
    if not m or not m[0]:
        raise ValueError("La matriz no puede estar vacía.")
    n_cols = len(m[0])
    return [[row[col_idx] for row in m] for col_idx in range(n_cols)]


def softmax_row(values: Sequence[float]) -> list[float]:
    """Softmax numéricamente estable que convierte -inf en probabilidad exacta 0.0."""
    if not values:
        raise ValueError("La fila para softmax no puede estar vacía.")
    finite_vals = [v for v in values if not math.isinf(v)]
    if not finite_vals:
        raise ValueError("La fila para softmax debe contener al menos un valor finito.")
    max_val = max(finite_vals)
    exps = [0.0 if (math.isinf(v) and v < 0) else math.exp(v - max_val) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def embed_tokens_and_positions(
    token_ids: Sequence[int],
    token_table: Sequence[Sequence[float]],
    pos_table: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Convierte IDs enteros en embeddings sumando el embedding de token y el de posición."""
    if not token_ids:
        raise ValueError("token_ids no puede estar vacío.")
    if len(token_ids) > len(pos_table):
        raise ValueError(
            f"La secuencia ({len(token_ids)}) supera la tabla posicional ({len(pos_table)})."
        )
    vocab_size = len(token_table)
    d_model = len(token_table[0])
    embedded: list[list[float]] = []
    for pos, tok_id in enumerate(token_ids):
        if not (0 <= tok_id < vocab_size):
            raise ValueError(f"Token ID fuera de rango: {tok_id} (vocab_size={vocab_size}).")
        tok_vec = token_table[tok_id]
        pos_vec = pos_table[pos]
        if len(tok_vec) != d_model or len(pos_vec) != d_model:
            raise ValueError("token_table y pos_table deben compartir la misma dimensión d_model.")
        embedded.append([t + p for t, p in zip(tok_vec, pos_vec)])
    return embedded


def causal_self_attention_step(
    x: Sequence[Sequence[float]],
    w_q: Sequence[Sequence[float]],
    w_k: Sequence[Sequence[float]],
    w_v: Sequence[Sequence[float]],
    causal: bool = True,
) -> tuple[list[list[float]], list[list[float]]]:
    """Atención por producto escalar escalado (1/sqrt(d_k)) con máscara causal -inf antes de softmax.

    Devuelve ``(context_vectors, attention_weights)``, donde:
    - ``attention_weights`` tiene forma ``(T, T)`` y cada fila suma 1.0
    - ``context_vectors`` tiene forma ``(T, d_v)``
    """
    q = matmul_2d(x, w_q)
    k = matmul_2d(x, w_k)
    v = matmul_2d(x, w_v)

    d_k = len(k[0])
    scale = 1.0 / math.sqrt(d_k)
    raw_scores = matmul_2d(q, transpose_2d(k))

    seq_len = len(x)
    attention_weights: list[list[float]] = []
    for i in range(seq_len):
        scaled_row = [raw_scores[i][j] * scale for j in range(seq_len)]
        if causal:
            for j in range(i + 1, seq_len):
                scaled_row[j] = -math.inf
        attention_weights.append(softmax_row(scaled_row))

    context = matmul_2d(attention_weights, v)
    return context, attention_weights


def check_no_future_leakage_pure_python(
    x: Sequence[Sequence[float]],
    w_q: Sequence[Sequence[float]],
    w_k: Sequence[Sequence[float]],
    w_v: Sequence[Sequence[float]],
    cut: int | None = None,
    causal: bool = True,
) -> float:
    """Perturba los tokens a partir de ``cut`` y devuelve el cambio máximo en posiciones ``< cut``."""
    seq_len = len(x)
    if seq_len < 2:
        raise ValueError("Se necesitan al menos 2 tokens para comprobar fuga del futuro.")
    split = seq_len // 2 if cut is None else cut
    if not (1 <= split < seq_len):
        raise ValueError(f"cut debe estar entre 1 y {seq_len - 1}.")

    ctx_a, _ = causal_self_attention_step(x, w_q, w_k, w_v, causal=causal)
    x_perturbed = [list(row) for row in x]
    for pos in range(split, seq_len):
        x_perturbed[pos] = [val + 5.0 for val in x_perturbed[pos]]
    ctx_b, _ = causal_self_attention_step(x_perturbed, w_q, w_k, w_v, causal=causal)

    max_diff = 0.0
    for pos in range(split):
        for a_val, b_val in zip(ctx_a[pos], ctx_b[pos]):
            diff = abs(a_val - b_val)
            if diff > max_diff:
                max_diff = diff
    return max_diff


def count_attention_params(d_model: int, qkv_bias: bool = False) -> int:
    """Cuenta los parámetros de las 4 proyecciones lineales (Q, K, V y salida W_o) de MHA."""
    per_proj = d_model * d_model + (d_model if qkv_bias else 0)
    out_proj = d_model * d_model + (d_model if qkv_bias else 0)
    return 3 * per_proj + out_proj


def build_torch_multihead_attention(
    d_model: int,
    n_heads: int,
    context_length: int,
    dropout: float = 0.0,
    qkv_bias: bool = False,
    use_sdpa: bool = True,
) -> Any:
    """Construye un módulo PyTorch CausalMultiHeadAttention (equivalente a Raschka 3.6.2 + SDPA)."""
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "build_torch_multihead_attention requiere PyTorch instalado."
        ) from exc

    if d_model % n_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) debe ser divisible por n_heads ({n_heads})."
        )

    class CausalMultiHeadAttention(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.context_length = context_length
            self.dropout_p = dropout
            self.use_sdpa = use_sdpa and hasattr(F, "scaled_dot_product_attention")

            self.w_q = nn.Linear(d_model, d_model, bias=qkv_bias)
            self.w_k = nn.Linear(d_model, d_model, bias=qkv_bias)
            self.w_v = nn.Linear(d_model, d_model, bias=qkv_bias)
            self.out_proj = nn.Linear(d_model, d_model, bias=qkv_bias)
            self.attn_dropout = nn.Dropout(dropout)

            # Buffer no entrenable que se mueve automáticamente con .to(device) (Raschka 3.5.3)
            self.register_buffer(
                "mask",
                torch.triu(torch.ones(context_length, context_length), diagonal=1).bool(),
            )

        def forward(self, x: Any) -> Any:
            batch_size, seq_len, _ = x.shape
            if seq_len > self.context_length:
                raise ValueError(
                    f"Longitud de secuencia ({seq_len}) mayor que context_length ({self.context_length})."
                )

            q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            if self.use_sdpa:
                drop = self.dropout_p if self.training else 0.0
                ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=True)
            else:
                scores = (q @ k.transpose(2, 3)) * (self.head_dim**-0.5)
                scores = scores.masked_fill(self.mask[:seq_len, :seq_len], -torch.inf)
                weights = torch.softmax(scores, dim=-1)
                weights = self.attn_dropout(weights)
                ctx = weights @ v

            ctx = ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
            return self.out_proj(ctx)

    return CausalMultiHeadAttention()
