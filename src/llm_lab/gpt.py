"""Bloque Transformer y modelo GPT mínimo (referencia CPU + implementación PyTorch)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

from llm_lab.attention import (
    build_torch_multihead_attention,
    causal_self_attention_step,
    count_attention_params,
    matmul_2d,
)


@dataclass(frozen=True)
class GPTConfig:
    """Configuración mínima de un Transformer causal estilo GPT-2."""

    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    dropout: float = 0.0
    qkv_bias: bool = False
    tie_weights: bool = True
    use_sdpa: bool = True

    def __post_init__(self) -> None:
        for field_name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads"):
            val = getattr(self, field_name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{field_name} debe ser un entero positivo (recibido: {val!r}).")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) debe ser divisible por n_heads ({self.n_heads})."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout debe estar en [0.0, 1.0) (recibido: {self.dropout}).")

    @classmethod
    def from_yaml_config(cls, cfg: dict[str, Any]) -> GPTConfig:
        model = cfg["model"]
        training = cfg.get("training", {})
        return cls(
            vocab_size=model["vocab_size"],
            context_length=model["context_length"],
            d_model=model["d_model"],
            n_layers=model["n_layers"],
            n_heads=model["n_heads"],
            dropout=float(model.get("dropout", 0.0)),
            qkv_bias=bool(model.get("qkv_bias", False)),
            tie_weights=bool(model.get("tie_weights", True)),
            use_sdpa=bool(training.get("use_sdpa", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def layer_norm_1d(
    vec: Sequence[float],
    scale: Sequence[float] | None = None,
    shift: Sequence[float] | None = None,
    eps: float = 1e-5,
) -> list[float]:
    """Normalización de capa sobre un vector: media 0, varianza 1, con scale y shift."""
    if not vec:
        raise ValueError("El vector de entrada no puede estar vacío.")
    n = len(vec)
    mean = sum(vec) / n
    var = sum((x - mean) ** 2 for x in vec) / n
    inv_std = 1.0 / math.sqrt(var + eps)
    normed = [(x - mean) * inv_std for x in vec]
    if scale is not None:
        normed = [v * g for v, g in zip(normed, scale)]
    if shift is not None:
        normed = [v + b for v, b in zip(normed, shift)]
    return normed


def gelu_scalar(x: float) -> float:
    """Aproximación tanh estándar de GELU usada en GPT-2 (Raschka 4.3)."""
    return 0.5 * x * (
        1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3)))
    )


def count_gpt_parameters(cfg: GPTConfig) -> dict[str, int]:
    """Desglose exacto del número de parámetros entrenables de MiniGPT."""
    d = cfg.d_model
    tok_emb = cfg.vocab_size * d
    pos_emb = cfg.context_length * d

    # Atención: W_q, W_k, W_v, W_o
    block_attn = count_attention_params(d, qkv_bias=cfg.qkv_bias)
    # Feed-Forward (MLP): d -> 4d -> d con sesgos
    block_mlp = (d * (4 * d) + 4 * d) + ((4 * d) * d + d)
    # Dos LayerNorm por bloque (scale + shift = 2*d cada una)
    block_ln = 2 * (2 * d)
    per_block = block_attn + block_mlp + block_ln
    all_blocks = cfg.n_layers * per_block

    final_norm = 2 * d
    out_head_untied = cfg.vocab_size * d
    out_head = 0 if cfg.tie_weights else out_head_untied

    total = tok_emb + pos_emb + all_blocks + final_norm + out_head
    total_without_tying = tok_emb + pos_emb + all_blocks + final_norm + out_head_untied
    return {
        "tok_emb": tok_emb,
        "pos_emb": pos_emb,
        "per_block_attention": block_attn,
        "per_block_mlp": block_mlp,
        "per_block_layernorm": block_ln,
        "per_block_total": per_block,
        "all_blocks": all_blocks,
        "final_norm": final_norm,
        "out_head": out_head,
        "total": total,
        "total_without_tying": total_without_tying,
    }


def pure_python_transformer_block(
    x: Sequence[Sequence[float]],
    w_q: Sequence[Sequence[float]],
    w_k: Sequence[Sequence[float]],
    w_v: Sequence[Sequence[float]],
    w_o: Sequence[Sequence[float]],
    w_fc1: Sequence[Sequence[float]],
    w_fc2: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Un bloque Transformer Pre-Norm completo en Python puro: LN -> Attn -> +x -> LN -> MLP(GELU) -> +x."""
    # Subcapa 1: Pre-LayerNorm + atención causal + proyección salida + conexión residual
    normed_1 = [layer_norm_1d(row) for row in x]
    attn_ctx, _ = causal_self_attention_step(normed_1, w_q, w_k, w_v, causal=True)
    attn_out = matmul_2d(attn_ctx, w_o)
    h = [[orig + delta for orig, delta in zip(r_x, r_a)] for r_x, r_a in zip(x, attn_out)]

    # Subcapa 2: Pre-LayerNorm + MLP (expansión 4x con GELU) + conexión residual
    normed_2 = [layer_norm_1d(row) for row in h]
    hidden = matmul_2d(normed_2, w_fc1)
    activated = [[gelu_scalar(val) for val in row] for row in hidden]
    mlp_out = matmul_2d(activated, w_fc2)
    out = [[orig + delta for orig, delta in zip(r_h, r_m)] for r_h, r_m in zip(h, mlp_out)]
    return out


def build_torch_gpt(cfg: GPTConfig) -> Any:
    """Construye un modelo MiniGPT completo en PyTorch (mapeable 1:1 a GPT-2)."""
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("build_torch_gpt requiere PyTorch instalado.") from exc

    class FeedForward(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_model, 4 * d_model)
            self.act = nn.GELU(approximate="tanh")
            self.fc2 = nn.Linear(4 * d_model, d_model)

        def forward(self, x: Any) -> Any:
            return self.fc2(self.act(self.fc1(x)))

    class TransformerBlock(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.attn = build_torch_multihead_attention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                context_length=cfg.context_length,
                dropout=cfg.dropout,
                qkv_bias=cfg.qkv_bias,
                use_sdpa=cfg.use_sdpa,
            )
            self.norm2 = nn.LayerNorm(cfg.d_model)
            self.ffn = FeedForward(cfg.d_model)
            self.drop_resid = nn.Dropout(cfg.dropout)

        def forward(self, x: Any) -> Any:
            x = x + self.drop_resid(self.attn(self.norm1(x)))
            x = x + self.drop_resid(self.ffn(self.norm2(x)))
            return x

    class MiniGPT(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
            self.drop_emb = nn.Dropout(cfg.dropout)
            self.blocks = nn.ModuleList([TransformerBlock() for _ in range(cfg.n_layers)])
            self.final_norm = nn.LayerNorm(cfg.d_model)
            self.out_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            self.apply(self._init_weights)
            # Escalado GPT-2 en proyecciones residuales para estabilidad en profundidad
            resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
            for block in self.blocks:
                nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=resid_std)
                nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=resid_std)

            if cfg.tie_weights:
                self.out_head.weight = self.tok_emb.weight

        @staticmethod
        def _init_weights(module: Any) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(self, idx: Any) -> Any:
            _, seq_len = idx.shape
            if seq_len > self.cfg.context_length:
                raise ValueError(
                    f"La secuencia ({seq_len}) supera context_length ({self.cfg.context_length})."
                )
            positions = torch.arange(seq_len, device=idx.device)
            x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(positions))
            for block in self.blocks:
                x = block(x)
            x = self.final_norm(x)
            return self.out_head(x)

        @torch.no_grad()
        def generate(
            self,
            idx: Any,
            max_new_tokens: int,
            temperature: float = 1.0,
            top_k: int | None = None,
        ) -> Any:
            self.eval()
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.context_length :]
                logits = self(idx_cond)[:, -1, :]
                if temperature <= 0.0:
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        top_vals, _ = torch.topk(logits, k)
                        logits = logits.masked_fill(logits < top_vals[:, [-1]], -torch.inf)
                    probs = F.softmax(logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_tok), dim=1)
            return idx

    return MiniGPT()
