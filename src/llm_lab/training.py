"""Bucle de entrenamiento, checkpoints reanudables, presupuesto y utilidades de perfilado."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

from llm_lab.attention import softmax_row


def estimate_training_hours(target_tokens: int, tokens_per_sec: float) -> float:
    """Estima la duración en horas: horas = tokens_objetivo / tokens_por_segundo / 3600."""
    if not isinstance(target_tokens, int) or isinstance(target_tokens, bool) or target_tokens <= 0:
        raise ValueError("target_tokens debe ser un entero positivo.")
    if not isinstance(tokens_per_sec, (int, float)) or isinstance(tokens_per_sec, bool) or tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec debe ser un número positivo.")
    return target_tokens / float(tokens_per_sec) / 3600.0


def effective_batch_tokens(
    micro_batch_size: int,
    context_length: int,
    grad_accum_steps: int = 1,
) -> int:
    """Calcula cuántos tokens procesa cada paso de optimizador con acumulación de gradientes."""
    for name, val in (
        ("micro_batch_size", micro_batch_size),
        ("context_length", context_length),
        ("grad_accum_steps", grad_accum_steps),
    ):
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"{name} debe ser un entero positivo.")
    return micro_batch_size * context_length * grad_accum_steps


class TinyBigramNeuralLM:
    """Modelo neuronal mínimo de 1 capa (tabla de logits V x V) en Python puro.

    Sirve para practicar el bucle completo de entrenamiento en CPU sin PyTorch:
    pérdida inicial exacta en ln(V), descenso de gradiente analítico (probs - one_hot),
    sobreajuste en un lote y guardado/reanudación exacta de checkpoints.
    """

    def __init__(self, vocab_size: int, seed: int = 42) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size debe ser al menos 2.")
        self.vocab_size = vocab_size
        rng = random.Random(seed)
        # Inicialización pequeña alrededor de 0 -> distribución inicial ~1/V -> pérdida ~ln(V)
        self.logits = [
            [rng.uniform(-0.02, 0.02) for _ in range(vocab_size)]
            for _ in range(vocab_size)
        ]

    def loss_and_step(self, pairs: Sequence[tuple[int, int]], lr: float) -> float:
        """Calcula pérdida media de entropía cruzada y actualiza los logits con gradiente exacto."""
        if not pairs:
            raise ValueError("El lote de pares no puede estar vacío.")
        n = len(pairs)
        grads = [[0.0] * self.vocab_size for _ in range(self.vocab_size)]
        total_loss = 0.0

        for src, dst in pairs:
            probs = softmax_row(self.logits[src])
            total_loss += -math.log(max(probs[dst], 1e-12))
            # Gradiente exacto de cross-entropy + softmax: dL/dz_j = (p_j - 1_{j==dst}) / n
            for j in range(self.vocab_size):
                target = 1.0 if j == dst else 0.0
                grads[src][j] += (probs[j] - target) / n

        for i in range(self.vocab_size):
            for j in range(self.vocab_size):
                self.logits[i][j] -= lr * grads[i][j]

        return total_loss / n

    def state_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "logits": [list(row) for row in self.logits],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.vocab_size = int(state["vocab_size"])
        self.logits = [list(row) for row in state["logits"]]


def train_pure_python_with_resume(
    batches: Sequence[Sequence[tuple[int, int]]],
    vocab_size: int,
    lr: float = 1.5,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    stop_after_step: int | None = None,
) -> dict[str, Any]:
    """Entrena TinyBigramNeuralLM con soporte real de guardado y reanudación por data_index."""
    model = TinyBigramNeuralLM(vocab_size=vocab_size, seed=seed)
    start_step = 0
    history: list[float] = []

    if resume_from is not None:
        payload = json.loads(Path(resume_from).read_text(encoding="utf-8"))
        model.load_state_dict(payload["model"])
        start_step = int(payload["data_index"])
        history = list(payload["history"])

    end_step = len(batches) if stop_after_step is None else min(stop_after_step, len(batches))
    for step_idx in range(start_step, end_step):
        loss = model.loss_and_step(batches[step_idx], lr=lr)
        if not math.isfinite(loss):
            raise RuntimeError(f"Pérdida no finita detectada en el paso {step_idx}: {loss}")
        history.append(loss)

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(
            json.dumps(
                {
                    "step": end_step,
                    "data_index": end_step,
                    "vocab_size": vocab_size,
                    "lr": lr,
                    "seed": seed,
                    "history": history,
                    "model": model.state_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "steps_completed": end_step,
        "initial_loss": history[0] if history else None,
        "final_loss": history[-1] if history else None,
        "history": history,
        "model": model,
    }


def save_torch_checkpoint(
    path: str | Path,
    model: Any,
    optimizer: Any,
    step: int,
    data_index: int,
    config_dict: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Guarda un checkpoint PyTorch completo: modelo, optimizador, posición de datos, RNG y config."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("save_torch_checkpoint requiere PyTorch instalado.") from exc

    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "step": step,
        "data_index": data_index,
        "config": config_dict,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "extra": extra or {},
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_torch_checkpoint(
    path: str | Path,
    model: Any,
    optimizer: Any | None = None,
    map_location: str = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Carga un checkpoint PyTorch y restaura pesos, optimizador y estados RNG."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("load_torch_checkpoint requiere PyTorch instalado.") from exc

    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        if payload.get("py_rng_state") is not None:
            random.setstate(payload["py_rng_state"])
        if payload.get("torch_rng_state") is not None:
            torch.set_rng_state(payload["torch_rng_state"])
        if torch.cuda.is_available() and payload.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
    return payload


def run_torch_smoke_train(
    model: Any,
    batches: Sequence[tuple[Any, Any]],
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    grad_accum_steps: int = 1,
    grad_clip: float = 1.0,
    use_bf16: bool = False,
    use_fused_adamw: bool = False,
    use_compile: bool = False,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ejecuta una prueba corta de entrenamiento (10-100 pasos) midiendo pérdida, tok/s y memoria."""
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("run_torch_smoke_train requiere PyTorch instalado.") from exc

    if not batches:
        raise ValueError("batches no puede estar vacío.")

    model = model.to(device)
    if use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    opt_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if use_fused_adamw and is_cuda:
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    autocast_enabled = bool(use_bf16 and is_cuda and torch.cuda.is_bf16_supported())
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    tokens_seen = 0
    optimizer_steps = 0
    t0 = time.perf_counter()

    for idx, (x, y) in enumerate(batches, start=1):
        x = x.to(device)
        y = y.to(device)
        tokens_seen += int(x.numel())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        if not torch.isfinite(loss):
            raise RuntimeError(f"Pérdida no finita (NaN/Inf) en micro-paso {idx}: {loss.item()}")

        losses.append(loss.item())
        (loss / grad_accum_steps).backward()

        if idx % grad_accum_steps == 0 or idx == len(batches):
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

    if is_cuda:
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    tokens_per_sec = tokens_seen / elapsed
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if is_cuda else None
    )

    if checkpoint_path is not None:
        cfg_obj = getattr(getattr(model, "_orig_mod", model), "cfg", None)
        cfg_dict = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else {}
        save_torch_checkpoint(
            path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            step=optimizer_steps,
            data_index=len(batches),
            config_dict=cfg_dict,
            extra={"tokens_seen": tokens_seen, "tokens_per_sec": tokens_per_sec},
        )

    return {
        "micro_steps": len(batches),
        "optimizer_steps": optimizer_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "peak_cuda_memory_mb": peak_mem_mb,
        "bf16_active": autocast_enabled,
    }
