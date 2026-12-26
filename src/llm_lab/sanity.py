"""Pruebas de cordura reutilizables para modelos, tokenizadores y checkpoints."""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

DEFAULT_CHAT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
)

DEFAULT_ROUNDTRIP_SAMPLES: tuple[str, ...] = (
    "El niño pingüino miró el camión: ¿qué pasa? ¡Qué bien!",
    "«Atención causal» y ñandú en castellano con tildes: áéíóúü ÁÉÍÓÚÜ.",
    "def calcular_media(numeros):\n    return sum(numeros) / len(numeros)\n",
    "hdfs dfs -ls /user/alumno && docker ps --format '{{.Names}}'",
)


def expected_initial_loss(vocab_size: int) -> float:
    """Pérdida de entropía cruzada teórica para una distribución uniforme 1/V."""
    if vocab_size < 2:
        raise ValueError("vocab_size debe ser al menos 2.")
    return math.log(vocab_size)


def check_loss_near_baseline(
    observed_loss: float,
    vocab_size: int,
    rel_tol: float = 0.25,
) -> tuple[bool, float]:
    """Comprueba si la pérdida inicial está dentro de la tolerancia respecto a ln(V)."""
    baseline = expected_initial_loss(vocab_size)
    if not math.isfinite(observed_loss):
        return False, baseline
    is_ok = abs(observed_loss - baseline) <= baseline * rel_tol
    return is_ok, baseline


def build_causal_mask(seq_len: int) -> list[list[bool]]:
    """Construye una matriz booleana donde True indica posición visible (j <= i)."""
    if seq_len < 1:
        raise ValueError("seq_len debe ser positivo.")
    return [[col <= row for col in range(seq_len)] for row in range(seq_len)]


def verify_causal_mask_matrix(mask: Sequence[Sequence[bool]]) -> None:
    """Verifica que una máscara causal permita pasado/presente y bloquee el futuro."""
    seq_len = len(mask)
    if seq_len == 0:
        raise ValueError("La máscara causal no puede estar vacía.")
    for row_idx, row in enumerate(mask):
        if len(row) != seq_len:
            raise ValueError("La máscara causal debe ser cuadrada.")
        for col_idx, allowed in enumerate(row):
            expected = col_idx <= row_idx
            if bool(allowed) != expected:
                raise AssertionError(
                    f"Fuga o bloqueo incorrecto en ({row_idx}, {col_idx}): "
                    f"esperado {expected}, obtenido {allowed}."
                )


def assert_tokenizer_roundtrip(
    encode_fn: Callable[[str], Sequence[int]],
    decode_fn: Callable[[Sequence[int]], str],
    samples: Sequence[str] | None = None,
) -> None:
    """Verifica que codificar y decodificar preserva acentos, ñ, saltos de línea y código."""
    for text in samples or DEFAULT_ROUNDTRIP_SAMPLES:
        token_ids = encode_fn(text)
        if not token_ids:
            raise AssertionError(f"El tokenizador devolvió una secuencia vacía para: {text!r}")
        reconstructed = decode_fn(token_ids)
        if reconstructed != text:
            raise AssertionError(
                f"El roundtrip falló.\nOriginal:     {text!r}\nReconstruido: {reconstructed!r}"
            )


def assert_special_tokens_reserved(
    reserved_tokens: Sequence[str],
    required: Sequence[str] = DEFAULT_CHAT_SPECIAL_TOKENS,
) -> None:
    """Comprueba que el vocabulario reserva los tokens especiales de SFT desde el inicio."""
    present = set(reserved_tokens)
    missing = [tok for tok in required if tok not in present]
    if missing:
        raise AssertionError(
            f"Faltan tokens especiales reservados para SFT: {missing}"
        )


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Esta comprobación requiere PyTorch instalado (ejecútala en el entorno de entrenamiento)."
        ) from exc
    return torch


def assert_no_future_leakage(
    model: Any,
    vocab_size: int,
    seq_len: int = 8,
    device: str = "cpu",
    atol: float = 1e-5,
) -> None:
    """Prueba 1: cambiar un token futuro no debe alterar los logits anteriores."""
    torch = _require_torch()
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (2, seq_len), device=device)
    x_perturbed = x.clone()
    cut = seq_len // 2
    x_perturbed[:, cut:] = (x_perturbed[:, cut:] + 1) % vocab_size

    with torch.no_grad():
        logits_a = model(x)
        logits_b = model(x_perturbed)

    max_diff = (logits_a[:, :cut, :] - logits_b[:, :cut, :]).abs().max().item()
    if max_diff > atol:
        raise AssertionError(
            f"Detectada fuga causal del futuro: diferencia máxima {max_diff:.2e} > {atol:.2e}."
        )


def assert_initial_loss_near_random(
    model: Any,
    vocab_size: int,
    seq_len: int = 16,
    batch_size: int = 4,
    rel_tol: float = 0.25,
    device: str = "cpu",
) -> float:
    """Prueba 2: la pérdida inicial con pesos aleatorios debe acercarse a ln(V)."""
    torch = _require_torch()
    import torch.nn.functional as F  # type: ignore[import-not-found]

    model.eval()
    torch.manual_seed(0)
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    with torch.no_grad():
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1)).item()

    ok, baseline = check_loss_near_baseline(loss, vocab_size, rel_tol=rel_tol)
    if not ok:
        raise AssertionError(
            f"Pérdida inicial {loss:.4f} fuera del rango esperado alrededor de "
            f"ln({vocab_size})={baseline:.4f} (tolerancia relativa {rel_tol:.0%})."
        )
    return loss


def assert_overfits_single_batch(
    model: Any,
    vocab_size: int,
    steps: int = 80,
    seq_len: int = 16,
    batch_size: int = 2,
    lr: float = 3e-3,
    max_final_loss: float = 0.2,
    device: str = "cpu",
) -> tuple[float, float]:
    """Prueba 3: el modelo debe poder memorizar un único lote pequeño."""
    torch = _require_torch()
    import torch.nn.functional as F  # type: ignore[import-not-found]

    model.train()
    torch.manual_seed(0)
    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    first_loss = 0.0
    last_loss = 0.0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
        if not torch.isfinite(loss):
            raise AssertionError(f"Pérdida no finita en el paso {step}: {loss.item()}")
        if step == 0:
            first_loss = loss.item()
        loss.backward()
        optimizer.step()
        last_loss = loss.item()

    if last_loss > max_final_loss:
        raise AssertionError(
            f"El modelo no memorizó un solo lote: pérdida inicial {first_loss:.4f}, "
            f"final {last_loss:.4f} (límite {max_final_loss:.4f})."
        )
    return first_loss, last_loss


def assert_checkpoint_resume_parity(
    model_factory: Callable[[], Any],
    optimizer_factory: Callable[[Any], Any],
    batches: Sequence[tuple[Any, Any]],
    checkpoint_path: str | Path,
    split_step: int = 2,
    atol: float = 1e-6,
) -> None:
    """Prueba 5: guardar y reanudar debe preservar pesos, optimizador, RNG (CPU/CUDA) y posición en datos.

    Recibe una secuencia de lotes distintos (uno por paso) y verifica que pausar en
    ``split_step`` guardando ``model``, ``optimizer``, ``data_index``, ``py_rng_state``,
    ``torch_rng_state`` y (si hay CUDA) ``cuda_rng_state_all`` produce exactamente la misma
    pérdida y los mismos parámetros que una ejecución continua. En el entrenamiento real sobre
    shards o DataLoader, guarda además el identificador de shard/offset del lector de datos.
    """
    torch = _require_torch()
    import torch.nn.functional as F  # type: ignore[import-not-found]

    total_steps = len(batches)
    if not (0 < split_step < total_steps):
        raise ValueError("split_step debe estar entre 1 y len(batches) - 1.")

    use_cuda = bool(torch.cuda.is_available())

    def seed_all(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)

    def train_step(model: Any, optimizer: Any, batch: tuple[Any, Any]) -> float:
        inputs, targets = batch
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        return loss.item()

    # Ejecución continua de referencia recorriendo los lotes en orden
    seed_all(123)
    ref_model = model_factory()
    ref_opt = optimizer_factory(ref_model)
    ref_loss = 0.0
    for step_idx in range(total_steps):
        ref_loss = train_step(ref_model, ref_opt, batches[step_idx])

    # Ejecución con pausa, guardado completo de estado y reanudación desde data_index
    seed_all(123)
    res_model = model_factory()
    res_opt = optimizer_factory(res_model)
    for step_idx in range(split_step):
        train_step(res_model, res_opt, batches[step_idx])

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload: dict[str, Any] = {
        "step": split_step,
        "data_index": split_step,
        "model": res_model.state_dict(),
        "optimizer": res_opt.state_dict(),
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if use_cuda else None,
    }
    torch.save(checkpoint_payload, ckpt_file)

    # Perturbamos los RNG antes de recargar para asegurar que el checkpoint los restaura
    seed_all(999)
    reloaded_model = model_factory()
    reloaded_opt = optimizer_factory(reloaded_model)
    payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    reloaded_model.load_state_dict(payload["model"])
    reloaded_opt.load_state_dict(payload["optimizer"])
    random.setstate(payload["py_rng_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    if use_cuda and payload.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])

    start_index = payload["data_index"]
    if start_index != split_step:
        raise AssertionError(
            f"Posición de datos restaurada incorrecta: esperado {split_step}, obtenido {start_index}."
        )

    resumed_loss = 0.0
    for step_idx in range(start_index, total_steps):
        resumed_loss = train_step(reloaded_model, reloaded_opt, batches[step_idx])

    if abs(ref_loss - resumed_loss) > atol:
        raise AssertionError(
            f"La pérdida tras reanudar difiere: continua={ref_loss:.6f}, "
            f"reanudada={resumed_loss:.6f}."
        )
    for (name, p_ref), (_, p_res) in zip(
        ref_model.named_parameters(), reloaded_model.named_parameters()
    ):
        diff = (p_ref.detach() - p_res.detach()).abs().max().item()
        if diff > atol:
            raise AssertionError(
                f"El parámetro '{name}' difiere tras reanudar checkpoint: {diff:.2e} > {atol:.2e}."
            )
