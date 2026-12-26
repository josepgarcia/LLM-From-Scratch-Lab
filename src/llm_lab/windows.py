"""Tokenización didáctica y construcción de ventanas deslizantes (entrada y objetivo)."""

from __future__ import annotations

import re
from typing import Any, Sequence

_SPLIT_PATTERN = re.compile(r'([,.:;?_!"()\'¿¡«»]|--|\s)')
_SPACE_BEFORE_PUNCT = re.compile(r'\s+([,.:;?!"()\'])')
_SPACE_AFTER_OPEN = re.compile(r'([¿¡«(])\s+')


def _check_positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} debe ser un entero positivo (recibido: {value!r}).")
    return value


class SimpleTokenizer:
    """Tokenizador didáctico por palabras y puntuación con soporte para <|unk|> y <|eos|>."""

    def __init__(
        self,
        vocab: dict[str, int],
        unk_token: str = "<|unk|>",
    ) -> None:
        if unk_token not in vocab:
            raise ValueError(f"El vocabulario debe contener el token desconocido '{unk_token}'.")
        self.str_to_int = dict(vocab)
        self.int_to_str = {idx: tok for tok, idx in self.str_to_int.items()}
        self.unk_token = unk_token
        self.unk_id = self.str_to_int[unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self.str_to_int)

    @staticmethod
    def split_text(text: str) -> list[str]:
        return [part.strip() for part in _SPLIT_PATTERN.split(text) if part.strip()]

    @classmethod
    def from_text(
        cls,
        text: str,
        special_tokens: Sequence[str] = ("<|unk|>", "<|eos|>"),
    ) -> SimpleTokenizer:
        tokens = sorted(set(cls.split_text(text)))
        ordered = list(tokens)
        for sp in special_tokens:
            if sp not in ordered:
                ordered.append(sp)
        vocab = {tok: idx for idx, tok in enumerate(ordered)}
        return cls(vocab=vocab)

    def encode(self, text: str) -> list[int]:
        return [self.str_to_int.get(tok, self.unk_id) for tok in self.split_text(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        joined = " ".join(self.int_to_str[idx] for idx in token_ids)
        joined = _SPACE_BEFORE_PUNCT.sub(r"\1", joined)
        joined = _SPACE_AFTER_OPEN.sub(r"\1", joined)
        return joined


class ByteTokenizer:
    """Tokenizador UTF-8 a nivel de byte: sin palabras desconocidas y con roundtrip exacto."""

    def __init__(self, special_tokens: Sequence[str] = ()) -> None:
        self.special_to_id = {tok: 256 + idx for idx, tok in enumerate(special_tokens)}
        self.id_to_special = {idx: tok for tok, idx in self.special_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.special_to_id)

    def encode(self, text: str) -> list[int]:
        if not self.special_to_id:
            return list(text.encode("utf-8"))

        pattern = re.compile(
            "(" + "|".join(re.escape(tok) for tok in self.special_to_id) + ")"
        )
        ids: list[int] = []
        for chunk in pattern.split(text):
            if not chunk:
                continue
            if chunk in self.special_to_id:
                ids.append(self.special_to_id[chunk])
            else:
                ids.extend(chunk.encode("utf-8"))
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        parts: list[str] = []
        byte_buf = bytearray()
        for idx in token_ids:
            if idx in self.id_to_special:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8"))
                    byte_buf.clear()
                parts.append(self.id_to_special[idx])
            elif 0 <= idx <= 255:
                byte_buf.append(idx)
            else:
                raise ValueError(f"ID de token fuera de rango: {idx}")
        if byte_buf:
            parts.append(byte_buf.decode("utf-8"))
        return "".join(parts)


def create_sliding_windows(
    token_ids: Sequence[int],
    context_length: int,
    stride: int | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Genera pares (entrada, objetivo) desplazados en 1 token para entrenamiento causal."""
    ctx = _check_positive_int("context_length", context_length)
    step = ctx if stride is None else _check_positive_int("stride", stride)

    if len(token_ids) <= ctx:
        return []

    windows: list[tuple[list[int], list[int]]] = []
    for start in range(0, len(token_ids) - ctx, step):
        x = list(token_ids[start : start + ctx])
        y = list(token_ids[start + 1 : start + ctx + 1])
        windows.append((x, y))
    return windows


def describe_causal_targets(
    x: Sequence[int],
    y: Sequence[int],
) -> list[tuple[list[int], int]]:
    """Despliega una ventana (x, y) en sus T predicciones causales paso a paso."""
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("x e y deben tener la misma longitud positiva.")
    return [(list(x[: pos + 1]), y[pos]) for pos in range(len(x))]


def build_torch_window_dataset(
    token_ids: Sequence[int],
    context_length: int,
    stride: int | None = None,
) -> Any:
    """Envuelve las ventanas deslizantes en un torch.utils.data.Dataset (requiere PyTorch)."""
    try:
        import torch  # type: ignore[import-not-found]
        from torch.utils.data import Dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "build_torch_window_dataset requiere PyTorch instalado."
        ) from exc

    pairs = create_sliding_windows(token_ids, context_length=context_length, stride=stride)

    class WindowDataset(Dataset):  # type: ignore[misc]
        def __init__(self, windows: list[tuple[list[int], list[int]]]) -> None:
            self._inputs = [torch.tensor(x, dtype=torch.long) for x, _ in windows]
            self._targets = [torch.tensor(y, dtype=torch.long) for _, y in windows]

        def __len__(self) -> int:
            return len(self._inputs)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            return self._inputs[idx], self._targets[idx]

    return WindowDataset(pairs)
