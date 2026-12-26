"""Carga y validación de configuraciones de experimentos (`cpu-demo` y `spark`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_lab.sanity import DEFAULT_CHAT_SPECIAL_TOKENS

ALLOWED_PROFILES = {"cpu-demo", "spark"}
ALLOWED_ARCHITECTURES = {"gpt2", "llama"}
REQUIRED_SECTIONS = (
    "experiment",
    "profile",
    "model",
    "tokenizer",
    "training",
    "sft",
    "export",
)


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value in ("null", "Null", "NULL", "~", ""):
        return None
    if value in ("true", "True", "TRUE"):
        return True
    if value in ("false", "False", "FALSE"):
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return int(value.replace("_", ""))
    except ValueError:
        pass
    try:
        return float(value.replace("_", ""))
    except ValueError:
        return value


def _parse_simple_yaml(text: str) -> Any:
    """Subconjunto mínimo de YAML para entornos CPU sin PyYAML instalado."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)

    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    def parse_block(index: int, base_indent: int) -> tuple[Any, int]:
        if index >= len(lines):
            return {}, index
        is_list = lines[index][1].startswith("- ")
        if is_list:
            items: list[Any] = []
            while index < len(lines):
                indent, content = lines[index]
                if indent < base_indent or not content.startswith("- "):
                    break
                if indent > base_indent:
                    raise ValueError(f"Indentación inesperada en lista: {content}")
                item_text = content[2:].strip()
                if not item_text:
                    nested, index = parse_block(index + 1, base_indent + 2)
                    items.append(nested)
                else:
                    items.append(_parse_scalar(item_text))
                    index += 1
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(lines):
            indent, content = lines[index]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise ValueError(f"Indentación inesperada en clave: {content}")
            if ":" not in content:
                raise ValueError(f"Línea YAML no válida: {content}")
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if rest:
                mapping[key] = _parse_scalar(rest)
                index += 1
            else:
                if index + 1 < len(lines) and lines[index + 1][0] > indent:
                    nested, index = parse_block(index + 1, lines[index + 1][0])
                    mapping[key] = nested
                else:
                    mapping[key] = {}
                    index += 1
        return mapping, index

    parsed, _ = parse_block(0, lines[0][0])
    return parsed


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Carga un archivo YAML usando PyYAML si está disponible o el parser integrado."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
    except ImportError:
        data = _parse_simple_yaml(text)

    if not isinstance(data, dict):
        raise ValueError(f"La configuración en {path} debe ser un mapeo clave-valor.")
    return data


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_experiment_config(cfg: dict[str, Any]) -> list[str]:
    """Devuelve una lista de errores de validación; vacía si la configuración es válida."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return ["La configuración raíz debe ser un mapeo clave-valor."]

    for section in REQUIRED_SECTIONS:
        if section not in cfg:
            errors.append(f"Falta la sección obligatoria '{section}'.")
    if errors:
        return errors

    experiment = cfg["experiment"]
    if not isinstance(experiment, str) or not experiment.strip():
        errors.append("experiment debe ser una cadena de texto no vacía.")

    profile = cfg["profile"]
    if not isinstance(profile, str) or profile not in ALLOWED_PROFILES:
        errors.append(
            f"Perfil '{profile}' no válido. Usa uno de: {sorted(ALLOWED_PROFILES)}."
        )

    dict_sections = ("model", "tokenizer", "training", "sft", "export")
    for name in dict_sections:
        if not isinstance(cfg[name], dict):
            errors.append(f"La sección '{name}' debe ser un mapeo clave-valor.")
    if errors:
        return errors

    model = cfg["model"]
    arch = model.get("architecture")
    if not isinstance(arch, str) or arch not in ALLOWED_ARCHITECTURES:
        errors.append(
            f"Arquitectura '{arch}' no estándar para exportación 1:1. "
            f"Usa una de: {sorted(ALLOWED_ARCHITECTURES)}."
        )

    vocab_size = model.get("vocab_size")
    context_length = model.get("context_length")
    if not _is_strict_int(vocab_size) or vocab_size <= 0:
        errors.append("model.vocab_size debe ser un entero positivo.")
    if not _is_strict_int(context_length) or context_length <= 0:
        errors.append("model.context_length debe ser un entero positivo.")

    tokenizer = cfg["tokenizer"]
    tok_vocab_size = tokenizer.get("vocab_size")
    if not _is_strict_int(tok_vocab_size) or tok_vocab_size != vocab_size:
        errors.append(
            "tokenizer.vocab_size debe ser un entero igual a model.vocab_size."
        )

    training = cfg["training"]
    target_tokens = training.get("target_tokens")
    if not _is_strict_int(target_tokens) or target_tokens <= 0:
        errors.append("training.target_tokens debe ser un entero positivo.")

    if "data_mix_tokens" in cfg:
        mix = cfg["data_mix_tokens"]
        if not isinstance(mix, dict) or not mix:
            errors.append("data_mix_tokens debe ser un mapeo no vacío.")
        else:
            invalid_weights = [
                k for k, v in mix.items() if not _is_strict_number(v) or v <= 0
            ]
            if invalid_weights:
                errors.append(
                    f"data_mix_tokens contiene pesos no numéricos o no positivos: {invalid_weights}"
                )
            elif abs(sum(mix.values()) - 1.0) > 1e-6:
                errors.append("Los pesos de data_mix_tokens deben sumar 1.0.")

    sft = cfg["sft"]
    sft_enabled = sft.get("enabled")
    if not isinstance(sft_enabled, bool):
        errors.append("sft.enabled debe ser un booleano (true/false).")
    elif sft_enabled:
        raw_special = tokenizer.get("special_tokens")
        if not isinstance(raw_special, list) or not all(
            isinstance(t, str) for t in raw_special
        ):
            errors.append(
                "tokenizer.special_tokens debe ser una lista de cadenas de texto."
            )
        else:
            special_tokens = set(raw_special)
            missing = [
                tok for tok in DEFAULT_CHAT_SPECIAL_TOKENS if tok not in special_tokens
            ]
            if missing:
                errors.append(
                    "Los modelos con SFT deben reservar tokens especiales de chat desde el "
                    f"preentrenamiento. Faltan: {missing}"
                )
        if sft.get("loss_masking") is not True:
            errors.append(
                "sft.loss_masking debe estar activado (true) cuando sft.enabled=true."
            )
        ignore_index = sft.get("ignore_index")
        if not _is_strict_int(ignore_index) or ignore_index != -100:
            errors.append(
                "sft.ignore_index debe ser -100 para enmascarar los turnos de usuario."
            )

    export = cfg["export"]
    if export.get("native_runtime_first") is not True:
        errors.append("export.native_runtime_first debe ser true.")

    return errors
