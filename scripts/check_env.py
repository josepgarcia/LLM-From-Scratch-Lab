#!/usr/bin/env python3
"""Comprobación reproducible del entorno local o DGX Spark."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any


def _get_total_ram_gb() -> float | None:
    system = platform.system()
    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            return round(int(out) / (1024**3), 2)
        except Exception:
            return None
    return None


def _check_nvidia_smi() -> dict[str, Any]:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return {"available": False, "reason": "nvidia-smi no encontrado en PATH"}

    query = "name,driver_version,temperature.gpu,memory.total,memory.used,memory.free"
    try:
        out = subprocess.check_output(
            [binary, f"--query-gpu={query}", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
    except Exception as exc:
        return {"available": False, "reason": f"Error ejecutando nvidia-smi: {exc}"}

    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "temperature_c": parts[2],
                    "memory_total": parts[3],
                    "memory_used": parts[4],
                    "memory_free": parts[5],
                }
            )
    return {"available": True, "gpus": gpus}


def _check_pytorch() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False}

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    info: dict[str, Any] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None),
        "mps_available": mps_ok,
        "sdpa_available": hasattr(F, "scaled_dot_product_attention"),
        "torch_compile_available": hasattr(torch, "compile"),
    }
    if cuda_ok:
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    else:
        info["bf16_supported"] = False
    return info


def evaluate_pending_spark_checks(
    system: dict[str, Any],
    disk: dict[str, Any],
    nvidia: dict[str, Any],
    pytorch: dict[str, Any],
) -> list[str]:
    """Devuelve las comprobaciones pendientes antes de considerar listo el DGX Spark."""
    pending: list[str] = []
    if str(system.get("machine", "")).lower() != "aarch64":
        pending.append("Validar arquitectura aarch64 en DGX Spark (GB10).")
    if not disk.get("meets_min_free_gb"):
        pending.append(
            f"Liberar espacio en disco (libre {disk.get('free_gb', 0):.2f} GB < "
            f"mínimo {disk.get('min_free_gb', 0):.0f} GB)."
        )
    if not nvidia.get("available") or not nvidia.get("gpus"):
        pending.append(
            "Comprobar GPU, temperatura y memoria unificada con nvidia-smi "
            "(se requiere al menos una GPU detectada)."
        )
    if not pytorch.get("installed"):
        pending.append("Instalar o entrar al contenedor NGC con PyTorch compatible con GB10.")
    elif not pytorch.get("cuda_available"):
        pending.append("Verificar disponibilidad de CUDA desde PyTorch.")
    else:
        if not pytorch.get("bf16_supported"):
            pending.append("Verificar soporte BF16 en PyTorch/CUDA sobre GB10.")
        if not pytorch.get("sdpa_available"):
            pending.append(
                "Verificar disponibilidad de scaled_dot_product_attention (SDPA) en PyTorch."
            )
    return pending


def collect_report(workspace: Path, min_free_gb: float) -> dict[str, Any]:
    disk_usage = shutil.disk_usage(workspace)
    free_gb = round(disk_usage.free / (1024**3), 2)
    total_gb = round(disk_usage.total / (1024**3), 2)

    system = {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": _get_total_ram_gb(),
    }
    disk = {
        "path": str(workspace),
        "free_gb": free_gb,
        "total_gb": total_gb,
        "meets_min_free_gb": free_gb >= min_free_gb,
        "min_free_gb": min_free_gb,
    }
    packages = {
        name: bool(importlib.util.find_spec(name))
        for name in ("yaml", "pytest", "numpy", "tokenizers")
    }

    nvidia = _check_nvidia_smi()
    pytorch = _check_pytorch()
    pending_spark = evaluate_pending_spark_checks(system, disk, nvidia, pytorch)

    return {
        "system": system,
        "disk": disk,
        "packages": packages,
        "nvidia_smi": nvidia,
        "pytorch": pytorch,
        "pending_dgx_spark_checks": pending_spark,
    }


def _print_human(report: dict[str, Any]) -> None:
    sys_info = report["system"]
    disk = report["disk"]
    pt = report["pytorch"]
    nv = report["nvidia_smi"]

    print("=== Diagnóstico de entorno — LLM Scratch Lab ===")
    print(
        f"Sistema:   {sys_info['os']} {sys_info['release']} ({sys_info['machine']}) | "
        f"Python {sys_info['python']} | CPUs: {sys_info['cpu_count']}"
    )
    if sys_info["ram_total_gb"] is not None:
        print(f"Memoria:   {sys_info['ram_total_gb']:.2f} GB RAM total")
    status_disk = "OK" if disk["meets_min_free_gb"] else "BAJO"
    print(
        f"Disco:     {disk['free_gb']:.2f} GB libres de {disk['total_gb']:.2f} GB "
        f"(mínimo {disk['min_free_gb']:.0f} GB -> {status_disk})"
    )
    print(f"Paquetes:  {report['packages']}")

    if nv["available"] and nv.get("gpus"):
        for idx, gpu in enumerate(nv["gpus"]):
            print(
                f"GPU {idx}:     {gpu['name']} | driver {gpu['driver_version']} | "
                f"temp {gpu['temperature_c']} C | mem {gpu['memory_used']}/{gpu['memory_total']}"
            )
    else:
        reason = nv.get("reason", "nvidia-smi no devolvió ninguna GPU")
        print(f"GPU:       no detectada ({reason})")

    if pt["installed"]:
        print(
            f"PyTorch:   {pt['version']} | CUDA={pt['cuda_available']} "
            f"(v{pt['cuda_version']}) | BF16={pt['bf16_supported']} | "
            f"SDPA={pt['sdpa_available']} | compile={pt['torch_compile_available']} | "
            f"MPS={pt['mps_available']}"
        )
    else:
        print("PyTorch:   no instalado en este entorno")

    if report["pending_dgx_spark_checks"]:
        print("\nValidaciones pendientes para DGX Spark:")
        for item in report["pending_dgx_spark_checks"]:
            print(f"  - {item}")
    else:
        print("\nEntorno DGX Spark listo para pruebas de 10-100 pasos.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Comprueba Python, disco, memoria, GPU y PyTorch para LLM Scratch Lab."
    )
    parser.add_argument(
        "--json", action="store_true", help="Imprime el informe en formato JSON."
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=20.0,
        help="Espacio libre mínimo recomendado en GB (por defecto: 20).",
    )
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent.parent
    report = collect_report(workspace=workspace, min_free_gb=args.min_free_gb)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
