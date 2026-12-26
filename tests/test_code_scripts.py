"""Pruebas de humo sobre los scripts de prácticas en code/ y la configuración de docker/."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import py_compile
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestCodePracticeScripts(unittest.TestCase):
    def test_all_phase0_and_phase1_scripts_run_cleanly(self) -> None:
        expected_snippets = {
            "code/fase0/00_predecir.py": "duerme: 2/3 = 0.667",
            "code/fase0/01_generar_y_evaluar.py": "Pérdida 'el gato duerme en casa': 0.515",
            "code/fase1/02_ventanas_demo.py": "IDs de ñ y marca de fin: [195, 177, 256]",
            "code/fase1/03_atencion_demo.py": "Cambio máximo en pos<2 al alterar el futuro (causal=True):  0.000000",
            "code/fase1/04_gpt_demo.py": "124,439,808 con tying",
            "code/fase1/05_entrenar_cordura_demo.py": "Diferencia en pérdida final: 0.00000000",
        }
        for rel_path, expected in expected_snippets.items():
            script = REPO_ROOT / rel_path
            with self.subTest(script=rel_path):
                self.assertTrue(script.exists(), f"Falta el script {rel_path}")
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn(expected, proc.stdout)

    def test_smoke_gpt_script_syntax_and_header(self) -> None:
        script = REPO_ROOT / "code" / "fase1" / "05_smoke_gpt.py"
        self.assertTrue(script.exists())
        py_compile.compile(str(script), doraise=True)
        content = script.read_text(encoding="utf-8")
        self.assertIn("docker/docker-compose.yml", content)

    @unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno")
    def test_smoke_gpt_script_executes_with_torch(self) -> None:
        script = REPO_ROOT / "code" / "fase1" / "05_smoke_gpt.py"
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Paso reanudado: 21", proc.stdout)


class TestDockerFilesPresent(unittest.TestCase):
    def test_docker_cpu_spark_and_compose_exist(self) -> None:
        cpu_df = (REPO_ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8")
        spark_df = (REPO_ROOT / "docker" / "Dockerfile.spark").read_text(encoding="utf-8")
        compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")

        self.assertIn("PYTHONPATH=/workspace/src", cpu_df)
        self.assertIn("nvcr.io/nvidia/pytorch", spark_df)
        self.assertIn("PYTHONPATH=/workspace/src", spark_df)
        self.assertIn("docker/Dockerfile.cpu", compose)
        self.assertIn("docker/Dockerfile.spark", compose)


if __name__ == "__main__":
    unittest.main()
