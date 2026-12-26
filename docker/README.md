# Entornos reproducibles (`.venv` y Docker)

Este laboratorio ofrece **tres formas limpias** de trabajar sin ensuciar el sistema operativo del equipo (evitando crear varios entornos virtuales duplicados por fase).

## 1. Sin instalar nada (fases 0 y 1A en CPU)

Las lecciones `00` a `05` (parte A) usan solo la biblioteca estándar de Python 3:

```bash
python3 code/fase0/00_predecir.py
python3 code/fase1/04_gpt_demo.py
python3 -m unittest discover -s tests -v
```

## 2. Un único `.venv/` en portátil (recomendado en Mac Apple Silicon y Windows)

Todo queda dentro de `.venv/` (ignorado por Git). En Mac con Apple Silicon aprovecha la GPU **MPS** directamente sin el coste de RAM de una máquina virtual Docker.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev,train]"
python3 scripts/check_env.py
python3 -m unittest discover -s tests -v
```

*(Si usas `uv`: `uv venv && source .venv/bin/activate && uv pip install -e ".[dev,train]"`.)*

## 3. Contenedor Docker (cero instalaciones locales o DGX Spark)

El repositorio entero se monta en `/workspace`, por lo que tus cambios en `code/`, `src/` y `docs/` se guardan directamente en tu carpeta local mientras las dependencias quedan aisladas en el contenedor.

### Portátil (CPU)
```bash
docker compose -f docker/docker-compose.yml run --rm cpu
# Dentro del contenedor:
python3 scripts/check_env.py
python3 -m unittest discover -s tests -v
python3 code/fase1/05_entrenar_cordura_demo.py
```

### NVIDIA DGX Spark (GB10, `aarch64`, CUDA + PyTorch)
```bash
# Ajusta BASE_IMAGE en docker/Dockerfile.spark al tag NGC validado en tu DGX OS
docker compose -f docker/docker-compose.yml --profile spark run --rm spark
# Dentro del contenedor:
nvidia-smi
python3 scripts/check_env.py
python3 -m unittest discover -s tests -v
```

> **Estado de validación:** `docker/Dockerfile.cpu` y `docker/Dockerfile.spark` están definidos y revisados a nivel de configuración; la construcción y verificación en tiempo de ejecución del contenedor NGC en el DGX Spark (`aarch64`/GB10) siguen pendientes de probar en hardware real.
