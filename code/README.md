# Scripts de prácticas por fase (`code/`)

Esta carpeta contiene los scripts base de cada lección listos para ejecutar sin errores de copiar y pegar. Los ejercicios propuestos en `docs/` quedan abiertos para que los modifiques tú y compruebes tus predicciones.

## Cómo ejecutarlos

### Opción 1 — Python del sistema (fases 0 y 1A, sin instalar nada)
```bash
python3 code/fase0/00_predecir.py
python3 code/fase0/01_generar_y_evaluar.py
python3 code/fase1/02_ventanas_demo.py
python3 code/fase1/03_atencion_demo.py
python3 code/fase1/04_gpt_demo.py
python3 code/fase1/05_entrenar_cordura_demo.py
# Con PyTorch (.venv o Docker cpu/spark):
python3 code/fase1/05_smoke_gpt.py
```

En Windows (PowerShell): sustituye `python3` por `py -3`.

### Opción 2 — Un único entorno virtual `.venv` (recomendado en portátil / Mac MPS)
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,train]"
```
Todo queda aislado dentro de `.venv/` (ignorado por Git); al borrar esa carpeta no queda rastro en tu sistema.

### Opción 3 — Contenedor Docker (cero instalaciones locales o DGX Spark)
Consulta [docker/README.md](../docker/README.md) para entrar al contenedor `cpu` (portátil) o `spark` (DGX Spark) y ejecutar estos mismos archivos desde `/workspace`.
