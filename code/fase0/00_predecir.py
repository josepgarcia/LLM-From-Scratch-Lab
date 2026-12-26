"""Lección 00 — Predecir el siguiente token.

Archivo: code/fase0/00_predecir.py
Lección: docs/00-predecir-el-siguiente-token.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase0/00_predecir.py
- CPU local (Windows):     py -3 code/fase0/00_predecir.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase0/00_predecir.py
"""

from collections import Counter, defaultdict

frases = [
    "el gato duerme",
    "el gato juega",
    "el perro duerme",
    "el gato duerme",
    # Ejercicio: añade aquí "el perro juega" después de escribir tu predicción.
]

continuaciones = defaultdict(Counter)
for frase in frases:
    tokens = frase.split()
    for anterior, siguiente in zip(tokens, tokens[1:]):
        continuaciones[anterior][siguiente] += 1

# Ejercicio opcional: añade "el" a la tupla ("gato", "perro").
for anterior in ("gato", "perro"):
    recuentos = continuaciones[anterior]
    total = sum(recuentos.values())
    print(anterior)
    for siguiente, frecuencia in recuentos.most_common():
        print(f"  {siguiente}: {frecuencia}/{total} = {frecuencia / total:.3f}")
