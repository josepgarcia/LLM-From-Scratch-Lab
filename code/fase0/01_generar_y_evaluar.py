"""Lección 01 — Generación autoregresiva y entropía cruzada.

Archivo: code/fase0/01_generar_y_evaluar.py
Lección: docs/01-generacion-y-entropia-cruzada.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase0/01_generar_y_evaluar.py
- CPU local (Windows):     py -3 code/fase0/01_generar_y_evaluar.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase0/01_generar_y_evaluar.py
"""

from collections import Counter, defaultdict
import math
import random

frases = [
    "el gato duerme en casa",
    "el gato juega en casa",
    "el perro duerme en casa",
    "el gato duerme mucho",
    "el perro corre en casa",
]

continuaciones = defaultdict(Counter)
vocabulario = set()
for frase in frases:
    tokens = frase.split()
    vocabulario.update(tokens)
    for anterior, siguiente in zip(tokens, tokens[1:]):
        continuaciones[anterior][siguiente] += 1

vocabulario = sorted(vocabulario)
V = len(vocabulario)


def distribucion(anterior, temperatura=1.0, alpha=0.1):
    recuentos = continuaciones[anterior]
    # Suavizado aditivo (+alpha) para evitar probabilidad 0 en evaluación
    total_suavizado = sum(recuentos.values()) + alpha * V
    probs_base = [(recuentos[tok] + alpha) / total_suavizado for tok in vocabulario]
    pesos = [p ** (1.0 / temperatura) for p in probs_base]
    total = sum(pesos)
    return [w / total for w in pesos]


def generar(inicio, pasos, temperatura, semilla=42):
    rng = random.Random(semilla)
    salida = [inicio]
    for _ in range(pasos):
        probs = distribucion(salida[-1], temperatura=temperatura)
        siguiente = rng.choices(vocabulario, weights=probs, k=1)[0]
        salida.append(siguiente)
    return " ".join(salida)


def entropia_cruzada(frase_prueba):
    tokens = frase_prueba.split()
    perdidas = []
    for anterior, siguiente in zip(tokens, tokens[1:]):
        probs = distribucion(anterior, temperatura=1.0)
        idx = vocabulario.index(siguiente)
        perdidas.append(-math.log(probs[idx]))
    return sum(perdidas) / len(perdidas)


if __name__ == "__main__":
    print(f"Vocabulario (V={V}): {vocabulario}")
    print(f"Línea base uniforme ln(V): {math.log(V):.3f} (perplejidad={V:.2f})\n")

    # Ejercicio: prueba también T=0.1 y T=3.0 con semillas 1, 2 y 3.
    for temp in (0.2, 1.0, 2.5):
        texto = generar("el", pasos=6, temperatura=temp, semilla=42)
        print(f"T={temp}: {texto}")

    print()
    # Ejercicio: añade "el perro juega en casa" después de predecir su pérdida.
    for prueba in ("el gato duerme en casa", "casa duerme gato el en"):
        loss = entropia_cruzada(prueba)
        print(f"Pérdida '{prueba}': {loss:.3f} (perplejidad={math.exp(loss):.2f})")
