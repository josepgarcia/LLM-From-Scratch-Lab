# LLM Scratch Lab

Laboratorio para aprender cómo funciona un modelo de lenguaje y construir un GPT pequeño desde cero con PyTorch. Cada fase incluye apuntes de teoría, un ejemplo resuelto y una práctica con un resultado que puedes comprobar.

Empieza por el [índice resumido del curso](docs/README.md) o la [hoja de ruta de lecciones](docs/RUTA.md), o recorre directamente las fases 0 y 1 ya disponibles: [00 — siguiente token](docs/00-predecir-el-siguiente-token.md), [01 — generación y entropía cruzada](docs/01-generacion-y-entropia-cruzada.md), [02 — tokenización y ventanas](docs/02-tokenizacion-y-ventanas.md), [03 — embeddings y atención causal](docs/03-embeddings-y-atencion-causal.md), [04 — bloque Transformer y GPT](docs/04-bloque-transformer-y-gpt.md) y [05 — entrenamiento, cordura y checkpoints](docs/05-entrenamiento-cordura-y-checkpoints.md). Todas incluyen prácticas ejecutables en CPU en tu portátil de 16 GB RAM. A partir de la fase 2 cada experimento incluirá un perfil ligero `cpu-demo` para ejecutarlo en portátil y otro `spark` para el DGX Spark.

| Fase | Qué construirás | Dónde se ejecuta |
|---|---|---|
| 0. Predicción y pérdida | Un predictor de palabras por frecuencias, muestreo con temperatura y entropía cruzada | Portátil (16 GB RAM, CPU) |
| 1. GPT mínimo | Un modelo con tokenización, atención causal, pruebas de cordura y bucle de entrenamiento | Portátil (16 GB RAM, 1–5 M params) y validación en DGX Spark |
| 2. TinyStories | Un generador de cuentos en inglés con evaluación y checkpoints | Portátil (`cpu-demo`, evaluación) + DGX Spark (entrenamiento completo) |
| 3. Generalista ES | Un modelo en castellano y una variante ajustada para seguir instrucciones | Portátil (datos, BPE, `cpu-demo`, evaluación) + DGX Spark (preentrenamiento y SFT) |
| 4. Tech ES | Un modelo entrenado con datos técnicos en castellano | Portátil (corpus propio, sandbox, `cpu-demo`) + DGX Spark (preentrenamiento y SFT) |
| 5. Inferencia | Una herramienta para probar, cuantizar y comparar los modelos | Portátil (16 GB RAM, incluso con los modelos entrenados en Spark) |

Puedes comprobar tu entorno en cualquier momento ejecutando `python3 scripts/check_env.py`. Los scripts de las prácticas ya están organizados por fases en [code/](code/README.md), y tienes guías para trabajar sin ensuciar tu equipo (un único `.venv` o contenedor Docker `cpu`/`spark`) en [docker/README.md](docker/README.md).

El itinerario de implementación sigue [LLMs-from-scratch, de Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch). Los [cuadernos de IABD-PIA](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks#cuadernos) sirven de apoyo en castellano.
