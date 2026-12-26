# Índice del curso — LLM Scratch Lab

Resumen breve de las fases y lecciones del laboratorio. Para ver el estado de avance paso a paso (`[x]` / `[ ]`), consulta [RUTA.md](RUTA.md).

## Fase 0 — Intuición del siguiente token *(CPU, Python estándar)*

Cómo un modelo de lenguaje estima probabilidades del siguiente token, genera texto y mide su error sin necesidad de redes neuronales todavía.

- **[00. Predecir el siguiente token](00-predecir-el-siguiente-token.md):** tokens, contexto de longitud 1, probabilidad condicional por recuentos y límites de un modelo de bigramas.
- **[01. Generación autoregresiva y entropía cruzada](01-generacion-y-entropia-cruzada.md):** generación paso a paso con temperatura, entropía cruzada, perplejidad, línea base aleatoria `ln(V)` y ajuste frente a generalización.

## Fase 1 — GPT mínimo desde cero *(Portátil 16 GB + validación en DGX Spark)*

Construcción pieza a pieza de un Transformer causal en PyTorch, pruebas de cordura y preparación del bucle de entrenamiento.

- **[02. Tokenización y ventanas de contexto](02-tokenizacion-y-ventanas.md):** tablas de vocabulario, tokens especiales, comparación palabras vs bytes UTF-8 vs BPE y ventanas deslizantes `(x, y)` con `stride`.
- **[03. Embeddings y atención causal](03-embeddings-y-atencion-causal.md):** embeddings de token y posición, atención por producto escalar escalado (`Q`, `K`, `V`), máscara causal `-inf` antes de *softmax* y prueba sin fuga del futuro.
- **[04. Bloque Transformer y arquitectura GPT mínima](04-bloque-transformer-y-gpt.md):** `LayerNorm`, MLP con `GELU`, conexiones residuales Pre-Norm, *weight tying*, conteo de parámetros y ensamblado de `MiniGPT`.
- **[05. Entrenamiento, pruebas de cordura y checkpoints](05-entrenamiento-cordura-y-checkpoints.md):** bucle de entrenamiento con acumulación de gradientes, las 5 pruebas de cordura, checkpoints reanudables, optimizaciones PyTorch (`BF16`, `SDPA`, `torch.compile`, `AdamW fused`) y presupuesto de horas.

## Fase 2 — Experimento A: TinyStories *(Portátil `cpu-demo` + DGX Spark)*

Primer ciclo completo de datos, tokenizador BPE propio y entrenamiento de un generador de cuentos en inglés para validar el pipeline.

- **06. Tokenizador BPE propio y shards de TinyStories** *(pendiente)*: limpieza, separación por documento en `train`/`validation`/`test`, entrenamiento de BPE solo sobre `train` y generación de shards.
- **07. Piloto TinyStories, curvas y generación** *(pendiente)*: ejecución en `cpu-demo` y DGX Spark, análisis de curvas de entrenamiento/validación, selección del mejor checkpoint y muestras generadas.

## Fase 3 — Experimento B: Generalista ES + SFT *(Portátil + DGX Spark)*

Preentrenamiento de un modelo base en castellano (~100 M) comparando mezclas de datos y adaptación posterior a formato conversacional.

- **08. Mezclas en castellano, deduplicación y BPB** *(pendiente)*: combinación de FineWeb-2 ES, FineWeb-2 EDU ES y Wikipedia ES por tokens, pilotos controlados y comparación con bits por byte (BPB).
- **09. Ajuste por instrucciones (SFT) y *loss masking*** *(pendiente)*: uso de tokens de chat reservados, cálculo de pérdida solo sobre respuestas (`ignore_index=-100`) y control de pérdida de fluidez general.

## Fase 4 — Experimento C: Tech ES *(Portátil + DGX Spark)*

Entrenamiento desde cero de un modelo especializado en informática y administración de sistemas en castellano, con evaluación verificable.

- **10. Corpus técnico, entrenamiento y evaluación en sandbox** *(pendiente)*: mezcla de documentación técnica y código autorizado, decisión entre plan objetivo y contingencia en Spark, SFT técnico y validación de comandos/código en entorno aislado.

## Fase 5 — Inferencia, exportación y despliegue *(Portátil 16 GB RAM)*

Conversión de los modelos entrenados a formatos estándar, cuantización y creación de herramientas locales para probarlos y compararlos.

- **11. Exportación a Safetensors/GGUF y cuantización** *(pendiente)*: conversión compatible con `llama.cpp`/Ollama (y MLX en Mac), cuantización Q8/Q4 y comprobación de paridad de generación y velocidad.
- **12. CLI, API local e interfaz web** *(pendiente)*: herramienta interactiva local para consultar y comparar las respuestas de los modelos entrenados.
