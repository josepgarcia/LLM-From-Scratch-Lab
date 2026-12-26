# Hoja de ruta de lecciones

Usa este archivo como mapa paso a paso del laboratorio. Cuando quieras avanzar en cualquier sesión, basta con indicar si quieres **cursar** una lección marcada con `[x]` o **construir** la siguiente lección pendiente `[ ]`.

- **Última lección disponible:** [05 — Entrenamiento, pruebas de cordura y checkpoints](05-entrenamiento-cordura-y-checkpoints.md) *(Fase 1 completa en documentación y código CPU/PyTorch; validación GPU pendiente en DGX Spark)*
- **Siguiente lección por construir:** `06` — Tokenizador BPE propio y shards de TinyStories *(inicio Fase 2)*

## Cómo avanzar

1. **Si estás empezando como alumno:** sigue las lecciones marcadas con `[x]` en orden (`00` → `01` → `02`…). Todas las de la fase 0 y la base de la fase 1 funcionan en CPU en un portátil de 16 GB RAM.
2. **Si estás desarrollando el laboratorio:** construye la primera lección marcada con `[ ]`, añade su código reutilizable en `src/llm_lab/` y sus pruebas en `tests/`, verifica los ejemplos en el entorno disponible y marca la casilla `[x]` en este archivo.

## Mapa completo

![Las lecciones 00 a 05 cubren la predicción y la construcción de un GPT. De la 06 a la 10 se desarrollan los tres experimentos y las dos últimas tratan la inferencia y el despliegue.](img/ruta-fases.svg)

Las flechas indican el orden de estudio. En las fases 2, 3 y 4 entrenarás tres modelos independientes desde cero.

### Fase 0 — Intuición (Portátil 16 GB RAM, CPU)
- [x] **00** — [Predecir el siguiente token](00-predecir-el-siguiente-token.md): tokens, contexto de longitud 1 y probabilidad condicional.
- [x] **01** — [Generación autoregresiva y entropía cruzada](01-generacion-y-entropia-cruzada.md): muestreo con temperatura, línea base `ln(V)` y diferencia entre ajuste y generalización.

### Fase 1 — GPT mínimo desde cero (Portátil 16 GB RAM + verificación en DGX Spark)
- [x] **02** — [Tokenización y ventanas de contexto](02-tokenizacion-y-ventanas.md): vocabulario, tokenización por palabras vs bytes UTF-8 y pares entrada/objetivo `(x, y)` con `stride`. *(Base: Raschka cap. 2)*
- [x] **03** — [Embeddings y atención causal](03-embeddings-y-atencion-causal.md): embeddings de token/posición, producto escalar escalado, máscara causal `-inf`, conteo de parámetros y comprobación sin fuga del futuro. *(Base: Raschka cap. 2.7–2.8 y cap. 3; IABD-PIA UD3/UD5)*
- [x] **04** — [Bloque Transformer y arquitectura GPT mínima](04-bloque-transformer-y-gpt.md): `LayerNorm`, MLP con `GELU`, conexiones residuales, *weight tying* y ensamblado de `MiniGPT` en `src/llm_lab/gpt.py`. *(Base: Raschka cap. 4; IABD-PIA UD5_01/UD5_02)*
- [x] **05** — [Entrenamiento, pruebas de cordura y checkpoints](05-entrenamiento-cordura-y-checkpoints.md): bucle de entrenamiento con acumulación de gradientes, las 5 pruebas de cordura, guardado/reanudación de checkpoints, optimizaciones PyTorch (`BF16`, `SDPA`, `torch.compile`, `AdamW fused`) y presupuesto de horas en DGX Spark. *(Base: Raschka cap. 5 y `ch05/10_llm-training-speed`; IABD-PIA UD5_05/UD5_08)*

### Fase 2 — Experimento A: TinyStories
- [ ] **06** — `06-bpe-y-shards-tinystories.md`: entrenamiento de tokenizador BPE solo sobre `train`, separación por documento y preparación de shards.
- [ ] **07** — `07-piloto-tinystories.md`: ejecución `cpu-demo` y piloto en DGX Spark, curvas train/validación y generación de cuentos.

### Fase 3 — Experimento B: Generalista ES + SFT
- [ ] **08** — `08-mezclas-es-y-bpb.md`: deduplicación, mezcla por tokens, comparación controlada y métrica bits por byte (BPB).
- [ ] **09** — `09-sft-chat-y-loss-masking.md`: plantilla conversacional con tokens reservados, *loss masking* (`ignore_index=-100`) y control de olvido catastrófico. *(Base: Raschka cap. 7)*

### Fase 4 — Experimento C: Tech ES
- [ ] **10** — `10-corpus-tecnico-y-evaluacion-sandbox.md`: corpus técnico en castellano, plan objetivo vs contingencia en Spark y verificación de comandos/código en sandbox.

### Fase 5 — Inferencia, exportación y despliegue (Portátil 16 GB RAM)
- [ ] **11** — `11-exportacion-y-cuantizacion.md`: mapeo 1:1 a Safetensors/GGUF (`llama.cpp`/Ollama/MLX), cuantización Q8/Q4 y paridad de generación.
- [ ] **12** — `12-cli-api-e-interfaz.md`: CLI, API local e interfaz web privada para probar y comparar los modelos entrenados.
