# LLM Scratch Lab

> Laboratorio de desarrollo y entrenamiento de modelos de lenguaje desde cero en NVIDIA DGX Spark.

Nombre del proyecto: **LLM Scratch Lab**. Carpeta del repositorio: `LLM-From-Scratch-Lab`.

## Fases y entregables

Trabajaremos en el orden de esta tabla y siguiendo el mapa detallado por lecciones en [docs/RUTA.md](docs/RUTA.md). Las secciones técnicas de abajo detallan configuraciones, presupuestos y criterios de cada experimento.

| Fase | Teoría | Práctica y resultado verificable |
|---|---|---|
| 0. Primera predicción y pérdida | Tokens, contexto, probabilidad condicional, muestreo con temperatura y entropía cruzada | [Lección del siguiente token](docs/00-predecir-el-siguiente-token.md) y [puente de generación y entropía cruzada](docs/01-generacion-y-entropia-cruzada.md). Ejecutar ambos en CPU y comprobar la línea base `ln(V)` |
| 1. Entorno y GPT mínimo | Tokenización, ventanas, embeddings, atención causal, optimizaciones PyTorch y pérdida de entrenamiento | Verificar entorno con `scripts/check_env.py`, superar las 5 pruebas de cordura (`tests/`) y validar en DGX Spark una ejecución de 10–100 pasos con pérdida finita y reanudación |
| 2. TinyStories | Entrenamiento, validación, sobreajuste y función de un checkpoint | Ejecutar el piloto, guardar y reanudar un checkpoint y analizar curvas de pérdida y muestras nuevas |
| 3. Generalista ES | Mezclas de datos, comparaciones controladas y ajuste por instrucciones | Comparar dos mezclas en pilotos y evaluar generaciones del modelo base y del ajustado |
| 4. Tech ES | Especialización mediante datos y evaluación por dominio | Construir el corpus técnico, entrenar un modelo independiente y evaluar respuestas con casos reservados |
| 5. Inferencia y exportación | Formatos de pesos, cuantización y sus efectos en calidad, memoria y velocidad | Verificar la inferencia nativa y la exportación compatible, y comparar resultados y rendimiento |

El [README](README.md) será la entrada para el alumnado. Cada fase tendrá apuntes que expliquen cómo funciona el mecanismo, un ejemplo resuelto y una práctica con requisitos, pasos, resultados esperados y una evidencia de aprendizaje. La práctica aplicará lo explicado en los apuntes. A partir de la fase 2, cada experimento contará con dos perfiles en `configs/`: uno ligero (`*-cpu-demo.yaml`) ejecutable de principio a fin en el portátil del alumnado y otro (`*-spark.yaml`) para el entrenamiento real en DGX Spark, acompañado de curvas y muestras registradas.

### Reparto de carga: portátil del alumnado (16 GB RAM) vs DGX Spark

Con 16 GB de RAM cada alumno puede ejecutar en su equipo casi todo el flujo del laboratorio; el DGX Spark se reserva para los preentrenamientos largos y los SFT completos donde el límite es el tiempo de cómputo en CPU.

| Fase | En el portátil del alumno (16 GB RAM) | En el DGX Spark |
|---|---|---|
| 0. Predicción y pérdida | 100 % local en Python estándar (<50 MB RAM) | No necesario |
| 1. GPT mínimo y cordura | 100 % local: tokenizador, ventanas, atención causal, las 5 pruebas de `tests/` y 10–100 pasos con 1–5 M params (<1 GB RAM) | Validar contenedor NGC, CUDA/BF16 y medir `tokens/s` |
| 2. TinyStories | Flujo completo en `cpu-demo` (~1 M params, 100k–500k tokens en minutos) + análisis de curvas e inferencia del checkpoint de Spark | Entrenamiento completo (~15 M params, 100–300 M tokens) |
| 3. Generalista ES | Filtrado/deduplicación de subconjuntos, BPE, flujo `cpu-demo`, evaluación base vs SFT y SFT demostrativo corto | Pilotos de mezclas (20–50 M tokens), preentrenamiento (~100 M, 1–2 B tokens) y SFT completo |
| 4. Tech ES | Preparación de documentación propia, evaluación de código en sandbox y flujo `cpu-demo` | Preentrenamiento (~220–500 M, 2,5–5 B tokens) y SFT técnico completo |
| 5. Inferencia y exportación | 100 % local incluso con los modelos de Spark (500 M ocupa ~1 GB en BF16 y ~300–500 MB en Q4/Q8), con CLI, API local e interfaz web | Comparativa de velocidad Spark vs portátil |

Buenas prácticas para equipos de 16 GB RAM: usar PyTorch CPU-only si no hay GPU NVIDIA (o MPS en Mac con Apple Silicon), leer corpus en subconjuntos/shards pequeños con `num_workers` bajos (0–2) para no multiplicar memoria, y distribuir al alumnado artefactos ligeros del Spark (curvas, muestras y checkpoints cuantizados o finales).

La fuente de publicación será el Markdown de `docs/`. Propuesta inicial de destino: GitHub. La planificación y las notas docentes quedan fuera del recorrido de publicación para el alumnado. Si se publica el repositorio completo, habrá que comprobar qué archivos quedarán visibles.

## Enfoque y referencias principales

- [LLMs-from-scratch — Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch): guía principal para aprender e implementar un LLM GPT con PyTorch paso a paso. Trabajaremos los datos, tokenización, atención, arquitectura GPT, entrenamiento y adaptación conversacional. Seguir los ejemplos de carga de pesos externos únicamente como estudio opcional; nuestros modelos se inicializarán desde cero.
- [nanochat — Andrej Karpathy](https://github.com/karpathy/nanochat): referencia complementaria para optimizar el entrenamiento y ejecutar experimentos de mayor tamaño en una GPU. No es requisito para los primeros ejercicios.
- DGX Spark: hardware de entrenamiento; Docker, CUDA y PyTorch como entorno reproducible.

La prioridad es comprender los componentes antes de automatizarlos. Implementaremos primero las piezas didácticas con Raschka, después compararemos con nanochat y decidiremos el motor para cada experimento mediante pruebas medibles. No se presupone que los checkpoints sean intercambiables.

Como apoyo didáctico en castellano, consultaremos los [cuadernos de IABD-PIA](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks#cuadernos) y los [apuntes del módulo](https://rafasalaesteve.github.io/IABD-PIA/) en tres momentos del laboratorio.

- **Antes del GPT mínimo.** Repasar NumPy y álgebra lineal en la [UD3](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks/tree/main/UD3) y practicar tensores, capas y una red desde cero con los dos primeros cuadernos de la [UD5](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks/tree/main/UD5).
- **Durante el piloto TinyStories.** Usar la [UD4](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks/tree/main/UD4) como referencia para visualizar curvas de pérdida y comparar ejecuciones.
- **Cuando funcione la inferencia local.** Consultar las prácticas de HTTP, JSON y Streamlit de la [UD2](https://github.com/RafaSalaEsteve/IABD-PIA-notebooks/tree/main/UD2) al preparar la API y la interfaz privada.

## Conceptos fundamentales

**Dataset:** colección de textos o ejemplos que se utiliza para aprender patrones. No es el modelo ni sus pesos.

**Tokenizador:** transforma texto en identificadores numéricos; su vocabulario y segmentación deben conservarse junto al modelo. Entrenar su propio tokenizador BPE permite controlar el vocabulario; durante el aprendizaje también podemos reproducir los ejemplos de Raschka con un tokenizador existente sin emplear pesos preentrenados.

**Arquitectura:** estructura matemática del modelo: embeddings, atención causal, bloques Transformer, normalización, capas de salida y otras operaciones.

**Pesos y parámetros:** números ajustables organizados en tensores. Una neurona simplificada calcula una suma ponderada: si las entradas son 2, 4 y 3 y sus pesos son 0,8, 0,2 y −0,5, la suma antes de la activación es 0,9. En un Transformer, muchos millones de parámetros modifican las representaciones internas del texto. No existe una correspondencia directa entre un peso y un hecho aprendido.

**Preentrenamiento:** a partir de pesos inicializados según la arquitectura (muchos aleatoriamente), el modelo intenta predecir el siguiente token. Se calcula su error mediante una función de pérdida; la retropropagación calcula gradientes y el optimizador ajusta parámetros. El ciclo se repite sobre numerosos lotes.

Ejemplo: el texto de entrenamiento dice «El perro tiene cuatro patas». Dado el prefijo «El perro tiene cuatro», el modelo asigna probabilidades a los posibles siguientes tokens. La pérdida penaliza asignar una probabilidad baja al token correcto; el optimizador actualiza los pesos. No se garantiza que una sola actualización produzca la palabra correcta.

**SFT:** después de preentrenar nuestro modelo base, podemos enseñarle a seguir instrucciones con ejemplos pregunta/respuesta. Sigue siendo un modelo cuyo preentrenamiento hemos realizado desde cero.

**Inferencia:** utilización de los pesos ya entrenados, sin actualizar los parámetros. **LoRA** aprende adaptadores pequeños sobre un modelo base normalmente congelado; no sustituye al preentrenamiento desde cero.

**Checkpoint:** estado guardado del modelo, y cuando es necesario, del optimizador, generadores aleatorios y posición de los datos para poder reanudar el entrenamiento.

**Cuantización:** representación de los pesos con menor precisión para reducir memoria durante la inferencia. Tamaños teóricos de los pesos, sin contar metadatos ni otros estados:

| Parámetros | FP32 | BF16 | INT4 |
|---:|---:|---:|---:|
| 10 M | 40 MB | 20 MB | 5 MB |
| 100 M | 400 MB | 200 MB | 50 MB |
| 500 M | 2 GB | 1 GB | 250 MB |
| 1.000 M | 4 GB | 2 GB | 500 MB |
| 7.000 M | 28 GB | 14 GB | 3,5 GB |

El entrenamiento requiere memoria adicional para activaciones, gradientes y estados del optimizador. Un archivo Safetensors o GGUF puede incluir pesos y metadatos, según el formato; también necesitamos configuración y tokenizador compatibles.

## Qué obtendríamos de cada dataset

Ejemplos ilustrativos, no respuestas medidas de modelos entrenados.

| Dataset | Contenido | Capacidad esperada | Ejemplo de completado |
|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Cuentos sencillos en inglés; unos 2,1 M de registros de entrenamiento | Narraciones cortas | Once upon a time… → a rabbit lived near a forest. |
| [Wikipedia ES](https://huggingface.co/datasets/wikimedia/wikipedia/tree/main/20231101.es) | Artículos enciclopédicos | Texto factual y estilo enciclopédico, sin garantía de exactitud | El sistema solar está formado por… → el Sol y los cuerpos que orbitan a su alrededor. |
| [FineWeb-2 ES](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Textos web en español, configuración spa_Latn | Lenguaje generalista | Las ventajas de la energía solar son… → el ahorro y el aprovechamiento de fuentes renovables. |
| [FineWeb-2 EDU ES](https://huggingface.co/datasets/latam-gpt/fineweb2-spa_Latn-edu) | Textos web seleccionados por interés educativo | Explicaciones didácticas | La RAM se diferencia de la ROM en… |
| [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2-dedup) | Código fuente de múltiples lenguajes y licencias | Completar código | def calcular_media(numeros): → return sum(numeros) / len(numeros) |
| Documentación propia o autorizada | Apuntes, manuales, prácticas de Linux, AWS, Docker, Hadoop, Hive y Kafka | Lenguaje técnico y administración de sistemas | Para enumerar archivos en HDFS… → hdfs dfs -ls / |
| [Somos Alpaca ES](https://huggingface.co/datasets/somosnlp/somos-alpaca-es) | Instrucciones y respuestas en español; unos 52.000 ejemplos | Seguimiento de instrucciones mediante SFT posterior | Explica qué es Docker → descripción breve de los contenedores. |

Las capacidades dependen del tamaño, calidad y cantidad de datos, entrenamiento y evaluación. Un modelo pequeño puede alucinar, repetir textos o producir código inválido. Revisaremos las licencias y las condiciones de uso de cada fuente y utilizaremos subconjuntos, no descargas completas indiscriminadas.

## Ruta de aprendizaje previa al entrenamiento largo

Usaremos los capítulos 2–5 de Raschka para recorrer datos y tokenización, atención, arquitectura GPT y preentrenamiento. Retomaremos el capítulo 7 cuando toque el ajuste por instrucciones. El clon local sirve para ejecutar y consultar los ejemplos mientras desarrollamos nuestros propios ejercicios y scripts en el laboratorio.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git referencias/LLMs-from-scratch
git clone --depth 1 https://github.com/RafaSalaEsteve/IABD-PIA-notebooks.git referencias/IABD-PIA-notebooks
```

`referencias/` queda fuera del control de versiones. Si un ejercicio depende de una revisión concreta, registra su commit en el informe o cabecera de la lección.

- [ ] Leer y ejecutar los ejemplos introductorios de Raschka.
- [ ] Implementar y entender tokenización, embeddings y ventanas de contexto.
- [ ] Implementar atención causal y comprobar dimensiones de los tensores.
- [ ] Construir un bloque Transformer y ensamblar un GPT mínimo.
- [ ] Implementar el ciclo de entrenamiento, validación y generación.
- [ ] Ejecutar un experimento diminuto y verificar que aprende.
- [ ] Comparar el pipeline didáctico con nanochat y escoger la implementación de entrenamiento según compatibilidad, reproducibilidad y rendimiento.
- [ ] Escalar hacia los tres experimentos definidos a continuación.

## Plan de trabajo

Versión consolidada — 24 de diciembre de 2026.

## Objetivo y alcance

Entrenar tres modelos Transformer causales de forma independiente, a partir de pesos aleatorios, en un único DGX Spark. Crear tokenizadores propios, preparar datos, preentrenar, evaluar, realizar entrenamiento conversacional cuando proceda y desplegar los modelos. No descargar pesos preentrenados para inicializar los modelos; los datasets sintéticos de terceros sí pueden utilizarse, documentando su origen.

Los tamaños, configuraciones y presupuestos son objetivos experimentales, no rendimientos garantizados. No se presupone que los tres modelos vayan a comportarse como un asistente comercial.

## 1. Entorno reproducible

- [ ] Actualizar DGX OS y comprobar versiones de drivers, CUDA, arquitectura aarch64, Docker y NVIDIA Container Toolkit.
- [ ] Verificar GPU con `nvidia-smi`, ejecutar `python3 scripts/check_env.py` y comprobar que PyTorch detecta CUDA, BF16 y `scaled_dot_product_attention` dentro de un contenedor NGC compatible con GB10.
- [ ] Comprobar espacio NVMe disponible, temperatura y memoria unificada. Reservar espacio para datos, cachés, checkpoints y exportaciones; no descargar corpora completos.
- [ ] Crear un repositorio Git y fijar las versiones del contenedor, del código de entrenamiento y dependencias (`pyproject.toml` / Docker).
- [ ] Comenzar con el pipeline didáctico de Raschka en PyTorch; medir el impacto en `tokens/s` de optimizaciones clave (`F.scaled_dot_product_attention`, `torch.compile`, `AdamW(..., fused=True)`, acumulación de gradientes y carga de datos) y probar una versión compatible de nanochat para comparar rendimiento, lectura de datos y exportación. Usar PyTorch/Transformers para arquitecturas personalizadas si procede. No ejecutar el speedrun de ocho GPUs sin adaptarlo.
- [ ] Superar las 5 pruebas de cordura en `tests/` (máscara causal sin fuga del futuro, pérdida inicial cercana a `ln(vocab_size)`, sobreajuste en un lote, roundtrip del tokenizador y reanudación exacta de checkpoint) y lanzar una prueba de 10–100 pasos; registrar pérdida, rendimiento, uso de memoria, guardar y reanudar un checkpoint. Desactivar telemetría externa si se quiere trabajar totalmente en local.
- [ ] Definir un límite de tiempo y disco para cada ejecución.

Criterio de avance: entrenamiento CUDA estable, pérdida finita, checkpoint recuperable y registro reproducible.

## 2. Datos y tokenización

Pipeline común: fuente -> Parquet/texto normalizado -> filtrado -> deduplicación -> separación train/validation/test -> entrenamiento de tokenizador BPE solo con train -> tokenización -> shards de entrenamiento.

- Registrar origen, versión, licencia, idioma, hashes, documentos y tokens por fuente.
- Eliminar datos corruptos, duplicados, contenido no deseado y datos personales detectables. Revisar licencias antes de redistribuir pesos.
- Separar por documento antes de tokenizar. Mantener test sin usar para ajustar parámetros; comprobar contaminación y duplicados entre splits.
- Contar tokens con el tokenizador de cada modelo; porcentajes y presupuestos se refieren a tokens, no a filas ni a bytes.
- Reservar en el tokenizador BPE de los modelos B y C los tokens especiales de formato conversacional (`<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, `<|system|>`, `<|end_turn|>`) desde el preentrenamiento, para no redimensionar la capa de embeddings al pasar a SFT.
- Inspeccionar muestras y comprobar roundtrip exacto de acentos, ñ, signos, saltos de línea, indentación de código e idiomas.
- Guardar manifiestos y scripts, no corpora grandes en Git.

## 3. Experimento A: TinyStories

Objetivo: probar el pipeline y producir cuentos sencillos en inglés; no es un chatbot generalista.

Dataset: https://huggingface.co/datasets/roneneldan/TinyStories

Configuración orientativa (perfiles `configs/tinystories-cpu-demo.yaml` y `configs/tinystories-spark.yaml`):
- Arquitectura estándar GPT-2 mínima (mapeable 1:1 a Hugging Face/GGUF); 10–20 M parámetros; vocabulario 4.096–8.192; contexto 256–512; BF16.
- Primera prueba: 1–5 M tokens procesados.
- Entrenamiento piloto: 10–20 M tokens procesados.
- Entrenamiento objetivo: 100–300 M tokens procesados, según la curva de validación.
- Evaluar con prompts nuevos de cuentos, coherencia, repeticiones y pérdida de validación.
- Conservar el mejor checkpoint por validación y un informe con ejemplos buenos y malos.

Resultado: generador de cuentos y pipeline validado. SFT no necesario en esta fase.

## 4. Experimento B: Generalista ES

Objetivo: un modelo base en castellano capaz de completar textos, posteriormente adaptado al formato conversacional.

Mezcla inicial a modo de hipótesis: 50 % FineWeb-2 ES, 35 % FineWeb-2 EDU ES, 15 % Wikipedia ES, por tokens; deduplicar FineWeb y EDU entre sí.

Fuentes:
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (config spa_Latn)
- https://huggingface.co/datasets/latam-gpt/fineweb2-spa_Latn-edu
- https://huggingface.co/datasets/wikimedia/wikipedia/tree/main/20231101.es

Configuración objetivo (perfiles `configs/generalista-es-cpu-demo.yaml` y `configs/generalista-es-spark.yaml`):
- Arquitectura estándar mapeable 1:1 antes de preentrenar (recomendado: estilo Llama con RoPE, RMSNorm y SwiGLU, o GPT-2 estándar si se prioriza continuidad directa con la fase 1); ~100 M parámetros; vocabulario 16.384 (con tokens especiales de chat reservados); contexto 1.024; BF16; recuento real verificado al instanciar.
- Piloto 20–50 M tokens; objetivo 1–2 mil millones de tokens procesados. Priorizar diversidad en lugar de repetir el mismo corpus.
- Comparar al menos dos mezclas con misma arquitectura, mismo tokenizador y presupuesto piloto.
- Preentrenar la mejor opción; comparar checkpoints y muestras.
- SFT con instrucciones de alta calidad en castellano: seleccionar 5.000–20.000 ejemplos propios/revisados como punto de partida; posible fuente https://huggingface.co/datasets/somosnlp/somos-alpaca-es (revisar calidad y licencia). Aplicar *loss masking* (`ignore_index=-100` en los tokens del prompt del usuario) para entrenar la pérdida solo sobre la respuesta del asistente y medir si existe degradación de fluidez general en español (olvido catastrófico).
- Mantener checkpoint base y conversacional separados.

Criterio de avance: pérdida de validación estable, generación legible y mejora medible en instrucciones; registrar si no se supera.

## 5. Experimento C: Tech ES

Objetivo: modelo de informática entrenado desde cero, no derivado del modelo B.

Mezcla inicial y reparto si se procesan 5.000 M tokens:
- 40 % FineWeb EDU ES: 2.000 M
- 25 % FineWeb ES general: 1.250 M
- 15 % Wikipedia ES: 750 M
- 15 % documentación técnica: 750 M
- 5 % código: 250 M

Fuentes técnicas: documentación de Linux, Python, Apache, Docker, Hadoop, Kafka y Hive, repositorios de prácticas propios y documentación pública seleccionada (respetar licencia por fuente). Para código, https://huggingface.co/datasets/bigcode/the-stack-v2-dedup (acceso condicionado y licencias originales); preferir subconjuntos permitidos o repositorios con permisos claros.

Si no hay 750 M tokens técnicos únicos y autorizados, reducir o reajustar el objetivo y documentarlo; no multiplicar artificialmente apuntes.

Configuración objetivo (perfiles `configs/tech-es-cpu-demo.yaml`, `configs/tech-es-spark.yaml` y plan de contingencia `configs/tech-es-contingency-spark.yaml`):
- Arquitectura estándar mapeable 1:1 (misma familia elegida para exportación limpia a Hugging Face/GGUF/MLX, p. ej. estilo Llama); ~500 M parámetros; vocabulario 16.384–32.768 (con tokens especiales de chat reservados); contexto 1.024–2.048; BF16 inicialmente; FP8 solo tras probar compatibilidad, estabilidad y rendimiento.
- Piloto 50–100 M tokens; objetivo 5.000 M tokens, ampliación hasta 10.000 M si mejora la validación y el presupuesto lo permite.
- **Plan B / escalón de contingencia en un solo DGX Spark:** si el piloto muestra que 500 M × 5.000 M tokens excede el presupuesto de días por el ancho de banda de memoria unificada, activar `configs/tech-es-contingency-spark.yaml` (~200–250 M parámetros y 2.000–3.000 M tokens) y documentar la decisión.
- SFT 10.000–30.000 ejemplos revisados: comandos Linux, SQL, Docker, Hive, Kafka, Python y escenarios de diagnóstico. Aplicar *loss masking* sobre los turnos de usuario, comprobar que no se degrada la fluidez general en español y separar ejemplos de evaluación por temas/proyectos.
- Pruebas de comandos/código en contenedores aislados, sin credenciales ni datos reales.

Resultado: modelo técnico base y modelo instruct, ambos con documentación de capacidades y límites. No confiar en respuestas técnicas sin verificación.

## 6. Evaluación y control de experimentos

Registrar por ejecución: identificador, commit, seed, modelo, tokenizador, datos, tokens vistos, step, learning rate, batch efectivo, precisión, pérdida de entrenamiento/validación, tokens/s, memoria pico, duración, checkpoint y coste eléctrico si se mide.

- [ ] Superar las 5 pruebas de cordura en `tests/` antes de cualquier piloto o tirada larga: máscara causal sin fuga del futuro, pérdida inicial cercana a `ln(vocab_size)`, sobreajuste en un solo lote, roundtrip del tokenizador (tildes, ñ, saltos de línea, indentación) y reanudación exacta de checkpoint.
- [ ] Definir 50–100 casos de prueba nuevos antes de entrenar; con preguntas generales, informáticas, instrucciones, completado y ejemplos fuera de dominio.
- [ ] Para A, evaluar historias en inglés; B y C comparten pruebas en español.
- [ ] Medir pérdida/perplejidad dentro de cada modelo; entre tokenizadores, usar bits por byte sobre el mismo texto.
- [ ] Probar base vs SFT, corrección de datos, seguimiento de formato, alucinaciones y repetición.
- [ ] Validar código ejecutándolo en un sandbox.
- [ ] Para aislar el efecto de los datos, entrenar dos pilotos de igual arquitectura, tokenizador, seed y presupuesto cambiando solo la mezcla. La comparación A/B/C por sí sola no separa tamaño, idioma y datos.
- [ ] Detener/revisar si la pérdida diverge, hay NaN, OOM, datos contaminados, degradación de validación o se supera el presupuesto.
- [ ] Conservar un checkpoint reciente recuperable y el mejor de validación.

## 7. Exportación, ejecución e interfaz

- [ ] Guardar pesos, configuración, tokenizer y manifiesto de entrenamiento.
- [ ] Ejecutar primero con el runtime nativo del proyecto.
- [ ] Fijar antes de preentrenar B y C una arquitectura estándar mapeable 1:1 (GPT-2 o Llama). Exportar a formato Hugging Face/Safetensors y probar paridad de generación; para GGUF confirmar que llama.cpp admite la arquitectura y tokenizador. No asumir que nanochat exporta directamente a Ollama.
- [ ] Probar cuantización Q8 y Q4 cuando haya soporte; medir calidad, memoria y velocidad.
- [ ] Probar en DGX Spark y Mac (con `llama.cpp`/Ollama y, en Apple Silicon, opcionalmente MLX): CLI, API local e interfaz web privada. No cargar tokens de acceso en el repositorio.

## 8. Cronograma orientativo

| Trabajo | Referencia de duración |
|---|---|
| Entorno y prueba mínima | Día 1 |
| TinyStories y evaluación | Días 2–3 |
| Datos ES y pilotos | Días 4–5 |
| Generalista ES, SFT y evaluación | Días 6–10 |
| Datos técnicos y pilotos | Semana 2 |
| Tech ES completo y evaluación | Semana 2–3 o más |
| Exportación y comparativa final | Después del entrenamiento |

Este calendario es de planificación, no compromiso de duración. El rendimiento real de cada piloto decide el calendario definitivo.

NVIDIA publicó 8.741 tokens/s con un modelo de ~896,5 M parámetros en un solo Spark, bajo una configuración concreta. A ese ritmo, 1.000 M tokens serían unas 31,8 h y 5.000 M, unas 159 h (6,6 días) de preentrenamiento sin pausas. No extrapolar sin medir los modelos propios. Fórmula: horas = tokens procesados / tokens por segundo / 3.600.
Fuente: https://developer.nvidia.com/blog/running-frontier-class-ai-models-across-8-nvidia-dgx-spark-nodes/

Ejecutar pilotos y calcular el tiempo de cada uno antes de iniciar la ejecución completa. El entrenamiento en segundo plano debe permitir detener y reanudar de forma segura.

## 9. Estructura propuesta del repositorio

```text
LLM-From-Scratch-Lab/
  README.md
  AGENTS.md
  PLANIFICACION.md
  pyproject.toml
  .gitignore
  docs/
    README.md
    RUTA.md
    00-predecir-el-siguiente-token.md
    01-generacion-y-entropia-cruzada.md
    02-tokenizacion-y-ventanas.md
    03-embeddings-y-atencion-causal.md
    04-bloque-transformer-y-gpt.md
    05-entrenamiento-cordura-y-checkpoints.md
  code/
    README.md
    fase0/
      00_predecir.py
      01_generar_y_evaluar.py
    fase1/
      02_ventanas_demo.py
      03_atencion_demo.py
      04_gpt_demo.py
      05_entrenar_cordura_demo.py
      05_smoke_gpt.py
  docker/
    README.md
    Dockerfile.cpu
    Dockerfile.spark
    docker-compose.yml
  src/
    llm_lab/
      __init__.py
      attention.py
      config.py
      gpt.py
      sanity.py
      training.py
      windows.py
  configs/
    tinystories-cpu-demo.yaml
    tinystories-spark.yaml
    generalista-es-cpu-demo.yaml
    generalista-es-spark.yaml
    tech-es-cpu-demo.yaml
    tech-es-spark.yaml
    tech-es-contingency-spark.yaml
  scripts/
    check_env.py
    prepare_data.py        # pendiente
    train_tokenizer.py     # pendiente
    train.py               # pendiente
    evaluate.py            # pendiente
    export.py              # pendiente
  tests/
    test_attention.py
    test_code_scripts.py
    test_gpt.py
    test_sanity.py
    test_training.py
    test_windows.py
  datasets/
    manifests/             # pendiente
  experiments/             # pendiente
  reports/                 # pendiente
  referencias/             # clon local de Raschka, fuera de Git
  checkpoints/             # fuera de Git
```

El paquete `src/llm_lab/` concentra el código reutilizable (configuración, pruebas de cordura y, más adelante, modelo, tokenizador y carga de datos) para que los distintos scripts en `scripts/` no dupliquen lógica. Los scripts marcados como pendientes se implementarán a partir de la fase 1. Los datos y artefactos grandes se almacenarán fuera del repositorio.

## 10. Documentación técnica de partida

- Hardware DGX Spark: https://docs.nvidia.com/dgx/dgx-spark/hardware.html
- nanochat: https://github.com/karpathy/nanochat
- Script de referencia (ocho H100; adaptar a una GPU): https://github.com/karpathy/nanochat/blob/master/runs/speedrun.sh
- Dataset TinyStories y artículo: https://huggingface.co/datasets/roneneldan/TinyStories
- Experiencia de entrenamiento DGX Spark multinodo: https://github.com/zyang-dev/spark-nanochat-multinode (no es un instalador mononodo).

## Próxima acción

Las fases 0 y 1 (lecciones `00` a `05` en [docs/RUTA.md](docs/RUTA.md)) están redactadas y verificadas en CPU. Antes de abrir la fase 2 (`06` — BPE y shards de TinyStories), queda pendiente validar la parte B de la lección `05` dentro del contenedor NGC en DGX Spark (`python3 scripts/check_env.py`, `unittest` con PyTorch/CUDA activo y prueba de 10–100 pasos con medición de `tokens/s`, memoria y reanudación). No lanzar entrenamientos de varios días ni descargas masivas hasta conocer el espacio libre, el rendimiento medido y la validez del checkpoint.

## Estado inicial y forma de trabajo

El proyecto cuenta con la hoja de ruta por lecciones (`docs/RUTA.md`), las lecciones `00` a `05` (fases 0 y 1 completas en CPU y con implementación PyTorch lista), `.gitignore` endurecido, `pyproject.toml`, el paquete `src/llm_lab/` (`attention.py`, `config.py`, `gpt.py`, `sanity.py`, `training.py`, `windows.py`), los perfiles iniciales `cpu-demo` y `spark` en `configs/`, el script `scripts/check_env.py` y las pruebas en `tests/` (validadas localmente en Python 3 sobre CPU; las comprobaciones de PyTorch/CUDA quedan pendientes de ejecutar en el contenedor del DGX Spark). Todavía no se ha entrenado ningún modelo. Mantener este plan y `docs/RUTA.md` actualizados, registrar decisiones y experimentos, y validar cada fase antes de avanzar. Evitar lanzar entrenamientos largos sin aprobación previa de su presupuesto de tiempo y disco.
