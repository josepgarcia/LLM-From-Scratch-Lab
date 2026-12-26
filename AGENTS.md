# AGENTS.md

## Alcance y estado

- Estas instrucciones se aplican a todo el repositorio. Usa [PLANIFICACION.md](PLANIFICACION.md) como referencia para el plan, los experimentos y sus criterios de avance, y [docs/RUTA.md](docs/RUTA.md) como índice secuencial de lecciones (cuando el usuario pida «empezar» o «siguiente lección», consulta y actualiza `docs/RUTA.md`).
- El repositorio cuenta con la planificación, el índice resumido (`docs/README.md`), la hoja de ruta por lecciones (`docs/RUTA.md`), las lecciones `00` a `05` en `docs/` (fases 0 y 1 completas a nivel de material y código), los scripts por fase en `code/`, los entornos en `docker/` (`Dockerfile.cpu`, `Dockerfile.spark`, `docker-compose.yml`), el paquete `src/llm_lab/` (`config.py`, `sanity.py`, `windows.py`, `attention.py`, `gpt.py`, `training.py`), perfiles iniciales en `configs/` (`cpu-demo` y `spark`), el diagnóstico `scripts/check_env.py` y las pruebas en `tests/`. Comprueba qué archivos y comandos existen antes de usarlos. Las rutas `datasets/manifests/`, `scripts/` de entrenamiento, `experiments/` y `reports/` completan la estructura prevista.
- El objetivo es entrenar tres Transformers causales independientes en un DGX Spark. Empieza por TinyStories en inglés, continúa con Generalista ES y después con Tech ES. Cada modelo se inicializa desde cero. El SFT de B y C parte del checkpoint base de su propio experimento.
- Sigue la ruta didáctica de Raschka para implementar un GPT mínimo en PyTorch. Compara con nanochat después de validar el flujo básico y mide compatibilidad, reproducibilidad y rendimiento antes de elegir el motor para cada experimento.
- Usa el clon local de Raschka en `referencias/LLMs-from-scratch/` para consultar y ejecutar ejemplos. Mantén en el laboratorio nuestras implementaciones y registra la revisión de Raschka si un ejercicio depende de ella.

## Material para el alumnado

- Usa `README.md` como portada y `docs/` como fuente de los materiales del alumnado. Cada fase debe incluir apuntes teóricos que expliquen el mecanismo y sus límites, un ejemplo resuelto y una práctica reproducible que aplique esa teoría.
- En las prácticas, indica requisitos, pasos, resultado esperado y evidencia de aprendizaje. Comprueba los ejemplos en el entorno disponible e identifica las validaciones de hardware pendientes. Mantén las notas docentes en el espacio de trabajo que corresponda.

## Entorno y validación

- Para el entorno de entrenamiento, usa Docker con una imagen compatible con DGX Spark (GB10, aarch64), CUDA y PyTorch. Fija las versiones que se hayan probado. Comprueba la GPU con `nvidia-smi` y la disponibilidad de CUDA desde PyTorch dentro del contenedor.
- Comprueba espacio libre, memoria unificada y temperatura antes de descargar datos o entrenar (usa `python3 scripts/check_env.py` como verificación base). Empieza con subconjuntos y fija límites de tiempo y disco por ejecución. Los entrenamientos largos requieren aprobación previa de ese presupuesto.
- Antes del primer piloto, supera las 5 pruebas de cordura en `tests/` (máscara causal sin fuga del futuro, pérdida inicial cercana a `ln(vocab_size)`, sobreajuste en un lote, roundtrip del tokenizador y reanudación exacta de checkpoint) y ejecuta una prueba de 10–100 pasos. Comprueba que la pérdida sea finita, registra rendimiento y memoria, mide las optimizaciones clave de PyTorch (`SDPA`, `torch.compile`, `AdamW fused`, acumulación de gradientes), guarda un checkpoint y verifica que el entrenamiento pueda reanudarse. Estima la duración del entrenamiento completo con el rendimiento medido en el piloto.
- Detén y revisa una ejecución si diverge la pérdida, aparecen NaN, se agota la memoria, se detecta contaminación, empeora la validación o se supera el presupuesto.

## Datos y tokenización

- Registra por fuente el origen, la versión, la licencia, el idioma, los hashes y los recuentos de documentos y tokens. Usa subconjuntos y revisa las condiciones de uso y redistribución.
- Normaliza, filtra y deduplica antes de separar por documento en `train`, `validation` y `test`. Comprueba duplicados entre particiones y reserva `test` para la evaluación final.
- Entrena el BPE de cada modelo solo con `train`. En los modelos B y C, reserva desde el preentrenamiento los tokens especiales de conversación (`<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, etc.) para no redimensionar embeddings al pasar a SFT. Durante los ejercicios didácticos puedes usar un tokenizador existente. Inspecciona la segmentación y el roundtrip de acentos, ñ, signos, saltos de línea e indentación de código. Calcula mezclas y presupuestos con el tokenizador del experimento, en tokens.
- Versiona scripts, configuraciones, manifiestos e informes. Guarda fuera de Git los corpus, las cachés, los checkpoints, las exportaciones de pesos y las credenciales.

## Experimentos y artefactos

- Registra por ejecución el commit, la semilla, la configuración, los datos, el tokenizador, los pasos, los tokens procesados, la tasa de aprendizaje, el batch efectivo, la precisión, las pérdidas, los tokens/s, la memoria pico, la duración y el checkpoint.
- Al comparar mezclas, mantén fijos la arquitectura, el tokenizador, la semilla y el presupuesto. Si comparas modelos con distintos tokenizadores, mide bits por byte sobre el mismo texto. Define los casos de evaluación antes de entrenar y prueba los comandos y el código generado en un entorno aislado sin credenciales ni datos reales.
- Conserva un checkpoint reciente que permita reanudar y el mejor según validación. Guarda los pesos con su configuración, tokenizador y manifiesto. Mantén identificados por separado los checkpoints base y SFT. En SFT aplica *loss masking* (`ignore_index=-100` sobre el prompt del usuario) y comprueba tras el ajuste que no haya degradación severa de la fluidez general en español.
- Fija antes de preentrenar B y C una arquitectura estándar mapeable 1:1 a Hugging Face/Safetensors y GGUF (p. ej. GPT-2 o Llama con RoPE, RMSNorm y SwiGLU). Verifica primero la inferencia con el runtime nativo. Comprueba la compatibilidad de la arquitectura y el tokenizador antes de exportar, y valida la paridad de generación tras la exportación.
- Actualiza `PLANIFICACION.md` cuando cambien el estado o el plan. Registra los resultados medidos y los criterios pendientes antes de dar una fase por completada.
