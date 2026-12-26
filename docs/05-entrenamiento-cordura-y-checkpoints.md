# 05. Entrenamiento, pruebas de cordura y checkpoints

Al terminar podrás distinguir un micropaso de una actualización del optimizador, comprobar si un modelo memoriza un lote y comparar dos ejecuciones con y sin pausa. También podrás estimar horas de entrenamiento y distinguir qué se ha validado en CPU y qué falta medir en DGX Spark.

*Referencias locales del laboratorio:*
- `referencias/LLMs-from-scratch/ch05/01_main-chapter-code/ch05.ipynb` (Sebastian Raschka, rev. `5c08640`). Secciones 5.2 y 5.4 sobre el bucle y el guardado del modelo y del optimizador. Consulta también `ch05/10_llm-training-speed/README.md` para comparar optimizaciones en un entorno concreto.
- `referencias/IABD-PIA-notebooks/UD5/UD5_05_curvas_regularizacion_y_retrollamadas.ipynb` y `referencias/IABD-PIA-notebooks/UD5/UD5_08_depuracion_y_puesta_en_servicio.ipynb` (Rafa Sala, rev. `2ba9813`). Diagnóstico de curvas, depuración y reproducibilidad.

> **Cómo trabajar esta lección:** lee primero teoría y ejemplo resuelto sin ejecutar código; después revisa [src/llm_lab/training.py](../src/llm_lab/training.py) y [src/llm_lab/sanity.py](../src/llm_lab/sanity.py), ejecuta la práctica en CPU y repasa la lista de verificación pendiente para DGX Spark.

## Teoría

### 1. Anatomía del bucle de entrenamiento y acumulación de gradientes

En la [lección 04](04-bloque-transformer-y-gpt.md) vimos cómo MiniGPT calcula los *logits*. Aprender consiste en cambiar los parámetros para que aumente la probabilidad del siguiente token real. Recupera las ventanas de la [lección 02](02-tokenizacion-y-ventanas.md). Si `x = [10, 11, 12, 13]`, el objetivo es `y = [11, 12, 13, 14]`. Al construirlos a partir de la misma secuencia mantenemos la relación entre cada contexto y su continuación.

Un **microlote** contiene `B` secuencias de `T` posiciones. Un **micropaso** calcula y acumula gradientes para un microlote. Un **paso del optimizador** modifica los pesos una vez. En [training.py](../src/llm_lab/training.py) se sigue este orden.

1. Llama a `optimizer.zero_grad(set_to_none=True)` antes de empezar el grupo para limpiar los gradientes anteriores.
2. Calcula `logits = model(x)`. Hay `V` puntuaciones por posición y la forma es `(B, T, V)`.
3. Calcula `loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))`. Cada una de las `B × T` filas se compara con su objetivo. La función recibe los logits y calcula la pérdida media de la [lección 01](01-generacion-y-entropia-cruzada.md). Interrumpe el proceso si `torch.isfinite(loss)` da falso.
4. Ejecuta `(loss / grad_accum_steps).backward()`. Repite los pasos 2–4 con el siguiente microlote hasta completar el grupo.
5. Con `clip_grad_norm_(model.parameters(), 1.0)` limitamos la norma global de los gradientes acumulados. Si supera el umbral, se reduce su magnitud conservando la dirección.
6. `optimizer.step()` actualiza los pesos. AdamW mantiene medias móviles del gradiente y de su cuadrado y aplica el decaimiento de pesos por separado. Limpia los gradientes para el grupo siguiente.

#### Acumulación de gradientes

Con una sola GPU y microlotes iguales, sin relleno ni objetivos ignorados, el número de tokens por actualización es

```text
tokens por paso = micro_batch_size × context_length × grad_accum_steps
```

![Cuatro microlotes de ocho secuencias de 512 tokens aportan gradientes a una sola actualización de AdamW. Cada pérdida se divide entre cuatro antes de retropropagar.](img/05-acumulacion.svg)

Cada microlote aporta `8 × 512 = 4.096` predicciones. Mantenemos los mismos pesos mientras acumulamos cuatro contribuciones. Recortamos la norma una sola vez, justo antes de actualizar los pesos con las `16.384` predicciones. Si borráramos los gradientes después de cada micropaso, solo quedaría la última contribución.

En este laboratorio conviene usar un número de microlotes divisible por `grad_accum_steps`. El bucle también actualiza al terminar un grupo incompleto y sigue dividiendo por el tamaño previsto. Si quedaran dos microlotes de cuatro, aportarían la mitad del gradiente medio que les correspondería. Con longitudes variables o enmascarado de objetivos hay que ponderar por el número de tokens evaluados.

### 2. «Errores que no dan error» y las 5 pruebas de cordura

Antes de interpretar una curva de pérdida, verifica que el modelo aprende la tarea prevista. Cada prueba responde a una pregunta distinta. Puedes revisar las funciones en [sanity.py](../src/llm_lab/sanity.py) y sus usos en [test_sanity.py](../tests/test_sanity.py).

| Prueba | Qué comprobar | Qué revisar si falla |
|---|---|---|
| 1. Causalidad | Al cambiar tokens futuros, los logits anteriores se mantienen dentro de la tolerancia con el modelo en evaluación. | La máscara, el eje temporal y los índices. |
| 2. Pérdida inicial | Si las predicciones son casi uniformes, la pérdida media se aproxima a `ln(V)`. | El tamaño del vocabulario, la escala inicial y los objetivos. |
| 3. Memorización de un lote | Al repetir un lote pequeño con objetivos compatibles, la pérdida debe bajar claramente. | Los gradientes, la tasa de aprendizaje y la actualización de pesos. |
| 4. Ida y vuelta del tokenizador | Recuperar tildes, `ñ`, saltos de línea, indentación y marcas especiales. | La normalización, la codificación y los IDs reservados. |
| 5. Reanudación | Comparar pesos y pérdidas de un recorrido continuo y otro interrumpido en el mismo entorno. | El estado del optimizador, la posición de los datos y la aleatoriedad. |

La batería usa ejemplos pequeños y tokenizadores de prueba. Antes del piloto repite estas comprobaciones con el modelo, el tokenizador y los datos del experimento. Un resultado `skipped` identifica una comprobación pendiente.

### 3. Checkpoints reanudables: qué debe guardarse

Un **checkpoint** es una instantánea del entrenamiento. Guárdala justo después de actualizar los pesos y antes de empezar el siguiente grupo. Si interrumpieras la acumulación a mitad del grupo, también tendrías que conservar los gradientes pendientes y la posición dentro del grupo.

![Una ejecución entrena 40 pasos seguidos. Otra guarda al terminar el 20, restaura el estado y ejecuta los pasos 21 a 40. Al final se comparan las pérdidas y los pesos.](img/05-reanudacion.svg)

Sigue las dos filas del diagrama. Al terminar el paso 20 ya hemos usado los lotes con índices 0 a 19. En la práctica A, `data_index = 20` indica que el siguiente lote es el de índice 20. Si solo leyeras la pérdida final, podrías pasar por alto una diferencia en los pesos. Por eso compararemos ambos resultados.

Para reanudar un GPT con AdamW hay que conservar cinco grupos de información.

1. **Modelo.** `model.state_dict()` guarda los pesos y los demás tensores persistentes.
2. **Optimizador.** `optimizer.state_dict()` conserva los momentos y el contador de actualización. Si usas un planificador de tasa o un escalador de gradientes, conserva también sus estados.
3. **Progreso y datos.** Guarda el paso del optimizador, la posición del siguiente microlote y el orden del muestreo. Con acumulación, los dos contadores avanzan a ritmos distintos.
4. **Aleatoriedad.** Recupera los estados de Python, PyTorch en CPU y las GPU utilizadas. Incluye otros generadores si intervienen en el muestreo.
5. **Configuración y procedencia.** Vincula la configuración, el tokenizador, la revisión del código y el manifiesto de datos. El ejemplo PyTorch guarda la configuración del modelo. Los demás artefactos deben registrarse junto al checkpoint.

El modelo de la parte A usa descenso de gradiente sin momentos, una lista fija y una inicialización aleatoria que solo ocurre al principio. Por eso basta un JSON pequeño. Para comparar ejecuciones de PyTorch, fija además el entorno y registra la tolerancia. La [guía de reproducibilidad de PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) explica cómo pueden afectar la plataforma y las operaciones no deterministas.

### 4. Optimizaciones PyTorch en DGX Spark, señales de parada y presupuesto

Para saber qué mejora el rendimiento, parte de una configuración de referencia y cambia una opción por vez. Mantén constantes el modelo, los datos, el número de tokens y el método de medición. Anota el tiempo de calentamiento por separado.

| Cambio | Qué medir |
|---|---|
| [Precisión mixta BF16](https://docs.pytorch.org/docs/stable/amp.html) | `autocast` selecciona la precisión de cada operación. Comprueba qué se activa y mide el pico de memoria. Los parámetros pueden seguir en FP32. |
| [Atención SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | Compara con la máscara manual. La implementación elegida depende del dispositivo y de las entradas. Comprueba causalidad y rendimiento. |
| [AdamW fusionado](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) | Compara el coste de la actualización con `fused=True` y con el optimizador de referencia. |
| `torch.compile` | Separa el tiempo de compilación del rendimiento una vez estabilizado el bucle. |
| Acumulación | Compara memoria y tokens/s manteniendo fijo el número de tokens por actualización. |

**Detén la ejecución y revisa los registros** si la pérdida diverge, aparece `NaN` o `Inf`, falta memoria, empeora la validación, se detecta contaminación entre particiones o se agota el presupuesto. Ante una pérdida no finita, comprueba los datos, la precisión, la tasa de aprendizaje y la norma del gradiente. Ante un problema de memoria, reduce el microlote y vuelve a calcular la acumulación.

### Ejemplo resuelto de presupuesto

Supongamos que una prueba con el perfil [TinyStories Spark](../configs/tinystories-spark.yaml) alcanza `25.000 tokens/s`. Esta cifra es hipotética. Los 50 pasos de prueba del perfil sirven para medir el rendimiento. El objetivo completo es de 200 millones de tokens.

1. Con ocho secuencias de 512 tokens y cuatro micropasos obtenemos `8 × 512 × 4 = 16.384` tokens por actualización.
2. Para alcanzar el objetivo con lotes completos redondeamos hacia arriba. Tras `12.207` pasos llevamos `199.999.488` tokens y faltan `512`. Con `12.208` pasos llegamos a `200.015.872` tokens.
3. Aplicamos `horas = tokens / (tokens_por_segundo × 3.600)`. Para 200 millones obtenemos `200.000.000 / (25.000 × 3.600) ≈ 2,22 h`, unas 2 h 13 min.

Para Tech ES, con 5.000 millones de tokens a `10.000 tokens/s`, obtenemos `138,89 h` (5,79 días). Si supera el límite aprobado, hay que revisar el presupuesto y el [perfil de contingencia](../configs/tech-es-contingency-spark.yaml) antes de empezar. Añade a la estimación los tiempos de validación y guardado si los has excluido al medir el rendimiento.

## Práctica en Python

### Requisitos

- Python 3.10 o posterior y una terminal abierta en la raíz del repositorio. Usa `python3 --version` en macOS o Linux y `py -3 --version` en Windows.
- La parte A usa la biblioteca estándar en CPU y el paquete local. La parte B requiere el [entorno con PyTorch](../code/README.md). El portátil sirve para ensayar el procedimiento y el DGX Spark para comprobar el entorno de destino.

### Parte A. Entrenar y reanudar un modelo de bigramas en CPU

**Archivo ya preparado:** [code/fase1/05_entrenar_cordura_demo.py](../code/fase1/05_entrenar_cordura_demo.py) *(resuelve `src/` automáticamente; también puedes guardarlo aparte como `entrenar_cordura_demo.py` en la raíz del repositorio)*. Repetirás un lote de ocho pares para aislar el efecto de la tasa de aprendizaje. La única transición correcta después del token `7` es `0`. Con ese patrón, cada fila de la tabla tiene un único objetivo.

```python
# entrenar_cordura_demo.py
from pathlib import Path
import tempfile

from llm_lab.sanity import check_loss_near_baseline, expected_initial_loss
from llm_lab.training import (
    effective_batch_tokens,
    estimate_training_hours,
    train_pure_python_with_resume,
)

# Vocabulario V=8 y un patrón determinista: 0->1, 1->2, ..., 6->7, 7->0
V = 8
lr = 2.0
patron = [(i, (i + 1) % V) for i in range(V)]
lotes = [patron for _ in range(40)]  # 40 pasos sobre el mismo lote

# 1. Ejecución continua de 40 pasos
continua = train_pure_python_with_resume(lotes, vocab_size=V, lr=lr, seed=42)
baseline = expected_initial_loss(V)
cerca_azar, _ = check_loss_near_baseline(continua["initial_loss"], vocab_size=V)
print(f"Referencia uniforme ln({V}): {baseline:.4f}")
print(f"Pérdida inicial paso 1:       {continua['initial_loss']:.4f} (¿cerca de ln(V)? {cerca_azar})")
print(f"Pérdida antes de actualizar en el paso 40:        {continua['final_loss']:.4f} (sobreajuste en un lote)")

# 2. Ejecución pausada en el paso 20, guardada en checkpoint y reanudada hasta el 40
with tempfile.TemporaryDirectory() as tmp:
    ckpt = Path(tmp) / "ckpt_step20.json"
    train_pure_python_with_resume(
        lotes, vocab_size=V, lr=lr, seed=42, checkpoint_path=ckpt, stop_after_step=20
    )
    reanudada = train_pure_python_with_resume(
        lotes, vocab_size=V, lr=lr, seed=42, resume_from=ckpt
    )

diff_perdida = abs(continua["final_loss"] - reanudada["final_loss"])
diff_pesos = max(
    abs(a - b)
    for row_a, row_b in zip(continua["model"].logits, reanudada["model"].logits)
    for a, b in zip(row_a, row_b)
)
assert continua["history"] == reanudada["history"]
assert diff_pesos == 0.0
print("\nParidad tras reanudar en paso 20 -> 40:")
print(f"  Diferencia en pérdida final: {diff_perdida:.8f}")
print(f"  Diferencia máxima en pesos:  {diff_pesos:.8f}")

# 3. Cálculo de batch efectivo y estimación de presupuesto
batch_tok = effective_batch_tokens(micro_batch_size=8, context_length=512, grad_accum_steps=4)
horas_a = estimate_training_hours(target_tokens=200_000_000, tokens_per_sec=25_000)
horas_c = estimate_training_hours(target_tokens=5_000_000_000, tokens_per_sec=10_000)
print(f"\nBatch efectivo (8 x 512 x 4):  {batch_tok:,} tokens/paso")
print(f"TinyStories 200M a 25k tok/s:  {horas_a:.2f} h")
print(f"Tech ES 5000M a 10k tok/s:     {horas_c:.2f} h ({horas_c / 24:.2f} días)")
```

### Cómo funciona cada pieza del código

1. **`TinyBigramNeuralLM`** usa una tabla de `8 × 8` puntuaciones. Como en la lección 00, el último ID determina la fila. Ahora aprendemos sus valores por descenso de gradiente. Para cada par acumulamos `(probabilidades - objetivo_one_hot) / 8`, donde el objetivo tiene un uno en la posición correcta y ceros en las demás. La función calcula la pérdida antes de modificar los pesos. Por eso `final_loss` corresponde al cálculo del paso 40 y los pesos devueltos ya incluyen esa actualización.
2. **`stop_after_step=20` y `resume_from=ckpt`** permiten comparar dos recorridos. El JSON contiene el modelo, los contadores, el historial y la configuración del ejemplo. La función recupera la tabla y la posición. Le pasamos de nuevo los mismos lotes y la misma `lr`. El directorio temporal se borra al salir de `with`.
3. **`effective_batch_tokens` y `estimate_training_hours`** calculan el lote efectivo y la duración a partir de las cifras hipotéticas del ejemplo. Los 40 pasos en CPU corresponden al modelo de bigramas y tienen su propia tasa de aprendizaje.

### Ejecución y resultado esperado (Parte A — CPU)

Desde la raíz del repositorio:

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase1/05_entrenar_cordura_demo.py
  # Si lo creaste aparte: PYTHONPATH=src python3 entrenar_cordura_demo.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase1/05_entrenar_cordura_demo.py
  # Si lo creaste aparte: $env:PYTHONPATH="src"; py -3 entrenar_cordura_demo.py
  ```
- **Docker (CPU portátil; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/05_entrenar_cordura_demo.py
  ```

Resultado esperado:

```text
Referencia uniforme ln(8): 2.0794
Pérdida inicial paso 1:       2.0852 (¿cerca de ln(V)? True)
Pérdida antes de actualizar en el paso 40:        0.1237 (sobreajuste en un lote)

Paridad tras reanudar en paso 20 -> 40:
  Diferencia en pérdida final: 0.00000000
  Diferencia máxima en pesos:  0.00000000

Batch efectivo (8 x 512 x 4):  16,384 tokens/paso
TinyStories 200M a 25k tok/s:  2.22 h
Tech ES 5000M a 10k tok/s:     138.89 h (5.79 días)
```

La pérdida inicial `2.0852` está cerca de la referencia uniforme `ln(8) ≈ 2.0794`. La ligera diferencia procede de los valores iniciales aleatorios. La pérdida del paso 40 baja a `0.1237` sobre el mismo lote. Para comprobar generalización haría falta evaluar datos independientes.

Las diferencias impresas son cero a ocho decimales. Las dos instrucciones `assert` verifican también el historial completo y la igualdad de los pesos sin redondear. Esta comprobación usa los pesos del modelo de bigramas y su actualización determinista.

### Parte B. Entrenar MiniGPT en 20 pasos y comprobar el paso 21

Esta parte necesita PyTorch 2.4 o posterior. Si todavía tienes que preparar el entorno, sigue los [pasos de instalación del laboratorio](../code/README.md). En un equipo con CPU puedes ensayar el flujo con el perfil [TinyStories de demostración](../configs/tinystories-cpu-demo.yaml). En el DGX Spark usa el contenedor NGC del laboratorio y verifica CUDA antes de continuar. El perfil pequeño sirve para aislar fallos del bucle. Las cifras de esta prueba solo describen ese perfil y el dispositivo indicado.

#### 1. Comprobar el entorno y las pruebas

Desde la raíz, ejecuta las dos órdenes siguientes. En Windows con PowerShell sustituye `python3` por `py -3`.

```bash
python3 scripts/check_env.py
python3 -m unittest discover -s tests -v
```

Revisa el espacio libre y la memoria disponible. En el Spark mide también la temperatura y la memoria unificada. Revisa las validaciones pendientes que enumera el diagnóstico. Verifica que PyTorch detecte CUDA dentro del contenedor. Si falla una prueba, revisa el fallo antes de entrenar. Si se omite una por falta de PyTorch, puedes completar la parte A y volver aquí con el entorno preparado.

#### 2. Preparar las ventanas y guardar el estado

**Archivo ya preparado:** [code/fase1/05_smoke_gpt.py](../code/fase1/05_smoke_gpt.py) *(resuelve `src/` automáticamente; también puedes guardarlo aparte como `smoke_gpt.py` en la raíz)*. Usamos dos secuencias por microlote y generamos `T + 1` IDs por secuencia. Los datos son sintéticos y están destinados a comprobar dimensiones, pérdida finita, actualización y guardado. El último lote queda reservado para la reanudación. Los 20 pasos usan `grad_accum_steps=1`.

```python
# smoke_gpt.py
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from llm_lab.config import load_yaml
from llm_lab.gpt import GPTConfig, build_torch_gpt
from llm_lab.training import load_torch_checkpoint, run_torch_smoke_train

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = GPTConfig.from_yaml_config(load_yaml('configs/tinystories-cpu-demo.yaml'))
model = build_torch_gpt(cfg)
batches = []
for _ in range(21):
    ids = torch.randint(0, cfg.vocab_size, (2, cfg.context_length + 1))
    batches.append((ids[:, :-1], ids[:, 1:]))

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "paso20.pt"
    stats = run_torch_smoke_train(
        model, batches[:20], device=device, grad_accum_steps=1,
        use_bf16=(device == "cuda"), use_fused_adamw=(device == "cuda"),
        checkpoint_path=path,
    )
    print("Dispositivo:", device)
    for key in ("optimizer_steps", "tokens_seen", "tokens_per_sec", "initial_loss",
                "final_loss", "bf16_active", "peak_cuda_memory_mb"):
        print(key, stats[key])

    # Restaurar el modelo y AdamW antes de procesar el siguiente lote.
    restored = build_torch_gpt(cfg).to(device)
    optimizer = torch.optim.AdamW(restored.parameters())
    state = load_torch_checkpoint(path, restored, optimizer, map_location="cpu")
    assert state["step"] == state["data_index"] == 20
    assert stats["tokens_seen"] == 20 * 2 * cfg.context_length
    assert optimizer.state
    for original, loaded in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(original, loaded, rtol=0, atol=0)

    x, y = batches[state["data_index"]]
    restored.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=stats["bf16_active"]):
        logits = restored(x.to(device))
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.to(device).reshape(-1))
    if not torch.isfinite(loss):
        raise RuntimeError("Pérdida no finita al reanudar")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(restored.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    assert any(not torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
    print("Paso reanudado:", state["step"] + 1, "Pérdida:", loss.item())
```

La [documentación de `torch.load`](https://docs.pytorch.org/docs/stable/generated/torch.load.html) explica las precauciones al deserializar datos. El ejemplo carga su propio archivo desde un directorio temporal. El [cargador local](../src/llm_lab/training.py) usa `weights_only=False` para recuperar también el estado de Python. Utiliza únicamente checkpoints propios o de procedencia verificada. Al terminar el programa se elimina el directorio temporal. Para conservar el archivo en el Spark, usa una ruta nueva dentro de `checkpoints/` y registra su ubicación junto con la semilla y la configuración.

#### 3. Ejecutar e interpretar las medidas

Elige el entorno con PyTorch que corresponda (ver [docker/README.md](../docker/README.md)):

- **Portátil con `.venv` único (macOS / Linux):**
  ```bash
  source .venv/bin/activate
  python3 code/fase1/05_smoke_gpt.py
  # Si lo creaste aparte: PYTHONPATH=src python3 smoke_gpt.py
  ```
- **Portátil con `.venv` único (Windows PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  py -3 code/fase1/05_smoke_gpt.py
  # Si lo creaste aparte: $env:PYTHONPATH = "src"; py -3 smoke_gpt.py
  ```
- **Docker (CPU portátil, sin instalar PyTorch en el host):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/05_smoke_gpt.py
  ```
- **Docker en NVIDIA DGX Spark (GB10, `aarch64`, CUDA + BF16):**
  ```bash
  docker compose -f docker/docker-compose.yml --profile spark run --rm spark python3 code/fase1/05_smoke_gpt.py
  ```

Comprueba que figuran **20 actualizaciones y 5.120 tokens** para el perfil de 128 posiciones. El programa comprueba que los pesos cargados coinciden, recupera el estado de AdamW y realiza **el paso 21** con el lote siguiente. El cálculo de rendimiento cubre los 20 pasos iniciales. La carga y la actualización adicional quedan fuera de ese tiempo.

Con objetivos desplazados sobre IDs aleatorios, una pérdida cercana a `ln(4096) ≈ 8.318` es plausible. Puede fluctuar entre lotes. La prueba de memorización usa un lote fijo aparte. En CPU se espera `bf16_active=False` y `peak_cuda_memory_mb=None`. En CUDA registra el pico de memoria asignada por PyTorch en MiB y contrástalo con la memoria del sistema. El modelo duplicado para revisar la carga se crea después de la medición.

**Cómo interpretar el paso 21.** El checkpoint registra `step = 20` y `data_index = 20` porque aquí cada microlote produce una actualización. Con cuatro micropasos por actualización, esos mismos 20 microlotes darían `step = 5` y `data_index = 20`. Para saber qué datos leer, usa el segundo contador. En el ejemplo se conservan las 21 ventanas en memoria. Si cerraras Python, tendrías que reconstruirlas o guardarlas en el mismo orden.

El paso 21 demuestra que el optimizador restaurado puede actualizar el modelo. Para medir la paridad de MiniGPT, compara además ese paso con el de una ejecución sin pausa usando las mismas ventanas y la misma semilla. Los dos recorridos de la parte A sí se comparan directamente.

#### 4. Qué falta para cerrar la fase 1 en Spark

- Guarda los resultados de `check_env.py`, la batería completa y la reanudación con CUDA activa. Compara los resultados con [las pruebas de entrenamiento](../tests/test_training.py).
- Usa el perfil del experimento y el tokenizador real para las cinco comprobaciones previas al piloto. Verifica la paridad con los mismos datos, semilla y configuración.
- Mide las variantes de precisión, atención, optimizador, compilación y acumulación, con calentamiento y un límite de tiempo y disco aprobado. Registra el pico de memoria, los tokens/s, la pérdida y cualquier incidencia. Usa esa medición para revisar el presupuesto antes de pasar a un piloto.

### Ejercicio de tasas de aprendizaje y presupuesto

Puedes resolver este ejercicio al terminar la parte A. Trabaja sobre una copia para conservar la referencia con `lr = 2.0`.

1. **Antes de ejecutar**, predice qué ocurrirá con las pérdidas del segundo paso y del paso 40 si cambias la tasa `lr` de `2.0` a `0.05` y después a `50.0`. Mantén la semilla y los 40 pasos.
2. Modifica `lr = 2.0` y repite el programa para cada tasa. Añade `print(continua["history"][1])` después de la ejecución continua para observar el segundo paso. Compara las tres tasas y verifica la paridad en cada caso. Explica por qué repetir estos ocho pares facilita la memorización.
3. Calcula con `estimate_training_hours` cuánto tardaría [Generalista ES](../configs/generalista-es-spark.yaml) en procesar `1.500.000.000` tokens a `18.000 tokens/s`. Indica qué tiempos faltan si has medido únicamente el bucle.
4. Ejecuta las pruebas con `python3 -m unittest discover -s tests -v` o `py -3 -m unittest discover -s tests -v` en Windows. Anota qué pruebas se han ejecutado y cuáles requieren otro entorno.

<details>
<summary>Comprobación del ejercicio (abrir solo después de hacer tus cálculos)</summary>

| Tasa de aprendizaje | Pérdida del paso 2 | Pérdida del paso 40 |
|---:|---:|---:|
| `0.05` | `2.0797` | `1.8782` |
| `2.0` | `1.8697` | `0.1237` |
| `50.0` | `0.0134` | `0.0029` |

Las tres ejecuciones parten de `2.0852`. Con `lr = 0.05` el cambio es pequeño. Con `lr = 50.0` la primera actualización ya favorece mucho al objetivo de cada fila. Cada ID tiene una única continuación y volvemos a mostrar siempre los mismos pares. Este resultado depende de la tarea y del modelo. En MiniGPT habrá que elegir la tasa observando la estabilidad y la pérdida de validación.

Para Generalista ES, `1.500.000.000 / (18.000 × 3.600) ≈ 23,15 horas`. Añade el tiempo de compilación, validación y checkpoints si se ha medido solo el entrenamiento.

</details>

### Evidencia de aprendizaje

Guarda la salida de la parte A, la tabla con tus predicciones y resultados para las tres tasas, el presupuesto de Generalista ES y el resumen de pruebas. Explica qué cinco grupos de información necesita una reanudación con AdamW y por qué el ejemplo de bigramas puede usar un estado más sencillo.

Si haces la parte B, registra el dispositivo, la versión de Python y PyTorch, la semilla, el perfil, los pasos, los tokens, las pérdidas, los tokens/s y la comprobación del paso 21. En el Spark añade memoria, temperatura y validaciones pendientes. Indica si el checkpoint era temporal o dónde se conserva.

## Cierre de la fase 1 y paso a la fase 2

Las lecciones 00 a 05 conectan el cálculo de probabilidades con la arquitectura de un GPT y su entrenamiento. La parte A permite verificar la reanudación del modelo de bigramas. La parte B comprueba la ejecución de MiniGPT con datos sintéticos. El cierre en DGX Spark requiere las mediciones del entorno de destino que recoge la [planificación](../PLANIFICACION.md).

En la lección 06 de la [hoja de ruta](RUTA.md) entrenaremos un tokenizador BPE solo con los textos de entrenamiento de TinyStories y prepararemos los datos por particiones.
