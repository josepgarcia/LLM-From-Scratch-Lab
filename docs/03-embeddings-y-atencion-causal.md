# 03. Embeddings y atención causal

Al terminar esta lección podrás calcular cómo una cabeza de atención combina los tokens de una ventana, explicar qué aporta la posición y comprobar qué ocurre al cambiar los tokens futuros. También podrás calcular las dimensiones y los parámetros de una capa de atención multicabeza.

*Referencias locales del laboratorio*

- En `referencias/LLMs-from-scratch/` (Sebastian Raschka, rev. `5c08640`), consulta `ch02/01_main-chapter-code/ch02.ipynb` (secciones 2.7 y 2.8 sobre embeddings) y `ch03/01_main-chapter-code/ch03.ipynb` (secciones 3.3 a 3.6 sobre autoatención, máscara y cabezas).
- En `referencias/IABD-PIA-notebooks/` (Rafa Sala, rev. `2ba9813`), puedes repasar el producto matricial en `UD3/UD3_02_numpy_algebra_lineal_y_rendimiento.ipynb` y las dimensiones y los parámetros de las capas en `UD5/UD5_01_tensores_y_capas.ipynb`.

> Sigue el cálculo de «gato» en el ejemplo resuelto y localiza su fila al ejecutar `atencion_demo.py`. En el ejercicio, predice qué cambiará antes de probar cada variante.

## Teoría

### 1. De los IDs a los vectores de entrada

En la [lección 02](02-tokenizacion-y-ventanas.md) construimos una entrada `x` y sus objetivos `y`. En la frase «el gato y el perro», la entrada contiene «el gato y el» y los objetivos son «gato y el perro». Durante el entrenamiento procesamos las cuatro posiciones en paralelo. ¿Cómo impedimos que la posición de «gato» consulte la respuesta «y», que ya aparece en la entrada?

Antes de resolverlo, necesitamos representar cada token. Un ID indica qué fila consultar en una tabla de vectores entrenables llamada **tabla de embeddings**. Si el vocabulario tiene `vocab_size` entradas y cada vector contiene `d_model` componentes, la tabla tiene forma `(vocab_size, d_model)`. El entrenamiento ajusta los vectores para reducir la pérdida de predicción que estudiamos en la [lección 01](01-generacion-y-entropia-cruzada.md).

Las dos apariciones de «el» comparten la misma fila. Para indicar dónde aparece cada una, en esta práctica sumamos el vector del token y el de su posición. Usamos índices que empiezan en cero.

```text
X[p] = token_table[token_ids[p]] + pos_table[p]
```

| Posición | Token | ID | Vector del token | Vector de posición | Entrada `X[p]` |
|---:|---|---:|---|---|---|
| 0 | el | 0 | `[1.0, 0.0]` | `[0.0, 0.1]` | `[1.0, 0.1]` |
| 1 | gato | 1 | `[0.0, 1.0]` | `[0.1, 0.0]` | `[0.1, 1.0]` |
| 2 | y | 3 | `[-0.5, 0.5]` | `[0.2, -0.1]` | `[-0.3, 0.4]` |
| 3 | el | 0 | `[1.0, 0.0]` | `[0.3, 0.2]` | `[1.3, 0.2]` |

Esta técnica se llama **posición absoluta aprendida**. La tabla posicional tiene una fila por posición hasta el límite de contexto. En esta práctica fijamos todos los números a mano para poder reproducir el cálculo.

Una ventana de `T` tokens produce una matriz `X` de forma `(T, d_model)`. Al agrupar `B` ventanas, usamos la convención `(B, T, d_model)`. En el ejemplo trabajamos con una sola ventana y omitimos el eje del lote.

### 2. Consultas, claves y valores

La **autoatención** construye un vector de contexto por posición. Cada token participa en tres operaciones. Para verlas, multiplica la misma entrada `X` por tres matrices de parámetros distintas. El operador `@` representa el producto matricial.

| Proyección | Cálculo | Función |
|---|---|---|
| Consulta (*query*) | `Q = X @ W_q` | Define qué busca cada posición. |
| Clave (*key*) | `K = X @ W_k` | Permite calcular la afinidad con cada consulta. |
| Valor (*value*) | `V = X @ W_v` | Aporta el contenido que se combinará en la salida. |

Por cada posición `i` comparamos su consulta con las claves de las posiciones `j`. La puntuación es el producto escalar dividido por la raíz cuadrada del número de componentes de cada clave, `d_k`. La transpuesta de `K` coloca las claves en columnas.

$$S = \frac{QK^\top}{\sqrt{d_k}}$$

Si `Q` y `K` tienen forma `(T, d_k)`, el producto da una matriz `(T, T)`. **La fila indica quién consulta y la columna indica a quién consulta.** La celda `S[1, 2]` mide la afinidad de «gato» con «y».

¿Por qué escalamos? Un producto escalar suma `d_k` productos. Si esos términos son independientes, de media cero y varianza uno, la suma tiene varianza `d_k`. Dividir por la raíz de `d_k` devuelve la varianza a uno bajo esas condiciones. Así reducimos el riesgo de que, al aumentar la dimensión, unas pocas puntuaciones dominen el reparto de pesos desde el inicio del entrenamiento.

### 3. Máscara causal y pesos de atención

Para predecir desde `i`, el modelo puede consultar las posiciones `j <= i`, incluida la actual. La **máscara causal** sustituye por `-inf` las puntuaciones futuras, es decir, las que están por encima de la diagonal. Después aplicamos *softmax* a cada fila. Esta función calcula la exponencial de cada puntuación y la divide por la suma de las exponenciales de la fila.

$$A_{ij} = \frac{\exp(S_{ij}^{\text{enmascarada}})}{\sum_{r=0}^{T-1} \exp(S_{ir}^{\text{enmascarada}})}$$

Como la exponencial de menos infinito vale cero, las posiciones futuras quedan fuera tanto del numerador como de la suma del denominador. Cada fila de `A` reparte todo el peso entre las posiciones visibles.

![Matriz de atención de «el gato y el». Las posiciones futuras tienen peso cero. La fila de «gato» asigna 0.318 al primer «el» y 0.682 a «gato».](img/03-mascara-causal.svg)

Lee la fila resaltada de izquierda a derecha. «Gato» puede consultar el primer «el» y su propia posición. Las dos columnas siguientes quedan a cero. La última fila puede consultar las cuatro posiciones. Los pesos se muestran con tres decimales.

Prueba con dos puntuaciones iguales a cero, una visible y una futura. Con máscara, `softmax([0, -inf]) = [1, 0]`. Si primero calculas `softmax([0, 0]) = [0.5, 0.5]` y después anulas el segundo peso, queda `[0.5, 0]`. Para recuperar una suma de uno tendrías que volver a normalizar los pesos visibles.

Por último calculamos **`Z = A @ V`**. Cada fila de `Z` es una suma ponderada de los valores visibles. Los pesos de atención se reparten entre posiciones de la ventana. En la lección 01, las probabilidades del siguiente token se repartían entre las entradas del vocabulario. Para obtener esas probabilidades a partir del contexto aún falta la capa de salida del GPT.

![La entrada X se proyecta en Q, K y V. Q y K producen las puntuaciones. La máscara causal y softmax las convierten en pesos A que se aplican a V para obtener Z.](img/03-calculo-atencion.svg)

Sigue la rama de los valores `V`. Mientras las consultas y las claves determinan cuánto peso recibe cada posición, los valores aportan el contenido que se combina en `Z`.

### 4. Atención multicabeza y coste

Una capa de **atención multicabeza** (*Multi-Head Attention*, MHA) reparte las columnas de cada proyección entre `n_heads` cabezas. En nuestra implementación, `d_model` debe ser divisible por `n_heads`. Cada cabeza dispone de `head_dim = d_model // n_heads` componentes para sus consultas, claves y valores, y calcula sus propios pesos.

Por ejemplo, con `d_model = 384` y seis cabezas, cada una trabaja con 64 componentes. Para cada una de las tres proyecciones pasamos de `(B, T, 384)` a `(B, 6, T, 64)`. Tras la atención, concatenamos las salidas de las seis cabezas hasta recuperar `(B, T, 384)` y aplicamos la proyección de salida `W_o`.

Las cuatro matrices `W_q`, `W_k`, `W_v` y `W_o` tienen forma `(d_model, d_model)`. Por tanto, en esta capa **sin sesgos** hay `4 × d_model²` parámetros. Si mantenemos fijo `d_model` y cambiamos el número de cabezas, repartimos las mismas columnas entre ellas. La demostración en Python calcula una sola cabeza hasta `Z`. La función de recuento incluye también `W_o`.

La atención densa compara cada consulta con las claves visibles. Para una cabeza causal hay `T × (T + 1) / 2` pares permitidos. La versión manual calcula una matriz completa de `T × T` y después aplica la máscara. Si duplicamos `T`, cuadruplicamos las entradas de esa matriz y el trabajo de calcular los productos escalares a dimensión fija.

### Ejemplo resuelto con la segunda fila del programa

Seguimos la posición `i = 1` de «el gato y el». El objetivo es «y». Para calcular el contexto de «gato» solo podemos consultar «el» y «gato».

**Paso 1. Proyectar.** Tomamos `X[1] = [0.1, 1.0]` y las matrices del programa. La primera componente de la consulta es `0.1 × 1.0 + 1.0 × (-0.3) = -0.2`. La segunda es `0.1 × 0.2 + 1.0 × 1.0 = 1.02`. Por tanto, `Q[1] = [-0.2, 1.02]`.

**Paso 2. Calcular las afinidades.** Para la primera clave obtenemos `K[0] = [0.84, -0.11]`. El producto escalar es `(-0.2) × 0.84 + 1.02 × (-0.11) = -0.2802`. Repetimos el cálculo con cada clave y dividimos por `sqrt(2)`.

| Columna `j` | Clave `K[j]` | Producto escalar | Puntuación escalada | Tras la máscara |
|---:|---|---:|---:|---:|
| 0 | `[0.84, -0.11]` | `-0.2802` | `-0.198` | `-0.198` |
| 1 | `[0.48, 0.88]` | `0.8016` | `0.567` | `0.567` |
| 2 | `[-0.08, 0.42]` | `0.4444` | `0.314` | `-inf` |
| 3 | `[1.12, -0.08]` | `-0.3056` | `-0.216` | `-inf` |

**Paso 3. Normalizar.** Para calcular *softmax* restamos el máximo de la fila a todas las puntuaciones. Así evitamos exponenciales demasiado grandes y conservamos las proporciones. La fila queda aproximadamente en `[-0.765, 0, -inf, -inf]`. Sus exponenciales son `[0.465, 1, 0, 0]` tras redondear. Al dividir por su suma resulta `[0.318, 0.682, 0, 0]` aproximadamente.

**Paso 4. Combinar valores.** En este ejemplo `W_v` es la matriz identidad, así que cada valor coincide con su entrada. Calculamos el contexto con los pesos originales. Aquí mostramos los pesos con seis decimales y el resultado con tres.

```text
Z[1] ≈ 0.317573 × [1.0, 0.1] + 0.682427 × [0.1, 1.0]
     ≈ [0.386, 0.714]
```

La versión manual calcula la puntuación de «y» y la máscara le asigna peso cero. Su valor queda fuera de la mezcla que usaremos para predecir «y».

## Práctica en Python

### Requisitos

- Python 3.10 o posterior. Comprueba la versión con `python3 --version` en macOS o Linux y con `py -3 --version` en Windows.
- Abre la terminal en la raíz del repositorio, donde están `src/`, `tests/` y `pyproject.toml`. El programa usa la biblioteca estándar y [attention.py](../src/llm_lab/attention.py) en CPU. PyTorch es opcional para la prueba multicabeza.

### Código para calcular la atención causal

**Archivo ya preparado:** [code/fase1/03_atencion_demo.py](../code/fase1/03_atencion_demo.py) *(resuelve `src/` automáticamente; también puedes guardarlo aparte como `atencion_demo.py` en la raíz del repositorio)*. Los valores de las tablas y de las matrices son los del ejemplo resuelto.

```python
# atencion_demo.py
from llm_lab.attention import (
    causal_self_attention_step,
    check_no_future_leakage_pure_python,
    count_attention_params,
    embed_tokens_and_positions,
)

# Vocabulario diminuto: 0="el", 1="gato", 2="perro", 3="y"
vocab = {0: "el", 1: "gato", 2: "perro", 3: "y"}
token_ids = [0, 1, 3, 0]  # "el gato y el" (el token 0 se repite en pos 0 y pos 3)

# Cuatro tokens de vocabulario, cuatro posiciones y dos componentes por vector
token_table = [
    [1.0, 0.0],   # 0: "el"
    [0.0, 1.0],   # 1: "gato"
    [0.5, 0.5],   # 2: "perro"
    [-0.5, 0.5],  # 3: "y"
]
pos_table = [
    [0.0, 0.1],   # pos 0
    [0.1, 0.0],   # pos 1
    [0.2, -0.1],  # pos 2
    [0.3, 0.2],   # pos 3
]

x = embed_tokens_and_positions(token_ids, token_table, pos_table)
print("Embeddings (token + posición):")
for pos, (tid, vec) in enumerate(zip(token_ids, x)):
    print(f"  pos={pos} ({vocab[tid]:>6}): {[round(v, 3) for v in vec]}")

# Proyecciones Q, K, V de forma (d_model=2, d_k=2)
w_q = [[1.0, 0.2], [-0.3, 1.0]]
w_k = [[0.8, -0.2], [0.4, 0.9]]
w_v = [[1.0, 0.0], [0.0, 1.0]]

contexto, pesos = causal_self_attention_step(x, w_q, w_k, w_v, causal=True)
print("\nMatriz de pesos de atención causal (cada fila suma 1.0):")
for pos, fila in enumerate(pesos):
    redondeada = [round(w, 3) for w in fila]
    print(f"  pos={pos}: {redondeada}  (suma={sum(fila):.3f})")

print("\nVectores de contexto resultantes:")
for pos, vec in enumerate(contexto):
    print(f"  Z[{pos}]: {[round(v, 3) for v in vec]}")

# Comprobación empírica de fuga del futuro (cortando en pos=2)
diff_causal = check_no_future_leakage_pure_python(x, w_q, w_k, w_v, cut=2, causal=True)
diff_sin_mascara = check_no_future_leakage_pure_python(x, w_q, w_k, w_v, cut=2, causal=False)
print(f"\nCambio máximo en pos<2 al alterar el futuro (causal=True):  {diff_causal:.6f}")
print(f"Cambio máximo en pos<2 al alterar el futuro (causal=False): {diff_sin_mascara:.6f}")

# Parámetros de una capa MHA sin sesgos para dos tamaños del laboratorio
for nombre, d_model in (("TinyStories (384)", 384), ("Generalista ES (768)", 768)):
    print(f"Parámetros MHA en {nombre}: {count_attention_params(d_model):,}")
```

### Cómo leer el programa

1. **`embed_tokens_and_positions`** suma las dos filas que corresponden al ID y a la posición. `enumerate` numera las posiciones y `zip` empareja cada ID con su vector.
2. **`causal_self_attention_step`** devuelve dos matrices. `contexto` contiene los vectores `Z` y `pesos` contiene la matriz `A`. El programa redondea solo al imprimir, así que `sum(fila)` usa los pesos originales.
3. **`check_no_future_leakage_pure_python`** calcula el contexto dos veces. En la segunda ejecución suma `5.0` a cada componente de las entradas desde `cut` en adelante. Devuelve la mayor diferencia absoluta entre las componentes de las salidas anteriores al corte. Con `cut=2` cambia las posiciones 2 y 3 y compara las salidas 0 y 1.
4. **`count_attention_params`** cuenta las cuatro proyecciones de una capa multicabeza. Usamos las dimensiones de los perfiles de [TinyStories](../configs/tinystories-spark.yaml) y [Generalista ES](../configs/generalista-es-spark.yaml).

**Ampliación opcional con PyTorch**

En `attention.py`, `build_torch_multihead_attention` ofrece dos formas de aplicar la causalidad. La vía manual usa una máscara triangular registrada mediante `register_buffer`. Así la máscara se mueve con el módulo al cambiar de dispositivo y queda fuera de los parámetros entrenables. La otra vía usa `scaled_dot_product_attention` (SDPA) con `is_causal=True` cuando está disponible. PyTorch elige la implementación según los datos y el dispositivo. FlashAttention es una de las opciones posibles. Consulta la [referencia de SDPA de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

### Ejecución y resultado esperado

Si usas el script del repositorio (`code/fase1/03_atencion_demo.py`), añade `src/` automáticamente al `sys.path`. Si lo guardaste aparte como `atencion_demo.py`, pasa `PYTHONPATH=src`. Ejecuta desde la raíz del repositorio:

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase1/03_atencion_demo.py
  # Si lo creaste aparte: PYTHONPATH=src python3 atencion_demo.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase1/03_atencion_demo.py
  # Si lo creaste aparte: $env:PYTHONPATH = "src"; py -3 atencion_demo.py
  ```
- **Docker (CPU portátil; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/03_atencion_demo.py
  ```

Resultado esperado:

```text
Embeddings (token + posición):
  pos=0 (    el): [1.0, 0.1]
  pos=1 (  gato): [0.1, 1.0]
  pos=2 (     y): [-0.3, 0.4]
  pos=3 (    el): [1.3, 0.2]

Matriz de pesos de atención causal (cada fila suma 1.0):
  pos=0: [1.0, 0.0, 0.0, 0.0]  (suma=1.000)
  pos=1: [0.318, 0.682, 0.0, 0.0]  (suma=1.000)
  pos=2: [0.256, 0.362, 0.382, 0.0]  (suma=1.000)
  pos=3: [0.261, 0.263, 0.139, 0.337]  (suma=1.000)

Vectores de contexto resultantes:
  Z[0]: [1.0, 0.1]
  Z[1]: [0.386, 0.714]
  Z[2]: [0.178, 0.54]
  Z[3]: [0.684, 0.412]

Cambio máximo en pos<2 al alterar el futuro (causal=True):  0.000000
Cambio máximo en pos<2 al alterar el futuro (causal=False): 5.069198
Parámetros MHA en TinyStories (384): 589,824
Parámetros MHA en Generalista ES (768): 2,359,296
```

### Cómo interpretar el resultado

Compara las dos filas de «el». Ambas consultan la fila `0` de la tabla de tokens. Al sumar la posición obtenemos `[1.0, 0.1]` y `[1.3, 0.2]`. Además, el primer «el» solo puede consultarse a sí mismo y el último puede consultar la ventana completa.

En la fila de «gato» aparecen los pesos `[0.318, 0.682, 0.0, 0.0]` y el contexto `[0.386, 0.714]` del ejemplo resuelto. Las filas impresas pueden sumar unas milésimas más o menos que uno por el redondeo.

La prueba con máscara da `0.000000` y el control sin máscara da `5.069198`. El control confirma que la perturbación elegida sí puede afectar a las posiciones anteriores cuando se permite consultar el futuro. La magnitud del cambio depende de los valores del ejemplo.

### Ejercicio de posición, causalidad y parámetros

1. **Antes de ejecutar**, predice qué ocurrirá al poner a cero la tabla de posiciones. Compara los dos «el» primero en la entrada y después en el contexto. ¿Qué posiciones puede consultar cada uno con máscara? ¿Qué ocurrirá si además quitas la máscara?
2. Añade el siguiente fragmento al final de `atencion_demo.py`. Ejecuta el programa de nuevo. Compara cada variante con la salida inicial e identifica qué cambio produce cada una.

```python
pos_cero = [[0.0, 0.0] for _ in token_ids]
x_cero = embed_tokens_and_positions(token_ids, token_table, pos_cero)

variantes = [
    ("A cero", x_cero, True),
    ("Activas", x, False),
    ("A cero", x_cero, False),
]
for posiciones, entradas, causal in variantes:
    z, a = causal_self_attention_step(entradas, w_q, w_k, w_v, causal=causal)
    print(f"Posiciones={posiciones}, causal={causal}")
    print("  Entradas de «el»:", entradas[0], entradas[3])
    print("  Contextos de «el»:", [round(v, 3) for v in z[0]], [round(v, 3) for v in z[3]])
    print("  Peso de «gato» sobre la posición futura 2:", round(a[1][2], 3))
```

3. Consulta el [perfil de Tech ES](../configs/tech-es-spark.yaml). Calcula a mano la dimensión de cada cabeza y el número de parámetros de las cuatro proyecciones sin sesgos para una capa y para las 24 capas del perfil. Añade `print(count_attention_params(1024))` al final del programa y comprueba el resultado por capa.
4. Ejecuta las [pruebas de atención](../tests/test_attention.py) desde la raíz del repositorio. En macOS o Linux usa `python3 -m unittest discover -s tests -p test_attention.py -v`. En Windows usa `py -3 -m unittest discover -s tests -p test_attention.py -v`. Las cinco pruebas de Python deben pasar. Si falta PyTorch, la sexta aparecerá como `skipped`. Esa prueba compara la vía manual con la vía SDPA y comprueba el efecto de alterar las entradas futuras.

<details>
<summary>Comprobación del ejercicio (abrir después de hacer las predicciones)</summary>

| Posiciones | Máscara causal | `Z[0]` | `Z[3]` | Peso `A[1, 2]` |
|---|---|---|---|---:|
| Activas | Sí | `[1.0, 0.1]` | `[0.684, 0.412]` | `0.000` |
| A cero | Sí | `[1.0, 0.0]` | `[0.503, 0.337]` | `0.000` |
| Activas | No | `[0.662, 0.409]` | `[0.684, 0.412]` | `0.288` |
| A cero | No | `[0.503, 0.337]` | `[0.503, 0.337]` | `0.325` |

Con las posiciones a cero, ambas entradas de «el» valen `[1.0, 0.0]`. Con la máscara, la primera consulta ve una sola posición y la última ve cuatro. Al retirar también la máscara, ambas consultas son iguales y tienen acceso a las mismas claves y valores. Por eso coinciden sus contextos.

Con las posiciones activas, retirar la máscara da a «gato» acceso a su propio objetivo «y» con peso `0.288`. La última posición conserva su contexto porque ya podía consultar la ventana completa.

Para Tech ES, cada cabeza tiene `1024 // 16 = 64` componentes. Las proyecciones de una capa suman `4 × 1024² = 4.194.304` parámetros. En 24 capas suman `100.663.296`. El cálculo incluye exclusivamente las cuatro matrices de atención de cada capa del ejemplo.

</details>

### Evidencia de aprendizaje

Guarda en tus notas las predicciones iniciales, la salida de las variantes, el cálculo de parámetros y el resultado de las pruebas. En 4–6 líneas, explica qué aporta la posición, cómo impide la máscara que «gato» vea su objetivo, por qué escalamos el producto escalar y qué ocurre con el número de puntuaciones al duplicar `T`.

## De la atención al bloque Transformer

La atención combina los valores mediante una suma ponderada. Los pesos dependen de la entrada a través de las consultas, las claves y *softmax*, por lo que la operación completa es no lineal.

En la [lección 04 (Bloque Transformer y arquitectura GPT mínima)](04-bloque-transformer-y-gpt.md) incorporaremos la atención a un bloque Transformer con normalización, conexiones residuales y una red neuronal que procesa cada posición por separado. Después ensamblaremos los bloques para construir el GPT mínimo.
