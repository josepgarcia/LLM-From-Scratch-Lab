# 04. Bloque Transformer y arquitectura GPT mínima

Al terminar esta lección podrás seguir un bloque Transformer desde la entrada hasta sus dos sumas residuales, explicar qué posiciones mezcla la atención y qué transforma la MLP, y calcular cuántos parámetros ahorras al compartir pesos. En Python comprobarás la forma de la salida y el efecto de modificar un token futuro.

*Referencias locales del laboratorio:*
- `referencias/LLMs-from-scratch/ch04/01_main-chapter-code/ch04.ipynb` (Sebastian Raschka, rev. `5c08640`): secciones `4.1` a `4.7` (`LayerNorm`, `GELU` y `FeedForward`, conexiones residuales, `TransformerBlock`, `GPTModel`, *weight tying* y `generate_text_simple`).
- `referencias/IABD-PIA-notebooks/UD5/UD5_01_tensores_y_capas.ipynb` y `referencias/IABD-PIA-notebooks/UD5/UD5_02_una_red_desde_cero.ipynb` (Rafa Sala, rev. `2ba9813`): conteo manual de parámetros en capas densas y por qué dos capas lineales sin activación no lineal colapsan en una sola matriz `W1 @ W2`.

> **Cómo trabajar esta lección:** lee primero teoría y ejemplo resuelto sin ejecutar código; después revisa [src/llm_lab/gpt.py](../src/llm_lab/gpt.py) y ejecuta [la práctica de GPT](../code/fase1/04_gpt_demo.py); por último responde el ejercicio antes de abrir la comprobación.

## Teoría

### 1. Normalización de capa (`LayerNorm`)

En la [lección 03](03-embeddings-y-atencion-causal.md), cada posición recibió un vector de contexto. Al apilar bloques, las magnitudes de esos vectores pueden variar mucho. **LayerNorm** calcula la media y la varianza de las `d_model` características de una posición. Repite el cálculo para cada token de cada secuencia sin mezclar posiciones ni ejemplos del lote.

$$\mathrm{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$$

En el programa, el vector `[2, 4, 6, 8]` tiene media `5` y varianza `(9 + 1 + 1 + 9) / 4 = 5`. Restamos la media y dividimos por `sqrt(5 + 0.00001)`. El resultado tiene media cero y varianza `5 / 5.00001 ≈ 0.999998`. El término `ε` evita dividir por cero. Si todas las componentes fueran iguales, el vector centrado sería cero y su varianza también.

Después aplicamos una escala `γ` y un desplazamiento `β` por componente. Empiezan en uno y cero, respectivamente. Son `2 × d_model` parámetros entrenables por normalización. Al aprender estos valores, la media y la varianza de la salida pueden cambiar. Puedes contrastar la fórmula con [LayerNorm de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html).

### 2. Red feed-forward (MLP) y activación `GELU`

La atención causal de la lección 03 combina información de las posiciones visibles. Los pesos de esa combinación dependen de la entrada. La **MLP** (*multilayer perceptron*) transforma las características de cada posición por separado. Todas las posiciones usan los mismos pesos.

En `MiniGPT`, cada vector se expande a cuatro veces su tamaño y vuelve a su dimensión original. Solo cambia el último eje. Llamamos `B` al tamaño del lote, `T` al número de tokens de la ventana y `d` a `d_model`.

```text
(B, T, d) → Linear → (B, T, 4d) → GELU → (B, T, 4d) → Linear → (B, T, d)
```

¿Por qué intercalar una activación? Si encadenamos dos capas densas, `(x @ W1 + b1) @ W2 + b2` equivale a una sola capa con matriz `W1 @ W2` y sesgo `b1 @ W2 + b2`. Al introducir una función no lineal entre ambas, la MLP puede aprender transformaciones que una sola capa afín no puede representar.

**ReLU** devuelve cero para cualquier entrada negativa. **GELU** suaviza la transición alrededor de cero. Por ejemplo, para `x = -0.5` obtenemos `0.000` con ReLU y aproximadamente `-0.154` con la aproximación de GELU mediante `tanh` que usa el laboratorio.

### 3. Conexiones residuales (*shortcut connections*)

Una **conexión residual** suma la entrada de una subcapa a la transformación calculada por esa subcapa. Si la transformación devuelve cero, la suma recupera la entrada intacta. Esta ruta directa también permite que parte del gradiente vuelva a las capas anteriores sin pasar por la transformación.

El bloque de [gpt.py](../src/llm_lab/gpt.py) usa **Pre-Norm** porque normaliza la entrada de cada rama antes de aplicar la atención o la MLP. Durante el entrenamiento, `Dropout` puede anular componentes de la rama transformada. Con `dropout=0` la deja intacta.

```text
h   = x + Dropout(MultiHeadAttention(LayerNorm(x)))
out = h + Dropout(FeedForward(LayerNorm(h)))
```

![En la primera suma se añade x a la atención causal de x normalizada. En la segunda se añade h a la MLP de h normalizada. Las dos sumas conservan las dimensiones.](img/04-bloque-pre-norm.svg)

Lee primero la fila superior y lleva su resultado `h` al inicio de la fila inferior. Las flechas superiores muestran qué vector llega directamente a cada suma. El dibujo omite el *dropout* porque en la práctica vale cero. Cada bloque conserva la forma `(B, T, d_model)` y tiene sus propios parámetros.

Puedes comprobar las dos sumas con un solo token. Si su entrada es `x = [1.0, 0.2]` y la rama de atención aporta `[0.3, -0.1]`, queda `h = [1.3, 0.1]`. Si la MLP aporta `[-0.2, 0.4]`, obtenemos `out = [1.1, 0.5]`. Estos valores ilustran las sumas. En la práctica calcularemos las aportaciones de ambas ramas a partir de las matrices.

### 4. Ensamblado del GPT mínimo y *weight tying*

El [MiniGPT del laboratorio](../src/llm_lab/gpt.py) recibe una matriz de IDs de forma `(B, T)`. Si el vocabulario tiene `V` tokens y la dimensión de cada vector es `d`, el recorrido de una ventana es el siguiente.

1. Sumamos los embeddings de token y posición y aplicamos *dropout*. Obtenemos `(B, T, d)`.
2. Pasamos por `n_layers` bloques y aplicamos una última `LayerNorm`. El resultado `H` conserva la forma `(B, T, d)`.
3. La cabeza de salida `out_head` produce los **logits** de forma `(B, T, V)`. En la posición `t` hay una puntuación por cada posible continuación. En la ventana completa de la lección 02 calculamos la pérdida con los objetivos desplazados de todas las posiciones. Para generar, usamos la última posición de cada secuencia.

Con **pesos compartidos** (*weight tying*), el modelo consulta la matriz `E = tok_emb.weight` al entrar y reutiliza sus filas al salir. La operación `out_head.weight = tok_emb.weight` hace que las dos capas compartan un único parámetro matricial.

![La matriz E de 8.192 filas y 384 columnas sirve para buscar el vector de cada ID y para calcular los logits con H por E transpuesta.](img/04-pesos-compartidos.svg)

En el perfil TinyStories de la figura, la fila `i` aporta las 384 componentes del token `i` en la entrada. En la salida, el producto escalar del contexto con esa misma fila da la puntuación del token `i`. Al contar los parámetros, sumamos la matriz una sola vez. La tabla de posiciones sigue siendo independiente.

Antes de entrenar, `generate(...)` puede producir IDs y la pérdida suele aproximarse a `ln(V)` si las probabilidades son casi uniformes. En la lección 05 comprobaremos esa referencia. Para exportar un modelo habrá que verificar por separado la arquitectura, el tokenizador y la paridad de generación, como recoge la [planificación](../PLANIFICACION.md).

### Ejemplo resuelto: contar los parámetros de un GPT

Apliquemos las fórmulas exactas (verificadas con `count_gpt_parameters` en [src/llm_lab/gpt.py](../src/llm_lab/gpt.py)) a **TinyStories (`configs/tinystories-spark.yaml`)**: `V = 8.192`, `context_length = 512`, `d_model = 384`, `n_layers = 6`, `n_heads = 6`, `qkv_bias = False`, `tie_weights = True`.

| Componente | Fórmula | Parámetros |
|---|---|---:|
| Embeddings de token (`tok_emb`) | `8.192 × 384` | `3.145.728` |
| Embeddings de posición (`pos_emb`) | `512 × 384` | `196.608` |
| Atención por bloque (`W_q, W_k, W_v, W_o`) | `4 × 384²` | `589.824` |
| MLP por bloque (`384 → 1536 → 384` con sesgos) | `(384×1536 + 1536) + (1536×384 + 384)` | `1.181.568` |
| 2 × `LayerNorm` por bloque (`scale` + `shift`) | `2 × (2 × 384)` | `1.536` |
| **Total 6 bloques** | `6 × 1.772.928` | `10.637.568` |
| `LayerNorm` final | `2 × 384` | `768` |
| Cabeza de salida (`out_head` con *weight tying*) | compartida con `tok_emb` | `0` |
| **Total con *weight tying*** | | **`13.980.672` (~14,0 M)** |
| *(Total sin weight tying)* | `+ 3.145.728` | *`17.126.400` (~17,1 M)* |

La MLP suma `8d² + 5d` parámetros al incluir sus dos sesgos. Con `d = 384` representa algo más del doble de los `4d²` de la atención sin sesgos. Las seis cabezas reparten las columnas de cada proyección, así que el recuento ya las incluye.

Al compartir pesos ahorramos `3.145.728 / 17.126.400 ≈ 18,37 %` del modelo sin compartir. El cálculo usa la capacidad completa de la tabla de posiciones, incluso si una ventana concreta tiene menos de 512 tokens.

## Práctica en Python

### Requisitos

- Python 3.10 o posterior. Comprueba la versión con `python3 --version` en macOS o Linux y con `py -3 --version` en Windows.
- Abre la terminal en la raíz del repositorio. La práctica funciona en CPU con la biblioteca estándar, el paquete local y los perfiles de `configs/`. Las pruebas adicionales de `MiniGPT` requieren PyTorch.

### Código: normalización, GELU, bloque Transformer y conteo de parámetros

**Archivo de la práctica** [code/fase1/04_gpt_demo.py](../code/fase1/04_gpt_demo.py). Ejecútalo desde la raíz. El bloque siguiente muestra las operaciones de la práctica. Si lo copias como `gpt_demo.py`, utiliza las órdenes para la copia local.

```python
# gpt_demo.py
from llm_lab.config import load_yaml
from llm_lab.gpt import (
    GPTConfig,
    count_gpt_parameters,
    gelu_scalar,
    layer_norm_1d,
    pure_python_transformer_block,
)

# 1. LayerNorm sin escala ni desplazamiento aprendidos
vec = [2.0, 4.0, 6.0, 8.0]
normed = layer_norm_1d(vec)
media = sum(normed) / len(normed)
varianza = sum((v - media) ** 2 for v in normed) / len(normed)
print("LayerNorm:", [round(v, 3) for v in normed])
print(f"  media={media:.6f}, varianza={varianza:.6f}")

# 2. Comparación ReLU vs GELU en valores negativos y positivos
print("\nComparación ReLU vs GELU:")
for val in (-2.0, -1.0, -0.5, 0.0, 1.0, 2.0):
    relu_val = max(0.0, val)
    gelu_val = gelu_scalar(val)
    print(f"  x={val:5.1f} -> ReLU={relu_val:6.3f} | GELU={gelu_val:6.3f}")

# 3. Un bloque Transformer completo (Pre-Norm + atención causal + MLP GELU + residual)
x = [[1.0, 0.2], [0.1, 1.0], [-0.4, 0.7]]  # T=3 tokens, d_model=2
w_q = [[0.8, 0.1], [-0.2, 0.9]]
w_k = [[0.7, -0.3], [0.3, 0.8]]
w_v = [[0.5, 0.2], [-0.1, 0.6]]
w_o = [[0.6, 0.0], [0.0, 0.6]]
w_fc1 = [[0.5, -0.4, 0.3, 0.2], [-0.2, 0.6, 0.4, -0.5]]  # expansión mini 2 -> 4
w_fc2 = [[0.3, -0.2], [0.2, 0.4], [-0.1, 0.3], [0.4, 0.1]]

out = pure_python_transformer_block(x, w_q, w_k, w_v, w_o, w_fc1, w_fc2)
x_futuro = [x[0], x[1], [9.0, -9.0]]
out_futuro = pure_python_transformer_block(x_futuro, w_q, w_k, w_v, w_o, w_fc1, w_fc2)
fuga_pos0 = max(abs(a - b) for a, b in zip(out[0], out_futuro[0]))
print(f"\nForma entrada: ({len(x)}, {len(x[0])}) -> Forma salida: ({len(out)}, {len(out[0])})")
print("Salida bloque Transformer:", [[round(v, 3) for v in row] for row in out])
print(f"Cambio en pos=0 al alterar pos=2 (fuga causal): {fuga_pos0:.6f}")

# 4. Presupuesto real de parámetros desde los perfiles YAML del laboratorio
print("\nRecuento exacto de parámetros:")
for ruta in ("configs/tinystories-cpu-demo.yaml", "configs/tinystories-spark.yaml"):
    cfg = GPTConfig.from_yaml_config(load_yaml(ruta))
    stats = count_gpt_parameters(cfg)
    print(
        f"  {ruta}: {stats['total']:,} con weight tying "
        f"({stats['total_without_tying']:,} sin tying)"
    )

gpt2_small = GPTConfig(
    vocab_size=50257, context_length=1024, d_model=768,
    n_layers=12, n_heads=12, qkv_bias=True, tie_weights=True,
)
stats_gpt2 = count_gpt_parameters(gpt2_small)
print(
    f"  MiniGPT (qkv_bias=True): {stats_gpt2['total']:,} con tying "
    f"({stats_gpt2['total_without_tying']:,} sin tying)"
)
```

### Cómo funciona cada pieza del código

1. **`layer_norm_1d(vec)`:** resta la media del vector y divide por `sqrt(var + 1e-5)`. Comprobamos en salida que la media queda en `0.000000` y la varianza muy cerca de `1.000000`.
2. **`gelu_scalar(x)`:** implementa la aproximación mediante *tanh* de GPT-2 (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`). Observa cómo en `x = -0.5` `ReLU` vale `0.000`, mientras que `GELU` conserva un pequeño valor negativo suave (`-0.154`).
3. **`pure_python_transformer_block`** reproduce las dos sumas residuales con una cabeza, sin sesgos ni *dropout*. Para poder hacer las cuentas a mano, el ejemplo usa `2 → 4 → 2`. La MLP de `build_torch_gpt` usa `d → 4d → d`. Al cambiar la posición 2, las posiciones 0 y 1 deberían conservar sus salidas porque la máscara bloquea el futuro y las demás operaciones trabajan por posición.
4. **`GPTConfig.from_yaml_config`** obtiene las dimensiones del perfil y **`count_gpt_parameters`** calcula los parámetros de esta implementación. El campo `target_params` es una meta orientativa. Para estimar la memoria de los pesos multiplica el total por los bytes que ocupa cada parámetro.

### Ejecución y resultado esperado

Desde la raíz del repositorio:

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase1/04_gpt_demo.py
  # Si lo creaste aparte: PYTHONPATH=src python3 gpt_demo.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase1/04_gpt_demo.py
  # Si lo creaste aparte: $env:PYTHONPATH="src"; py -3 gpt_demo.py
  ```
- **Docker (CPU portátil; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/04_gpt_demo.py
  ```

Resultado esperado:

```text
LayerNorm: [-1.342, -0.447, 0.447, 1.342]
  media=0.000000, varianza=0.999998

Comparación ReLU vs GELU:
  x= -2.0 -> ReLU= 0.000 | GELU=-0.045
  x= -1.0 -> ReLU= 0.000 | GELU=-0.159
  x= -0.5 -> ReLU= 0.000 | GELU=-0.154
  x=  0.0 -> ReLU= 0.000 | GELU= 0.000
  x=  1.0 -> ReLU= 1.000 | GELU= 0.841
  x=  2.0 -> ReLU= 2.000 | GELU= 1.955

Forma entrada: (3, 2) -> Forma salida: (3, 2)
Salida bloque Transformer: [[1.704, -0.17], [-0.115, 1.542], [-0.661, 1.273]]
Cambio en pos=0 al alterar pos=2 (fuga causal): 0.000000

Recuento exacto de parámetros:
  configs/tinystories-cpu-demo.yaml: 1,331,968 con weight tying (1,856,256 sin tying)
  configs/tinystories-spark.yaml: 13,980,672 con weight tying (17,126,400 sin tying)
  MiniGPT (qkv_bias=True): 124,439,808 con tying (163,037,184 sin tying)
```

Comprueba la salida del bloque. El vector de la primera posición cambia respecto a la entrada, pero sigue teniendo dos componentes. Alterar la última posición deja intacta la primera. La [prueba de causalidad del bloque](../tests/test_gpt.py) también compara la posición 1.

**Por qué varía el recuento respecto a Raschka.** El último ejemplo usa las dimensiones de GPT-2 pequeño. El cuaderno de referencia obtiene `124.412.160` parámetros con pesos compartidos frente a los `124.439.808` del laboratorio. En [attention.py](../src/llm_lab/attention.py), `qkv_bias=True` activa los sesgos de las cuatro proyecciones de atención, incluida la salida. El cuaderno de Raschka desactiva los sesgos de consulta, clave y valor y conserva el de salida. La diferencia es `12 × 3 × 768 = 27.648` parámetros. El ahorro por compartir la matriz sigue siendo `50.257 × 768 = 38.597.376` en ambos casos.

### Ejercicio de recuento y memoria

1. **Antes de ejecutar**, predice si en `configs/tinystories-cpu-demo.yaml` (`d_model=128`, `n_layers=4`, `V=4096`) pesan más los **embeddings** (`tok_emb + pos_emb`) o los **4 bloques Transformer** (`all_blocks`).
2. En una copia del programa, añade `print(stats)` dentro del bucle de los dos perfiles, justo después de `stats = count_gpt_parameters(cfg)`. Calcula `100 * (stats["tok_emb"] + stats["pos_emb"]) / stats["total"]` y `100 * stats["all_blocks"] / stats["total"]`. ¿Qué capa explica el porcentaje que falta antes de redondear?
3. Calcula el espacio que ocupan todos los pesos del **modelo con la matriz compartida** de `tinystories-spark` en FP32 (4 bytes por parámetro) y BF16 (2 bytes por parámetro). Usa `1 MB = 1.000.000 bytes`. Explica qué memoria adicional necesita el entrenamiento.
4. Ejecuta las pruebas desde la raíz con `python3 -m unittest discover -s tests -p test_gpt.py -v` o, en Windows, `py -3 -m unittest discover -s tests -p test_gpt.py -v`. Deben pasar las cinco pruebas de Python. La comprobación de MiniGPT se omite si falta PyTorch.

<details>
<summary>Comprobación del ejercicio (abrir solo después de hacer tus cálculos)</summary>


- En `cpu-demo` predominan los bloques. Los embeddings suman `540.672` parámetros (40,6 %) y los cuatro bloques `791.040` (59,4 %). La normalización final añade `256`.
- En `spark`, los embeddings suman `3.342.336` (23,9 %), los bloques `10.637.568` (76,1 %) y la normalización final `768`. Los porcentajes están redondeados.
- Los `13.980.672` parámetros ocupan `55.922.688` bytes en FP32 y `27.961.344` en BF16, unos 55,9 MB y 28,0 MB. El entrenamiento necesita además activaciones, gradientes y estado del optimizador.

</details>

### Evidencia de aprendizaje

Guarda tu predicción, la salida de `04_gpt_demo.py`, los porcentajes de ambos perfiles y el cálculo de memoria. Explica en 4–6 líneas cómo se conserva la forma al sumar cada rama, qué hacen `LayerNorm` y `GELU` y por qué compartir la matriz ahorra parámetros.

## Del GPT sin entrenar al bucle de entrenamiento

En la [lección 05](05-entrenamiento-cordura-y-checkpoints.md) volveremos al modelo de bigramas para comprobar las actualizaciones y la reanudación. Después usaremos este MiniGPT en una prueba corta con PyTorch.
