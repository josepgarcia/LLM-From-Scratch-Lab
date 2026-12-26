# 02. Tokenización y ventanas de contexto

Al terminar esta lección podrás convertir texto en identificadores numéricos, comprobar qué información conserva cada tokenizador y construir pares de entrada y objetivo `(x, y)` para predecir el siguiente token. También podrás calcular cuántas ventanas completas caben en una secuencia y cómo cambia su solapamiento al variar el paso (`stride`).

*Referencias locales del laboratorio*

- `referencias/LLMs-from-scratch/ch02/01_main-chapter-code/ch02.ipynb` (Sebastian Raschka, rev. `5c08640`). Secciones `2.2` a `2.6` sobre tokenización, vocabulario, tokens especiales, BPE y ventanas deslizantes. El cuaderno `ch02/04_bonus_dataloader-intuition/dataloader-intuition.ipynb` desarrolla el ejemplo de las ventanas.
- `referencias/IABD-PIA-notebooks/UD1/UD1_02_estructuras_datos.ipynb` (Rafa Sala, rev. `2ba9813`). Repaso opcional de cortes de listas (`lista[inicio:fin:paso]`) y diccionarios.

> Lee primero la teoría y el ejemplo resuelto. Después revisa [windows.py](../src/llm_lab/windows.py) y ejecuta `ventanas_demo.py`. En el ejercicio, calcula a mano los resultados antes de comprobarlos con Python.

## Teoría

### Del texto a los identificadores

En la [lección 01](01-generacion-y-entropia-cruzada.md), `vocabulario.index(siguiente)` localizaba una palabra para consultar su probabilidad. Ahora usaremos ese índice como **identificador de token** o **ID**. Si `gato` ocupa la posición `5` de la lista, lo representamos con el entero `5`. El significado del ID depende del vocabulario y de su orden.

Un **tokenizador** decide cómo dividir el texto y cómo representar cada fragmento. En el laboratorio usaremos dos operaciones.

- `encode(texto)` devuelve una lista de IDs.
- `decode(ids)` reconstruye el texto a partir de esos IDs.

La prueba de **ida y vuelta** (*roundtrip*) consiste en comprobar si `decode(encode(texto)) == texto`. Para que se cumpla, el tokenizador debe conservar también los espacios, los saltos de línea y la puntuación.

### Palabras, bytes y BPE

**Por palabras y puntuación.** Nuestro `SimpleTokenizer` separa las palabras y ciertos signos de puntuación, descarta los espacios en blanco y asigna un ID a cada fragmento distinto. Si dos palabras desconocidas acaban con el mismo ID, al decodificar ya no podemos distinguirlas. Incluso con todas las palabras conocidas, `"el gato"` y `"el  gato"` producen la misma secuencia.

**Por bytes UTF-8.** Nuestro `ByteTokenizer` usa los 256 valores posibles de un byte (`0..255`). Por ejemplo, `"n"` se codifica como `[110]` y `"ñ"` como `[195, 177]`. Al decodificar la secuencia completa recuperamos el texto original. Una ventana que corte la `ñ` entre sus dos bytes puede contener una secuencia UTF-8 incompleta. En ese caso, para inspeccionarla conviene mirar los IDs o reunir los bytes del carácter antes de decodificar.

![La n se representa con el byte 110. La ñ necesita los bytes 195 y 177. Si una ventana termina en 195, falta el segundo byte para reconstruir la ñ.](img/02-bytes-utf8.svg)

La línea discontinua marca un posible límite de ventana. Si los bytes de la `ñ` quedan repartidos entre dos ventanas contiguas, reúne `195` y `177` en ese orden antes de reconstruir el carácter.

**Por subpalabras con BPE** (*Byte Pair Encoding*). Durante el entrenamiento del tokenizador, BPE aprende a fusionar pares frecuentes de unidades contiguas. Por ejemplo, una fusión de `e` y `n` permite representar `en` con un solo ID. Un BPE que conserva los 256 bytes como base puede representar palabras nuevas combinando fragmentos aprendidos y bytes sueltos. Cada fusión añade una entrada al vocabulario y puede acortar las secuencias. En la fase 2 entrenaremos un BPE solo con los textos de entrenamiento.

### Tokens especiales

Podemos reservar IDs para marcar la estructura de los ejemplos. Cada tokenizador define qué marcas reconoce y cómo se incorporan al texto.

- **`<|bos|>`** marca el comienzo de una secuencia.
- **`<|eos|>`** señala el final de un documento. Al concatenar dos cuentos, indica dónde termina el primero. Para impedir que el segundo consulte el primero también hay que separar los ejemplos o restringir la atención.
- **`<|pad|>`** permite igualar las longitudes de los ejemplos de un lote. Al entrenar se excluyen del cálculo de la pérdida las posiciones de relleno.
- **`<|unk|>`** representa una unidad desconocida. Nuestro tokenizador por palabras lo usa para los fragmentos ausentes del vocabulario. El de bytes cubre cualquier texto codificable en UTF-8.
- **`<|system|>`, `<|user|>`, `<|assistant|>` y `<|end_turn|>`** identifican los roles y el final de cada turno. Los perfiles de [Generalista ES](../configs/generalista-es-spark.yaml) y [Tech ES](../configs/tech-es-spark.yaml) reservan estos IDs desde el preentrenamiento. Así podremos reutilizar la misma tabla de vectores de tokens al ajustar el modelo con conversaciones.

### Cómo construir la entrada y el objetivo

En la lección 01, cada par de palabras aportaba una predicción. Ahora agrupamos varias predicciones en una **ventana de contexto**. En un modelo **causal**, cada posición solo puede usar su propio token y los anteriores para predecir el siguiente.

Para construir una ventana de longitud `T` (`context_length`) necesitamos **`T + 1` tokens**. Tomamos dos cortes de la misma secuencia. Recuerda que Python excluye el índice final de un corte.

- La entrada `x = ids[inicio : inicio + T]` contiene los `T` tokens que recibe el modelo.
- El objetivo `y = ids[inicio + 1 : inicio + T + 1]` empieza un token más tarde y contiene las `T` respuestas correctas.

En cada posición `k`, el modelo consulta `x[:k+1]` para predecir `y[k]`. Puedes comprobar la alineación con **`y[:-1] == x[1:]`**. El último objetivo `y[-1]` procede de `ids[inicio + T]` y queda fuera de `x`.

### Cuánto avanza cada ventana

El **paso** (`stride`) indica cuánto aumenta `inicio` entre dos ejemplos. Dentro de cada ventana, los tokens siguen siendo consecutivos. Con `stride=2` avanzamos dos posiciones para empezar la siguiente ventana y leemos todos sus tokens.

- Si `stride < T`, dos entradas consecutivas comparten `T - stride` posiciones. Algunas predicciones se repiten con distinta cantidad de contexto.
- Si `stride == T`, las entradas son contiguas. El último objetivo de una ventana es el primer token de la siguiente entrada.
- Si `stride > T`, quedan huecos entre las entradas y se omiten algunas predicciones.

Con `N = len(ids)`, el mayor inicio posible es `N - T - 1`. Si `N <= T`, faltan tokens para formar una ventana completa y obtenemos cero ejemplos. Si `N > T`, contamos los múltiplos de `stride` desde cero hasta ese límite incluido.

```text
número de ventanas = 1 + (N - T - 1) // stride
```

La división entera `//` cuenta los saltos completos y el `1` incluye la ventana que empieza en cero.

### Ejemplo resuelto

Partimos de ocho IDs y elegimos `T = 4`. Para la primera ventana necesitamos los cinco primeros IDs. Observa cómo el `14` completa los objetivos.

```text
índice      0   1   2   3   4   5   6   7
ids        10  11  12  13  14  15  16  17
x          10  11  12  13
y              11  12  13  14
```

El modelo puede calcular las cuatro predicciones en paralelo durante el entrenamiento. La máscara causal que veremos en la lección 03 limita qué parte de `x` puede consultar cada posición. Por ejemplo, aunque `11` aparece en `x[1]`, queda oculto para la predicción de `y[0]`.

| Posición `k` | Contexto visible `x[:k+1]` | Objetivo `y[k]` |
|---:|---|---:|
| 0 | `[10]` | `11` |
| 1 | `[10, 11]` | `12` |
| 2 | `[10, 11, 12]` | `13` |
| 3 | `[10, 11, 12, 13]` | `14` |

El mayor inicio posible es `8 - 4 - 1 = 3`. Veamos qué inicios alcanzamos con dos pasos distintos.

| Paso | Inicio | Entrada `x` | Objetivo `y` |
|---:|---:|---|---|
| 4 | 0 | `[10, 11, 12, 13]` | `[11, 12, 13, 14]` |
| 2 | 0 | `[10, 11, 12, 13]` | `[11, 12, 13, 14]` |
| 2 | 2 | `[12, 13, 14, 15]` | `[13, 14, 15, 16]` |

Con `stride=4` obtenemos una ventana y con `stride=2`, dos. En ambos casos el siguiente inicio sería `4`. Aunque los cuatro tokens de entrada caben, el último objetivo necesitaría `ids[8]` y la secuencia termina en `ids[7]`.

![Con paso dos, la primera entrada abarca los IDs 10 a 13 y la segunda, del 12 al 15. Los objetivos abarcan del 11 al 14 y del 13 al 16, respectivamente.](img/02-ventanas.svg)

Sigue la columna del ID `12`. En la ventana 0 aparece como tercera entrada y segundo objetivo. En la ventana 1 pasa a ser la primera entrada. El desplazamiento entre `x` e `y` sigue siendo de un token aunque el paso entre ventanas sea de dos.

## Práctica en Python

### Requisitos

- Python 3.10 o posterior, una terminal y un editor de texto. Comprueba la versión con `python3 --version` en macOS o Linux y con `py -3 --version` en Windows.
- Abre la terminal en la raíz del repositorio, donde están `src/`, `tests/` y `pyproject.toml`. La práctica usa la biblioteca estándar y [windows.py](../src/llm_lab/windows.py) en CPU.

### Código para comparar tokenizadores y construir ventanas

**Archivo ya preparado:** [code/fase1/02_ventanas_demo.py](../code/fase1/02_ventanas_demo.py) *(resuelve `src/` automáticamente; también puedes guardarlo aparte como `ventanas_demo.py` en la raíz del repositorio)*.

```python
# ventanas_demo.py
from llm_lab.windows import (
    ByteTokenizer,
    SimpleTokenizer,
    create_sliding_windows,
    describe_causal_targets,
)

corpus = (
    "El niño programa en Python: ¿qué hace una ventana? "
    "¡Predice el siguiente token!\n"
    "def doble(n):\n"
    "    return n * 2\n"
)

# 1. Tokenizador por palabras (pierde saltos de línea, indentación y palabras nuevas)
tok_palabras = SimpleTokenizer.from_text(corpus)
frase_nueva = "El niño programa en Rust.\n    return n * 2"
ids_palabras = tok_palabras.encode(frase_nueva)
print(f"Vocabulario palabras: {tok_palabras.vocab_size}")
print("Roundtrip palabras:", repr(tok_palabras.decode(ids_palabras)))

# 2. Tokenizador por bytes UTF-8 (roundtrip exacto, sin <|unk|>)
tok_bytes = ByteTokenizer(special_tokens=("<|eos|>",))
ids_bytes = tok_bytes.encode(frase_nueva)
print(f"\nVocabulario bytes:    {tok_bytes.vocab_size}")
print(f"Longitud en tokens:   palabras={len(ids_palabras)}, bytes={len(ids_bytes)}")
print("Roundtrip exacto:    ", tok_bytes.decode(ids_bytes) == frase_nueva)
print("IDs de ñ y marca de fin:", tok_bytes.encode("ñ<|eos|>"))

# 3. Ventanas deslizantes sobre una secuencia de ejemplo
ids_corpus = tok_palabras.encode(corpus)
ventanas_sin_solape = create_sliding_windows(ids_corpus, context_length=4, stride=4)
ventanas_con_solape = create_sliding_windows(ids_corpus, context_length=4, stride=2)
print(
    f"\nTokens del corpus: {len(ids_corpus)} | "
    f"ventanas (stride=4): {len(ventanas_sin_solape)} | "
    f"ventanas (stride=2): {len(ventanas_con_solape)}"
)

x0, y0 = ventanas_sin_solape[0]
print(f"\nPrimera ventana: x={x0} -> y={y0}")
for contexto, objetivo in describe_causal_targets(x0, y0):
    ctx_txt = tok_palabras.decode(contexto)
    obj_txt = tok_palabras.decode([objetivo])
    print(f"  {ctx_txt!r} -> {obj_txt!r}")
```

### Cómo funciona cada pieza por dentro

1. **`SimpleTokenizer.from_text(corpus)`** separa palabras y signos, ordena los fragmentos distintos y reserva dos IDs para `<|unk|>` y `<|eos|>`. `str_to_int` permite buscar el ID de cada token e `int_to_str` permite recuperar el token. Usamos el vocabulario del corpus para codificar también la frase nueva.
2. **`ByteTokenizer(special_tokens=("<|eos|>",))`** reserva el ID `256` para la marca de fin. Al encontrar la cadena literal `<|eos|>`, la codifica como un único token. Para el resto del texto utiliza los bytes UTF-8. Si el texto carece de esa marca, `encode` devuelve solo los bytes del texto.
3. **`create_sliding_windows`** usa `range(0, len(ids) - context_length, stride)` para seleccionar inicios. El límite superior queda excluido. En cada inicio crea las dos listas `x` e `y` que calculamos a mano.
4. **`describe_causal_targets`** devuelve los pares `(x[:k+1], y[k])`. El bucle los decodifica para que puedas leer las predicciones. La función muestra qué debería ver cada posición. La máscara del modelo se encargará de aplicar esa restricción.

### Ejecución y resultado esperado

Si usas el script del repositorio (`code/fase1/02_ventanas_demo.py`), añade `src/` automáticamente al `sys.path`. Si lo guardaste aparte como `ventanas_demo.py`, pasa `PYTHONPATH=src`. Ejecuta desde la raíz del repositorio:

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase1/02_ventanas_demo.py
  # Si lo creaste aparte: PYTHONPATH=src python3 ventanas_demo.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase1/02_ventanas_demo.py
  # Si lo creaste aparte: $env:PYTHONPATH = "src"; py -3 ventanas_demo.py
  ```
- **Docker (CPU portátil, sin instalar nada en el host; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/02_ventanas_demo.py
  ```

Resultado esperado:

```text
Vocabulario palabras: 28
Roundtrip palabras: 'El niño programa en <|unk|> <|unk|> return n * 2'

Vocabulario bytes:    257
Longitud en tokens:   palabras=10, bytes=43
Roundtrip exacto:     True
IDs de ñ y marca de fin: [195, 177, 256]

Tokens del corpus: 28 | ventanas (stride=4): 6 | ventanas (stride=2): 12

Primera ventana: x=[7, 16, 17, 13] -> y=[16, 17, 13, 9]
  'El' -> 'niño'
  'El niño' -> 'programa'
  'El niño programa' -> 'en'
  'El niño programa en' -> 'Python'
```

### Cómo interpretar la salida

**Tamaño del vocabulario y longitud del corpus.** El tamaño del vocabulario cuenta los IDs disponibles y la longitud del corpus cuenta las apariciones de los tokens. Aquí los dos valores son `28` por casualidad. El corpus tiene 28 posiciones y 26 tokens distintos porque `:` y `n` aparecen dos veces cada uno. Al añadir las dos marcas reservadas obtenemos 28 entradas de vocabulario. Si repitiéramos el corpus completo, duplicaríamos las posiciones y conservaríamos el vocabulario.

**Fidelidad de la reconstrucción.** `SimpleTokenizer` convierte `Rust` y el punto en dos apariciones de `<|unk|>` porque ambos faltan en el corpus. Además, pierde el salto de línea y los cuatro espacios. `ByteTokenizer` conserva la frase completa en 43 tokens. La frase contiene 42 caracteres y la `ñ` ocupa dos bytes. En la prueba adicional, `195` y `177` representan la `ñ`, y `256` representa la marca completa `<|eos|>`.

**Predicciones de la primera ventana.** El ID `7` corresponde a `El` y el `16`, a `niño`. La primera predicción usa `El` para anticipar `niño`. La última utiliza cuatro tokens para anticipar `Python`. Con `stride=4` caben seis ventanas completas porque una séptima empezaría en la posición `24` y necesitaría un objetivo en el índice `28`.

### Ejercicio de contexto y paso

1. **Antes de ejecutar**, calcula cuántas ventanas se obtienen con `N = 28`, `context_length=6` y `stride=3`. Anota los inicios válidos y los índices de los últimos tokens de `x` e `y` en la última ventana.
2. Añade este fragmento al final de `ventanas_demo.py` y vuelve a ejecutarlo con la orden anterior. Compara los resultados con tu cálculo.

```python
ventanas = create_sliding_windows(ids_corpus, context_length=6, stride=3)
x_final, y_final = ventanas[-1]
print("Número de ventanas:", len(ventanas))
print("Última entrada:", x_final)
print("Último objetivo:", y_final)
print("Alineación correcta:", x_final[1:] == y_final[:-1])
```

3. Compara las dos reconstrucciones de `frase_nueva`. Identifica qué información desaparece al codificar `Rust.` y qué se pierde en la línea de `return`. Explica qué ocurriría si dos fragmentos de Python con distinta indentación produjeran los mismos IDs.
4. Ejecuta las pruebas de [tokenización y ventanas](../tests/test_windows.py) desde la raíz del repositorio. En macOS o Linux usa `python3 -m unittest discover -s tests -p test_windows.py -v`. En Windows usa `py -3 -m unittest discover -s tests -p test_windows.py -v`. Las cinco pruebas deben terminar con `OK`.

<details>
<summary>Comprobación del ejercicio (abrir después de hacer el cálculo)</summary>

El último inicio permitido es `28 - 6 - 1 = 21`. Con un paso de tres, `range(0, 22, 3)` produce `[0, 3, 6, 9, 12, 15, 18, 21]`. La fórmula da `1 + 21 // 3 = 8` ventanas.

La última entrada ocupa los índices `21..26` y el objetivo, los índices `22..27`. El ID final de `y` es `4`, que representa el token `2` del código Python.

```text
Número de ventanas: 8
Última entrada: [15, 2, 5, 19, 15, 3]
Último objetivo: [2, 5, 19, 15, 3, 4]
Alineación correcta: True
```

Los dos marcadores `<|unk|>` conservan el número de fragmentos desconocidos, pero se pierde su identidad. Al descartar saltos de línea y espacios, el tokenizador también pierde información sobre dónde empieza el bloque de la función. A partir de IDs idénticos es imposible recuperar cuál de las dos indentaciones se usó.

</details>

### Evidencia de aprendizaje

Guarda en tus notas el cálculo de las ventanas y los índices finales, la salida del programa y el resultado de las cinco pruebas. En 4–6 líneas, explica por qué el último objetivo requiere un token adicional, qué información conserva el tokenizador por bytes y qué representa el ID `256` en esta práctica.

## De las ventanas a los vectores y la atención

Con PyTorch, `build_torch_window_dataset(...)` convierte cada par de listas en dos tensores de longitud `T`. Un `DataLoader` puede agrupar varios ejemplos en lotes, con un tensor de entradas y otro de objetivos de forma `(batch_size, T)`.

En la [lección 03 sobre embeddings y atención causal](03-embeddings-y-atencion-causal.md) convertiremos los IDs en vectores, añadiremos la información de posición y comprobaremos que cada posición solo pueda consultar su propio token y los anteriores.
