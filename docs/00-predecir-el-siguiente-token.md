# 00. Predecir el siguiente token

Al terminar esta lección podrás explicar qué aprende un GPT al predecir el siguiente token, calcular probabilidades condicionales a mano y con Python, y justificar cómo cambian las predicciones al modificar el corpus.

*Referencias locales del laboratorio*

- `referencias/LLMs-from-scratch/ch01` (Sebastian Raschka, rev. `5c08640`). Marco conceptual del ciclo de vida de un LLM y recomendaciones de estudio.
- `referencias/IABD-PIA-notebooks/UD1/UD1_02_estructuras_datos.ipynb` (Rafa Sala, rev. `2ba9813`). Repaso opcional de listas, tuplas y diccionarios.

> Siguiendo el método de estudio de Raschka, lee primero la teoría y el ejemplo resuelto para quedarte con la idea general. Después teclea y ejecuta el código. En el ejercicio, predice el resultado *antes* de volver a ejecutar.

## Teoría

### Por qué empezamos prediciendo el siguiente token

Durante el **preentrenamiento**, un GPT aprende a **predecir el siguiente token** dado el texto anterior. El propio texto proporciona el objetivo. Por ejemplo, si el texto contiene «el gato duerme», después de «el gato» el objetivo es «duerme». Al repetir la tarea con muchos ejemplos, el modelo aprende patrones del texto.

Después del preentrenamiento, el **ajuste fino supervisado (SFT)** puede adaptar el modelo para seguir instrucciones mediante ejemplos de instrucciones y respuestas. En esta lección nos centramos en la tarea de preentrenamiento y estimamos las probabilidades del siguiente token mediante recuentos.

### Tokens, corpus y contexto

Un **modelo de lenguaje** asigna probabilidades a posibles continuaciones de un texto. Para poder contarlas o procesarlas con código, un **tokenizador** divide el texto en unidades llamadas **tokens**.

- En esta lección usamos `frase.split()` para separar el texto por espacios en blanco, como espacios, tabulaciones o saltos de línea. Cada fragmento resultante cuenta como un token.
- En la [lección 02](02-tokenizacion-y-ventanas.md) compararemos esta regla con la tokenización por bytes UTF-8. En la fase 2 entrenaremos un tokenizador BPE que construye un vocabulario a partir de fragmentos frecuentes.

El **corpus** es el conjunto de textos que usamos como datos para extraer patrones. El **contexto** es la parte del texto anterior que consulta el modelo para predecir el siguiente token.

En «el gato duerme», el contexto completo antes de «duerme» es «el gato». Sin embargo, nuestro primer predictor solo consulta **el último token** («gato»). A un modelo que mira un único token anterior para predecir el siguiente se le llama **modelo de bigramas** (pares de tokens consecutivos).

### Probabilidad condicional

La probabilidad condicional responde a una pregunta muy concreta: **«sabiendo que acaba de salir esta palabra, ¿qué probabilidad tiene cada posible continuación?»**.

Se escribe `P(duerme | gato)`, donde la barra `|` significa «sabiendo que antes salió». Para calcularla sobre nuestro corpus solo hacemos una división:

$$P(\text{siguiente} \mid \text{anterior}) = \frac{\text{veces que aparece el par }(\text{anterior}, \text{siguiente})}{\text{veces que aparece }\text{anterior}\text{ seguido de alguna palabra}}$$

Imagina que en nuestras frases «gato» va seguido 2 veces de «duerme» y 1 vez de «juega» (`3` veces en total):

- `P(duerme | gato) = 2/3 ≈ 0.667` (2 de cada 3 veces).
- `P(juega | gato) = 1/3 ≈ 0.333` (1 de cada 3 veces).
- Entre todas las continuaciones posibles tras «gato» suman siempre **`1` (100 %)**: `2/3 + 1/3 = 1`.

**¿Y qué pasa cuando una palabra no tiene ejemplos detrás?** Comparemos tres preguntas sencillas:

| Pregunta | Cuenta | Qué hace el predictor |
|---|---|---|
| ¿Puede salir «corre» después de «gato»? | `0 / 3 = 0` | Como nunca vio «gato corre», le asigna probabilidad **0 %**. |
| ¿Qué viene después de «duerme»? | `0` ejemplos | En nuestras frases «duerme» siempre es la **última palabra**: nunca tiene nada detrás, así que el predictor **no puede responder** (no se puede dividir entre `0`). |
| ¿Qué viene después de «pájaro»? | `0` ejemplos | «pájaro» ni siquiera aparece en el corpus, así que tampoco tiene respuesta. |

En las siguientes lecciones veremos cómo solucionar estos huecos sin quedarnos con ceros ni divisiones imposibles.

### Límites del modelo de bigramas y de la tokenización por espacios

1. **Contexto de un solo token.** El predictor da las mismas probabilidades después de «el gato» y después de «mi gato» porque solo consulta «gato». Toda la información anterior queda fuera de su contexto.
2. **Escasez de datos para contextos largos.** Al usar más tokens de contexto, crece el número de combinaciones posibles y muchas tienen pocos ejemplos o ninguno. Un GPT aprende representaciones numéricas de los tokens (**embeddings**) y usa los mismos parámetros para procesar contextos distintos. Así puede asignar probabilidades incluso a combinaciones que nunca vio juntas durante el entrenamiento.
3. **Fragilidad de `.split()`.** Esta regla conserva las mayúsculas y deja la puntuación unida a las palabras. Por eso `"duerme"`, `"duerme."` y `"Duerme"` cuentan como tres tokens distintos.

### Ejemplo resuelto paso a paso

Partimos de este corpus de 4 frases:

1. `"el gato duerme"` → pares: `(el, gato)` y `(gato, duerme)`
2. `"el gato juega"` → pares: `(el, gato)` y `(gato, juega)`
3. `"el perro duerme"` → pares: `(el, perro)` y `(perro, duerme)`
4. `"el gato duerme"` → pares: `(el, gato)` y `(gato, duerme)`

<!-- IMAGEN: mostrar cómo cambia el denominador al pasar de un token al siguiente. -->
![De las cuatro frases que empiezan por «el», tres siguen con «gato» y una con «perro». Tras «gato», dos terminan en «duerme» y una en «juega». La única frase con «perro» termina en «duerme».](img/00-probabilidades-bigramas.svg)

Sigue las flechas de izquierda a derecha. De las cuatro frases que empiezan por «el», tres continúan con «gato» (`3/4`). Ahora fíjate solo en esas tres. Dos siguen con «duerme» y una con «juega». Por eso **el denominador cambia de 4 a 3** al calcular `P(duerme | gato) = 2/3`. Si sigues la rama de «perro», solo hay una frase y termina en «duerme» (`1/1`).

Agrupamos los recuentos por token anterior:

| Token anterior | Continuación | Recuento del par | Total desde el anterior | Probabilidad estimada |
|---|---|---:|---:|---:|
| `el` | `gato` | 3 | 4 | `3/4 = 0.750` |
| `el` | `perro` | 1 | 4 | `1/4 = 0.250` |
| `gato` | `duerme` | 2 | 3 | `2/3 ≈ 0.667` |
| `gato` | `juega` | 1 | 3 | `1/3 ≈ 0.333` |
| `perro` | `duerme` | 1 | 1 | `1/1 = 1.000` |

Comprueba tres ideas sobre esta tabla:

- Para cada token anterior de la tabla, la suma exacta de las probabilidades es `1`. Por ejemplo, después de `gato` es `2/3 + 1/3 = 1`. Para comprobar la suma, usa las fracciones, ya que las probabilidades mostradas con tres decimales pueden acumular error de redondeo.
- Los tokens que solo aparecen al final de una frase (`duerme`, `juega`) no tienen ninguna continuación observada en este corpus.
- El modelo estima `P(duerme | perro) = 1` a partir de una sola observación. Esa estimación tiene poco respaldo para predecir qué ocurrirá en frases nuevas.

## Práctica en Python

### Requisitos

- Python 3 (puedes comprobarlo con `python3 --version`; en Windows, `py -3 --version`).
- Una terminal y un editor de texto.
- La práctica usa la biblioteca estándar de Python y se ejecuta en CPU.

### Código: contar qué palabra viene después

**Archivo ya preparado:** [code/fase0/00_predecir.py](../code/fase0/00_predecir.py) *(también puedes teclearlo tú mismo como `predecir.py` en tu carpeta de trabajo)*:

```python
# predecir.py
from collections import Counter, defaultdict

frases = [
    "el gato duerme",
    "el gato juega",
    "el perro duerme",
    "el gato duerme",
]

continuaciones = defaultdict(Counter)
for frase in frases:
    tokens = frase.split()
    for anterior, siguiente in zip(tokens, tokens[1:]):
        continuaciones[anterior][siguiente] += 1

for anterior in ("gato", "perro"):
    recuentos = continuaciones[anterior]
    total = sum(recuentos.values())
    print(anterior)
    for siguiente, frecuencia in recuentos.most_common():
        print(f"  {siguiente}: {frecuencia}/{total} = {frecuencia / total:.3f}")
```

### Cómo funciona cada pieza del código

Sigue el recorrido del corpus hasta la salida del script.

1. **`frase.split()`** divide una cadena por espacios en blanco y devuelve una lista de tokens.
   - `"el gato duerme".split()` → `["el", "gato", "duerme"]`.
2. **`zip(tokens, tokens[1:])`** construye los pares consecutivos emparejando la lista original con esa misma lista desplazada una posición. El corte `tokens[1:]` empieza en el segundo elemento.
   ```text
   tokens     = ["el",   "gato",   "duerme"]
   tokens[1:] = ["gato", "duerme"]
   zip(...)   -> ("el", "gato"), ("gato", "duerme")
   ```
   `zip` se detiene cuando se acaba la lista más corta. El bucle asigna el primer elemento de cada par a `anterior` y el segundo a `siguiente`.
3. **`defaultdict(Counter)`** agrupa los recuentos por token anterior. Al acceder con corchetes a una clave nueva, crea un `Counter` vacío. Ese contador devuelve `0` para las continuaciones aún sin registrar. Así, `continuaciones["gato"]["duerme"] += 1` registra la primera aparición del par y suma uno en cada repetición.
4. **`sum(recuentos.values())`** suma las frecuencias de las continuaciones de cada contexto que consultamos (`gato` y `perro`). Ese total es el denominador de `frecuencia / total`. El bucle imprime las continuaciones ordenadas de mayor a menor frecuencia con `most_common()`, y `:.3f` muestra el cociente con tres decimales.

### Ejecución y resultado esperado

Ejecuta el archivo del repositorio desde la raíz de `LLM-From-Scratch-Lab` (o `python3 predecir.py` si lo guardaste aparte):

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase0/00_predecir.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase0/00_predecir.py
  ```
- **Docker (sin instalar nada en tu equipo; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase0/00_predecir.py
  ```

Resultado esperado:

```text
gato
  duerme: 2/3 = 0.667
  juega: 1/3 = 0.333
perro
  duerme: 1/1 = 1.000
```

La salida muestra `1.000` para «duerme» después de «perro» porque el corpus aporta una sola observación para ese contexto. Mira siempre el denominador para saber cuántos ejemplos respaldan una estimación.

### Ejercicio: cambiar los datos y comprobar la predicción

1. Añade `"el perro juega"` a la lista `frases`. **Antes de ejecutar**, escribe en un papel o nota los recuentos y las probabilidades que esperas después de `"perro"`.
2. Ejecuta de nuevo el script con la orden del apartado anterior. Comprueba los recuentos, verifica que las probabilidades de las continuaciones de `"perro"` suman `1` y explica qué par nuevo cambió el resultado.
3. Compara la salida de `"gato"` antes y después del cambio. Usa los pares de la frase añadida para justificar el resultado.
4. *(Opcional)* Cambia el bucle final a `for anterior in ("el", "gato", "perro"):` y compara la distribución después de `"el"` con la tabla del ejemplo resuelto. Después sustituye una de las dos frases `"el gato duerme"` por `"el gato duerme."`, ejecuta de nuevo y comprueba qué continuaciones aparecen para `"gato"`.

<details>
<summary>Comprobación del ejercicio (abrir solo después de hacer tu predicción)</summary>

La frase `"el perro juega"` suma otra aparición de `(el, perro)` y aporta la primera aparición de `(perro, juega)`.

- Después de `perro` hay dos observaciones. Las continuaciones `duerme` y `juega` tienen probabilidad `1/2 = 0.500` cada una.
- Después de `gato` se conservan `2/3` para `duerme` y `1/3` para `juega`, porque la frase añadida no contiene ningún par que empiece por `gato`.
- Después de `el` hay cinco observaciones. La probabilidad de `gato` pasa de `3/4` a `3/5 = 0.600` y la de `perro` pasa de `1/4` a `2/5 = 0.400`.
- Si añades el punto a una de las frases, `duerme`, `duerme.` y `juega` aparecen una vez cada uno después de `gato`. Las tres probabilidades son `1/3`, que en pantalla aparecen como `0.333`.

</details>

### Evidencia de aprendizaje

Guarda en tus notas:

- tus predicciones iniciales antes de ejecutar el cambio,
- la salida real de la segunda ejecución,
- una explicación breve (3–5 líneas) de por qué cambió la distribución tras `"perro"` y se conservó la de `"gato"`. Incluye un límite de usar solo el último token y otro de usar `.split()`.

## Del recuento al GPT

Este predictor asigna probabilidades a partir de recuentos de pares. Un GPT aprende a asignarlas ajustando sus parámetros y puede usar varios tokens anteriores dentro de su ventana de contexto. En la [lección 01 sobre generación autoregresiva y entropía cruzada](01-generacion-y-entropia-cruzada.md) usaremos otro modelo de bigramas para generar texto paso a paso y medir qué probabilidad asigna a los tokens de un texto de evaluación.
