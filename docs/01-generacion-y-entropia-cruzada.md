# 01. Generación autorregresiva y entropía cruzada

Al terminar esta lección podrás generar texto a partir de un modelo de bigramas, explicar cómo influye la temperatura en el muestreo y calcular la entropía cruzada y la perplejidad de una frase. También podrás comparar los resultados con una predicción uniforme y distinguir entre ajuste y generalización.

*Referencias locales del laboratorio*

- `referencias/LLMs-from-scratch/ch05/01_main-chapter-code/ch05.ipynb` (Sebastian Raschka, rev. `5c08640`). Secciones `5.1.2` sobre entropía cruzada y perplejidad y `5.3.1` sobre temperatura.
- `referencias/IABD-PIA-notebooks/` (Rafa Sala, rev. `2ba9813`). Dentro de `UD5/`, consulta `UD5_02_una_red_desde_cero.ipynb` para la pérdida inicial y `UD5_05_curvas_regularizacion_y_retrollamadas.ipynb` para las curvas de entrenamiento y validación. En `UD1/UD1_02_estructuras_datos.ipynb` puedes repasar conjuntos y listas.

> Lee primero la teoría y el ejemplo resuelto. Después escribe y ejecuta `generar_y_evaluar.py`. En el ejercicio, predice el resultado *antes* de volver a ejecutar.

## Teoría

### Cómo generar texto paso a paso

En la [lección 00](00-predecir-el-siguiente-token.md) estimamos qué palabra es más probable después de un único token. Para **generar** un texto más largo repetimos el mismo paso en bucle:

1. Consultamos las probabilidades del siguiente token dado el contexto actual.
2. Elegimos un token.
3. Lo añadimos a la secuencia y repetimos el proceso.

A este mecanismo se le llama **generación autorregresiva**, porque cada salida pasa a formar parte de la entrada del siguiente paso. Como nuestro predictor de bigramas solo recuerda la última palabra, puede enlazar pares válidos localmente y aun así entrar en bucles o perder el sentido global de la frase.

### Qué hacer cuando falta un par

En el corpus original de cuatro frases de la lección 00, después de «perro» solo vimos «duerme». ¿Qué probabilidad recibía «juega»? Cero. ¿Y cómo podíamos continuar después de «duerme»? El recuento daba un denominador de cero porque «duerme» siempre cerraba la frase.

Para poder generar y evaluar texto en ambos casos, aplicaremos **suavizado aditivo**. Llamamos **vocabulario** al conjunto de tokens distintos del corpus y `V` a su tamaño. Sumamos una pequeña cantidad `α` a cada recuento, incluidos los ceros. Como hay `V` continuaciones posibles, el total aumenta en `α × V`.

$$P(b \mid a) = \frac{\text{recuento}(a,b) + \alpha}{\text{total de continuaciones de }a + \alpha V}$$

Con las cinco palabras de la lección 00 y `α = 0.1`, obtenemos dos resultados distintos.

- Después de `perro`, la probabilidad de `juega` pasa de cero a `0.1 / (1 + 0.5) ≈ 0.067`. La de `duerme` pasa de uno a `1.1 / 1.5 ≈ 0.733`. Las otras tres palabras reciben la misma probabilidad que `juega`.
- Después de `duerme`, todos los recuentos son cero. Cada palabra recibe `0.1 / 0.5 = 0.2`. Esta distribución **uniforme** permite seguir generando, aunque el corpus no aporta pistas para escoger.

### Cómo elegir el siguiente token

La **decodificación voraz** (*greedy*) elige la opción más probable. Si resolvemos los empates siempre de la misma manera, obtendremos el mismo texto a partir del mismo inicio. El **muestreo** sortea una continuación según sus probabilidades. La temperatura `T` permite modificar esas probabilidades antes del sorteo.

Para cada token con probabilidad `p`, calculamos el peso `p^(1/T)` y lo dividimos entre la suma de todos los pesos. Por ejemplo, si las dos únicas opciones tienen probabilidades `0.75` y `0.25`, con `T = 0.5` elevamos ambas al cuadrado. Los pesos son `0.5625` y `0.0625`. Al dividirlos por su suma, `0.625`, obtenemos `0.90` y `0.10`.

- Con **`0 < T < 1`** aumenta la ventaja de las opciones más probables.
- Con **`T = 1`** se mantienen las probabilidades del modelo.
- Con **`T > 1`** las probabilidades se acercan entre sí y las opciones menos frecuentes tienen más oportunidades de salir.

![Al bajar la temperatura de 1 a 0.5, la probabilidad de A sube del 75 % al 90 %. Al subirla a 2, baja al 63.4 %. B recibe el porcentaje restante.](img/01-temperatura.svg)

Sigue la franja de la opción B. Si repitieras el sorteo 100 veces desde el mismo contexto, esperarías que B saliera unas 10 veces con `T = 0.5`, unas 25 con `T = 1` y unas 37 con `T = 2`. En las tres filas A sigue siendo la opción más probable.

**Los empates se mantienen a cualquier temperatura positiva.** Si todas las opciones tienen el mismo peso, el sorteo sigue siendo uniforme incluso con `T = 0.1`.

En un GPT, la red produce una puntuación por token (*logit*). La función *softmax* convierte esas puntuaciones en probabilidades. Dividir las puntuaciones por `T` antes de aplicar *softmax* equivale a transformar las probabilidades como acabamos de hacer.

### Cómo evaluar una frase

Al generar, el modelo elige el siguiente token. Al **evaluar**, le damos una frase y comprobamos qué probabilidad asigna al token que realmente viene después de cada contexto. En esta práctica evaluamos siempre con `T = 1`, independientemente de la temperatura usada para generar.

La **pérdida** de una predicción mide la sorpresa que produce el token real. Usamos el logaritmo natural, que Python calcula con `math.log`.

$$\ell = -\ln P(\text{token real} \mid \text{contexto})$$

Si la probabilidad es `1`, la pérdida vale `0`. Cuanto menor es la probabilidad, mayor es la penalización. Cuando la probabilidad tiende a cero, la pérdida crece sin límite. El suavizado garantiza una probabilidad positiva para cada token del vocabulario.

La **entropía cruzada media** de una frase es el promedio de las pérdidas de sus `m` predicciones. La **perplejidad** se obtiene aplicando la exponencial a esa media.

$$H = \frac{1}{m}\sum_{i=1}^{m} -\ln p_i \qquad \text{perplejidad} = e^H$$

Una perplejidad de `5` equivale a la pérdida media de un predictor que asigna `1/5` al token correcto en cada paso. La perplejidad puede superar el tamaño del vocabulario si el modelo asigna probabilidades muy bajas a los tokens reales.

### Línea base uniforme y pérdida inicial

Un predictor que reparte la probabilidad por igual entre los `V` tokens asigna `1/V` a cada uno. Su pérdida y su perplejidad sirven de referencia para interpretar los resultados.

$$H_{\text{uniforme}} = -\ln(1/V) = \ln(V) \qquad \text{perplejidad}_{\text{uniforme}} = V$$

En un GPT recién inicializado, esperamos una pérdida cercana a `ln(V)` si las probabilidades son casi uniformes. La inicialización aleatoria puede producir diferencias entre los tokens. El laboratorio comprueba esta referencia con una tolerancia en [las pruebas de cordura](../tests/test_sanity.py).

### Ajuste y generalización

La pérdida sobre las frases usadas para contar los pares mide el **ajuste** a los datos de entrenamiento. Para estimar la **generalización**, reservamos textos de **validación** que quedan fuera de esos recuentos. Una frase nueva puede combinar pares conocidos. En la práctica veremos qué ocurre cuando además contiene un par nuevo.

Si la pérdida de entrenamiento sigue bajando mientras la de validación sube de forma sostenida, hay indicios de **sobreajuste**. Para detectar esa tendencia necesitamos varias mediciones sobre un conjunto de validación representativo.

### Ejemplo resuelto

Supongamos que el vocabulario tiene cinco palabras y el siguiente token real es `duerme`. La referencia uniforme es `ln(5) ≈ 1.609`.

| Probabilidad de `duerme` | Pérdida `-ln(p)` | Perplejidad de esa predicción |
|---:|---:|---:|
| `0.75` | `0.288` | `1.33` |
| `0.20` | `1.609` | `5.00` |
| `0.05` | `2.996` | `20.00` |

Ahora evaluamos «el gato duerme». Usamos `el` como contexto inicial y evaluamos dos transiciones. Supongamos que el modelo asigna `0.20` a `gato` después de `el` y `0.75` a `duerme` después de `gato`.

![Para «el gato duerme», las probabilidades 0.20 y 0.75 dan pérdidas de 1.609 y 0.288. Su media es aproximadamente 0.949 y la perplejidad es 2.58.](img/01-perplejidad.svg)

Lee las dos ramas de izquierda a derecha. La predicción de «gato» aporta más pérdida porque el modelo le asignó menos probabilidad. Las dos ramas se unen al calcular la media. Conserva todos los decimales hasta el final.

1. Calculamos la pérdida media de las dos predicciones. Obtenemos `H = (-ln(0.20) - ln(0.75)) / 2 ≈ 0.949`.
2. Aplicamos la exponencial a la media sin redondear. Obtenemos `exp(H) ≈ 2.58`.

La frase obtiene una perplejidad menor que la referencia de `5` porque la segunda predicción mejora la probabilidad uniforme y la primera la iguala.

## Práctica en Python

### Requisitos

- Python 3 (comprobar con `python3 --version`; en Windows, `py -3 --version`).
- Terminal y editor de texto.
- Solo usa la biblioteca estándar (`collections`, `math`, `random`) en CPU.

### Código: generar texto y medir pérdida y perplejidad

**Archivo ya preparado:** [code/fase0/01_generar_y_evaluar.py](../code/fase0/01_generar_y_evaluar.py) *(también puedes guardarlo aparte como `generar_y_evaluar.py`)*:

```python
# generar_y_evaluar.py
from collections import Counter, defaultdict
import math
import random

frases = [
    "el gato duerme en casa",
    "el gato juega en casa",
    "el perro duerme en casa",
    "el gato duerme mucho",
    "el perro corre en casa",
]

continuaciones = defaultdict(Counter)
vocabulario = set()
for frase in frases:
    tokens = frase.split()
    vocabulario.update(tokens)
    for anterior, siguiente in zip(tokens, tokens[1:]):
        continuaciones[anterior][siguiente] += 1

vocabulario = sorted(vocabulario)
V = len(vocabulario)


def distribucion(anterior, temperatura=1.0, alpha=0.1):
    recuentos = continuaciones[anterior]
    # Suavizado aditivo (+alpha) para evitar probabilidad 0 en evaluación
    total_suavizado = sum(recuentos.values()) + alpha * V
    probs_base = [(recuentos[tok] + alpha) / total_suavizado for tok in vocabulario]
    pesos = [p ** (1.0 / temperatura) for p in probs_base]
    total = sum(pesos)
    return [w / total for w in pesos]


def generar(inicio, pasos, temperatura, semilla=42):
    rng = random.Random(semilla)
    salida = [inicio]
    for _ in range(pasos):
        probs = distribucion(salida[-1], temperatura=temperatura)
        siguiente = rng.choices(vocabulario, weights=probs, k=1)[0]
        salida.append(siguiente)
    return " ".join(salida)


def entropia_cruzada(frase_prueba):
    tokens = frase_prueba.split()
    perdidas = []
    for anterior, siguiente in zip(tokens, tokens[1:]):
        probs = distribucion(anterior, temperatura=1.0)
        idx = vocabulario.index(siguiente)
        perdidas.append(-math.log(probs[idx]))
    return sum(perdidas) / len(perdidas)


print(f"Vocabulario (V={V}): {vocabulario}")
print(f"Línea base uniforme ln(V): {math.log(V):.3f} (perplejidad={V:.2f})\n")

for temp in (0.2, 1.0, 2.5):
    texto = generar("el", pasos=6, temperatura=temp, semilla=42)
    print(f"T={temp}: {texto}")

print()
for prueba in ("el gato duerme en casa", "casa duerme gato el en"):
    loss = entropia_cruzada(prueba)
    print(f"Pérdida '{prueba}': {loss:.3f} (perplejidad={math.exp(loss):.2f})")
```

### Cómo funciona cada pieza del código

1. **Recuentos y vocabulario.** Como en la lección 00, `zip` forma pares dentro de cada frase. `vocabulario.update(tokens)` incorpora las palabras al conjunto sin duplicarlas. `sorted` fija el orden de las palabras para relacionar cada una con su probabilidad.
2. **`distribucion`.** El parámetro `alpha` representa `α`. Por ejemplo, de las cinco veces que aparece `el`, en tres le sigue `gato`. Con nueve palabras, su probabilidad suavizada es `(3 + 0.1) / (5 + 0.1 × 9) ≈ 0.525`. La función calcula los pesos a la temperatura indicada y los divide por su suma.
3. **`generar`.** `salida[-1]` selecciona el último token. `rng.choices` sortea una palabra según los pesos y devuelve una lista de un elemento. `[0]` extrae la palabra y `append` la añade a la salida. El programa genera tantos tokens como indique `pasos`, incluso después de una palabra que cierra una frase en el corpus.
4. **`random.Random(semilla)`.** La semilla fija el inicio de la secuencia de sorteos. Repetirla con el mismo código y entorno permite comparar el efecto de cambiar la temperatura. Con otras semillas pueden salir frases distintas.
5. **`entropia_cruzada`.** `vocabulario.index(siguiente)` localiza el token real. Con su probabilidad calculamos la pérdida de ese paso. Al final promediamos las pérdidas y `math.exp(loss)` convierte esa media en perplejidad.

Para probar tus propias frases, usa al menos dos palabras del vocabulario impreso. El programa necesita un par para calcular la media y conoce únicamente las palabras del corpus. Usa temperaturas positivas como las del ejercicio.

### Ejecución y resultado esperado

Ejecuta el script desde la raíz del repositorio (o `python3 generar_y_evaluar.py` si lo guardaste aparte):

- **macOS / Linux (CPU local):**
  ```bash
  python3 code/fase0/01_generar_y_evaluar.py
  ```
- **Windows (PowerShell, CPU local):**
  ```powershell
  py -3 code/fase0/01_generar_y_evaluar.py
  ```
- **Docker (sin instalar nada en tu equipo; ver [docker/README.md](../docker/README.md)):**
  ```bash
  docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase0/01_generar_y_evaluar.py
  ```

Resultado esperado:

```text
Vocabulario (V=9): ['casa', 'corre', 'duerme', 'el', 'en', 'gato', 'juega', 'mucho', 'perro']
Línea base uniforme ln(V): 2.197 (perplejidad=9.00)

T=0.2: el gato duerme en casa juega en
T=1.0: el mucho casa duerme en casa juega
T=2.5: el juega casa duerme duerme mucho juega

Pérdida 'el gato duerme en casa': 0.515 (perplejidad=1.67)
Pérdida 'casa duerme gato el en': 3.400 (perplejidad=29.98)
```

Compara la salida con los recuentos del programa.

- Con `T = 0.2` y semilla `42` aparece «el gato duerme en casa». Después de `casa`, el suavizado da a cada palabra probabilidad `1/9`. El programa continúa porque le hemos pedido seis tokens nuevos y solo ha generado cuatro.
- La frase `"el gato duerme en casa"` aparece en el corpus. Su pérdida de `0.515` mide el ajuste a una frase de entrenamiento.
- En `"casa duerme gato el en"`, el primer par recibe probabilidad `1/9`. Los otros tres tienen contextos con continuaciones conocidas, pero el token real nunca apareció después de ellos. Por ejemplo, `P(gato | duerme) = 0.1 / 3.9 ≈ 0.026`. La pérdida media de `3.400` supera la referencia uniforme de `2.197`.

### Ejercicio: temperatura, ajuste y generalización

1. **Antes de ejecutar**, predice si la pérdida de `"el perro juega en casa"` quedará por debajo de `0.515`, entre `0.515` y `2.197` o por encima de `2.197`. Comprueba qué pares aparecen en el corpus para justificar tu predicción.
2. Añade la frase a la tupla del bucle `for prueba in (...):`. Mantén las cinco frases de entrenamiento originales. Ejecuta el programa y anota la pérdida y la perplejidad de las tres frases. Identifica la frase de entrenamiento, la frase desordenada y la nueva frase de validación.
3. Sustituye el bucle `for temp in (0.2, 1.0, 2.5):` y sus dos líneas de cuerpo por este fragmento. Ejecuta de nuevo y compara las salidas de la misma semilla a distintas temperaturas. Para `T = 0.1`, localiza la última palabra del prefijo común a las tres semillas y explica qué ocurre en el sorteo siguiente.

```python
for temp in (0.1, 3.0):
    for semilla in (1, 2, 3):
        texto = generar("el", pasos=6, temperatura=temp, semilla=semilla)
        print(f"T={temp}, semilla={semilla}: {texto}")
```

4. Comprueba si las pérdidas han cambiado al modificar el muestreo. Explica qué temperatura usa la función de evaluación, por qué la frase desordenada supera `ln(V)` y qué puedes concluir sobre la generalización a partir de una sola frase nueva.

<details>
<summary>Comprobación del ejercicio (abrir solo después de hacer tu predicción)</summary>

La frase `"el perro juega en casa"` obtiene una pérdida de **`1.281`** y una perplejidad de **`3.60`**. Puedes reconstruir la media con los recuentos del corpus.

| Par | Probabilidad suavizada | Pérdida aproximada |
|---|---:|---:|
| `el → perro` | `2.1 / 5.9` | `1.033` |
| `perro → juega` | `0.1 / 2.9` | `3.367` |
| `juega → en` | `1.1 / 1.9` | `0.547` |
| `en → casa` | `4.1 / 4.9` | `0.178` |

El par nuevo `perro → juega` recibe la mayor penalización. Las otras tres predicciones mantienen la media por debajo de `ln(9)`. La comparación ilustra el efecto de un par nuevo en este ejemplo. Para estimar el rendimiento sobre otros textos necesitaríamos más frases independientes.

Con `T = 0.1` las tres semillas del ejercicio producen el prefijo `"el gato duerme en casa"`. A continuación salen `en`, `mucho` y `gato`, respectivamente. La distribución uniforme tras `casa` se conserva a cualquier temperatura positiva. Con `T = 3.0` ya varía la primera continuación de `el` entre semillas. Las pérdidas se mantienen porque `entropia_cruzada` sigue usando `temperatura=1.0` sobre los mismos recuentos.

</details>

### Evidencia de aprendizaje

Guarda en tus notas las predicciones iniciales, las tres pérdidas con sus perplejidades y las seis secuencias generadas. Añade una explicación de 4–6 líneas que relacione la temperatura con el sorteo tras `casa`, compare las pérdidas con `ln(V)` y explique qué evidencia aporta la frase de validación.

## Del modelo de bigramas al GPT

Al **generar**, elegimos el siguiente token y lo incorporamos al contexto. Al **evaluar**, medimos la probabilidad del siguiente token del texto de referencia. Un GPT aprende ajustando sus parámetros para reducir la pérdida media sobre los datos de entrenamiento. La pérdida de validación nos ayuda a comprobar si mejora en textos nuevos.

En la [lección 02 sobre tokenización y ventanas de contexto](02-tokenizacion-y-ventanas.md) convertiremos textos en secuencias de identificadores numéricos y construiremos ventanas de entrada y objetivo. Así podremos entrenar un predictor que consulte varios tokens anteriores.
