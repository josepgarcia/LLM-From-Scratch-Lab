"""Lección 02 — Tokenización y ventanas de contexto.

Archivo: code/fase1/02_ventanas_demo.py
Lección: docs/02-tokenizacion-y-ventanas.md

Cómo reproducirlo desde la raíz del repositorio:
- CPU local (macOS/Linux): python3 code/fase1/02_ventanas_demo.py
- CPU local (Windows):     py -3 code/fase1/02_ventanas_demo.py
- Docker (CPU portátil):   docker compose -f docker/docker-compose.yml run --rm cpu python3 code/fase1/02_ventanas_demo.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_lab.windows import (
    ByteTokenizer,
    SimpleTokenizer,
    create_sliding_windows,
    describe_causal_targets,
)


def main() -> None:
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
    # Ejercicio: prueba context_length=6 y stride=3 tras hacer el cálculo manual.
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


if __name__ == "__main__":
    main()
