"""Pruebas para tokenización didáctica y ventanas deslizantes (lección 02)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_lab.sanity import DEFAULT_CHAT_SPECIAL_TOKENS, assert_tokenizer_roundtrip
from llm_lab.windows import (
    ByteTokenizer,
    SimpleTokenizer,
    create_sliding_windows,
    describe_causal_targets,
)


class TestTokenizers(unittest.TestCase):
    def test_simple_tokenizer_maps_unknown_words_to_unk(self) -> None:
        tok = SimpleTokenizer.from_text("El niño programa en Python.")
        ids = tok.encode("El niño programa en Rust.")
        self.assertIn(tok.unk_id, ids)
        self.assertIn("<|unk|>", tok.decode(ids))

    def test_byte_tokenizer_exact_roundtrip_and_special_tokens(self) -> None:
        tok = ByteTokenizer(special_tokens=DEFAULT_CHAT_SPECIAL_TOKENS)
        self.assertEqual(tok.vocab_size, 256 + len(DEFAULT_CHAT_SPECIAL_TOKENS))
        assert_tokenizer_roundtrip(tok.encode, tok.decode)

        chat = "<|bos|><|user|>¿Qué hace `hdfs dfs -ls /`?<|assistant|>Lista archivos.<|eos|>"
        ids = tok.encode(chat)
        self.assertEqual(ids[0], tok.special_to_id["<|bos|>"])
        self.assertEqual(ids[-1], tok.special_to_id["<|eos|>"])
        self.assertEqual(tok.decode(ids), chat)


class TestSlidingWindows(unittest.TestCase):
    def test_sliding_windows_stride_and_shift(self) -> None:
        ids = [10, 11, 12, 13, 14, 15, 16, 17]

        non_overlap = create_sliding_windows(ids, context_length=4, stride=4)
        self.assertEqual(non_overlap, [([10, 11, 12, 13], [11, 12, 13, 14])])

        overlap = create_sliding_windows(ids, context_length=4, stride=2)
        self.assertEqual(
            overlap,
            [
                ([10, 11, 12, 13], [11, 12, 13, 14]),
                ([12, 13, 14, 15], [13, 14, 15, 16]),
            ],
        )

    def test_describe_causal_targets(self) -> None:
        pairs = describe_causal_targets([10, 11, 12], [11, 12, 13])
        self.assertEqual(
            pairs,
            [
                ([10], 11),
                ([10, 11], 12),
                ([10, 11, 12], 13),
            ],
        )

    def test_short_sequence_and_invalid_arguments(self) -> None:
        self.assertEqual(create_sliding_windows([1, 2, 3, 4], context_length=4), [])
        with self.assertRaises(ValueError):
            create_sliding_windows([1, 2, 3], context_length=0)
        with self.assertRaises(ValueError):
            create_sliding_windows([1, 2, 3], context_length=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            create_sliding_windows([1, 2, 3], context_length=2, stride=0)


if __name__ == "__main__":
    unittest.main()
