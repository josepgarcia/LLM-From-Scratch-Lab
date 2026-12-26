"""Paquete reutilizable de LLM Scratch Lab."""

from llm_lab.attention import (
    build_torch_multihead_attention,
    causal_self_attention_step,
    check_no_future_leakage_pure_python,
    count_attention_params,
    embed_tokens_and_positions,
)
from llm_lab.config import load_yaml, validate_experiment_config
from llm_lab.gpt import (
    GPTConfig,
    build_torch_gpt,
    count_gpt_parameters,
    gelu_scalar,
    layer_norm_1d,
    pure_python_transformer_block,
)
from llm_lab.sanity import (
    DEFAULT_CHAT_SPECIAL_TOKENS,
    DEFAULT_ROUNDTRIP_SAMPLES,
    expected_initial_loss,
)
from llm_lab.training import (
    TinyBigramNeuralLM,
    effective_batch_tokens,
    estimate_training_hours,
    load_torch_checkpoint,
    run_torch_smoke_train,
    save_torch_checkpoint,
    train_pure_python_with_resume,
)
from llm_lab.windows import (
    ByteTokenizer,
    SimpleTokenizer,
    build_torch_window_dataset,
    create_sliding_windows,
    describe_causal_targets,
)

__all__ = [
    "ByteTokenizer",
    "DEFAULT_CHAT_SPECIAL_TOKENS",
    "DEFAULT_ROUNDTRIP_SAMPLES",
    "GPTConfig",
    "SimpleTokenizer",
    "TinyBigramNeuralLM",
    "build_torch_gpt",
    "build_torch_multihead_attention",
    "build_torch_window_dataset",
    "causal_self_attention_step",
    "check_no_future_leakage_pure_python",
    "count_attention_params",
    "count_gpt_parameters",
    "create_sliding_windows",
    "describe_causal_targets",
    "effective_batch_tokens",
    "embed_tokens_and_positions",
    "estimate_training_hours",
    "expected_initial_loss",
    "gelu_scalar",
    "layer_norm_1d",
    "load_torch_checkpoint",
    "load_yaml",
    "pure_python_transformer_block",
    "run_torch_smoke_train",
    "save_torch_checkpoint",
    "train_pure_python_with_resume",
    "validate_experiment_config",
]
