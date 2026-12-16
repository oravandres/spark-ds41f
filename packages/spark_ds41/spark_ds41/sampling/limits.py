# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python Spark sampling bounds shared by worker startup and warmup."""

from __future__ import annotations

from typing import Any

TOPK_IDS_MAX = 32
_SPARK_GENERATION_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLM"})


def uses_spark_tilelang_logprobs(vllm_config: Any) -> bool:
    """Return True when ``vllm_config`` uses Spark's TileLang top-k logprobs path."""
    if vllm_config is None:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    if getattr(model_config, "architecture", None) not in _SPARK_GENERATION_ARCHITECTURES:
        return False
    if getattr(model_config, "runner_type", "generate") == "pooling":
        return False
    if getattr(vllm_config, "watermark_config", None) is not None:
        return False
    return True


def validate_max_logprobs(model_config: Any) -> None:
    """Refuse ``--max-logprobs`` values outside ``0..TOPK_IDS_MAX``."""
    if model_config is None:
        return
    max_logprobs = getattr(model_config, "max_logprobs", None)
    if max_logprobs is None:
        return
    if not (0 <= max_logprobs <= TOPK_IDS_MAX):
        raise ValueError(
            f"--max-logprobs {max_logprobs} is outside the TileLang "
            f"top-k logprobs' range 0..{TOPK_IDS_MAX}"
        )


def validate_spark_max_logprobs(vllm_config: Any) -> None:
    """Validate ``--max-logprobs`` before model loading for Spark generation."""
    if not uses_spark_tilelang_logprobs(vllm_config):
        return
    validate_max_logprobs(getattr(vllm_config, "model_config", None))
