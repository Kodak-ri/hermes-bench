"""Model backend implementations for hermes_bench."""

from __future__ import annotations

from hermes_bench.backends.base import (
    OpenAICompatibleBackend,
    build_generation_metrics,
    estimate_messages_tokens,
)
from hermes_bench.backends.mock import (
    BAD_MOCK_MODES,
    BadMockBackend,
    GoodMockBackend,
)

__all__ = [
    "OpenAICompatibleBackend",
    "GoodMockBackend",
    "BadMockBackend",
    "BAD_MOCK_MODES",
    "build_generation_metrics",
    "estimate_messages_tokens",
]
