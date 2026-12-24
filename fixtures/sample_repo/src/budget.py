"""Sliding-window token budget tracker for Hermes agent requests."""

from __future__ import annotations

from typing import List, Tuple


class SlidingWindowBudget:
    """Enforces a maximum token budget over a rolling time window.

    Specification:
    - Entries recorded at timestamp `ts` remain active strictly while
      `ts > now_s - window_seconds` (equivalently, age `now_s - ts < window_seconds`).
      Entries with age `>= window_seconds` have expired and must be pruned.
    - A request for `requested_tokens` is admitted when
      `used_tokens(now_s) + requested_tokens <= max_tokens`.
    """

    def __init__(self, max_tokens: int, window_seconds: float) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_tokens = max_tokens
        self.window_seconds = float(window_seconds)
        self._events: List[Tuple[float, int]] = []

    def _prune(self, now_s: float) -> None:
        """Drop expired events whose age is >= window_seconds."""
        cutoff = now_s - self.window_seconds
        # Keep only active events inside the sliding window.
        self._events = [(ts, tokens) for ts, tokens in self._events if ts >= cutoff]

    def record_usage(self, timestamp_s: float, tokens: int) -> None:
        """Record a token usage event at timestamp_s."""
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        self._prune(timestamp_s)
        if tokens > 0:
            self._events.append((float(timestamp_s), int(tokens)))

    def used_tokens(self, now_s: float) -> int:
        """Return total tokens consumed within the active sliding window."""
        self._prune(now_s)
        return sum(tokens for _, tokens in self._events)

    def remaining_tokens(self, now_s: float) -> int:
        """Return remaining token capacity within the active sliding window."""
        return max(0, self.max_tokens - self.used_tokens(now_s))

    def can_admit(self, now_s: float, requested_tokens: int) -> bool:
        """Return True if requested_tokens fits within max_tokens at now_s."""
        if requested_tokens < 0:
            raise ValueError("requested_tokens must be non-negative")
        return self.used_tokens(now_s) + requested_tokens < self.max_tokens
