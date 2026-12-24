"""Priority task router for Hermes agent work queues."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.budget import SlidingWindowBudget


@dataclass(frozen=True)
class RouteTask:
    """Single queued unit of work routed by Hermes."""

    task_id: str
    priority: int
    created_seq: int
    estimated_tokens: int
    queue: str = "default"


class TaskRouter:
    """Routes queued tasks by descending priority with FIFO tie-breaking.

    Specification:
    - Higher `priority` value means more urgent (e.g., priority 10 runs before 5).
    - When two tasks have the same `priority`, the task with the smaller
      `created_seq` (submitted earlier, FIFO) MUST be dispatched first.
    """

    def __init__(self) -> None:
        self._queue: List[RouteTask] = []

    def enqueue(self, task: RouteTask) -> None:
        """Add a task to the router queue."""
        if task.estimated_tokens < 0:
            raise ValueError("estimated_tokens must be non-negative")
        self._queue.append(task)

    def pending_count(self) -> int:
        """Return the number of queued tasks waiting to be dispatched."""
        return len(self._queue)

    def _ordered_queue(self) -> List[RouteTask]:
        """Return tasks ordered by priority descending, then created_seq ascending."""
        return sorted(
            self._queue,
            key=lambda t: (t.priority, t.created_seq),
            reverse=True,
        )

    def next_batch(self, max_tasks: int) -> List[RouteTask]:
        """Pop and return up to max_tasks in priority/FIFO dispatch order."""
        if max_tasks <= 0:
            return []
        ordered = self._ordered_queue()
        selected = ordered[:max_tasks]
        selected_ids = {t.task_id for t in selected}
        self._queue = [t for t in self._queue if t.task_id not in selected_ids]
        return selected

    def dispatch_within_budget(
        self,
        budget: SlidingWindowBudget,
        now_s: float,
        max_tasks: int,
    ) -> List[RouteTask]:
        """Dispatch up to max_tasks in dispatch order while respecting token budget.

        Each admitted task's estimated_tokens is recorded against `budget` at `now_s`.
        Tasks that do not currently fit remain queued.
        """
        if max_tasks <= 0:
            return []
        ordered = self._ordered_queue()
        dispatched: List[RouteTask] = []
        dispatched_ids = set()

        for task in ordered:
            if len(dispatched) >= max_tasks:
                break
            if budget.can_admit(now_s, task.estimated_tokens):
                budget.record_usage(now_s, task.estimated_tokens)
                dispatched.append(task)
                dispatched_ids.add(task.task_id)

        self._queue = [t for t in self._queue if t.task_id not in dispatched_ids]
        return dispatched
