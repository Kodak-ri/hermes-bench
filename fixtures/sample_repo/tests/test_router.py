"""Unit test suite for Hermes sample task router and sliding-window budget."""

from __future__ import annotations

import unittest

from src.budget import SlidingWindowBudget
from src.router import RouteTask, TaskRouter


class TestTaskRouterAndBudget(unittest.TestCase):
    def test_priority_ordering_highest_first(self) -> None:
        router = TaskRouter()
        router.enqueue(RouteTask("low", priority=1, created_seq=1, estimated_tokens=100))
        router.enqueue(RouteTask("urgent", priority=10, created_seq=2, estimated_tokens=100))
        router.enqueue(RouteTask("medium", priority=5, created_seq=3, estimated_tokens=100))

        batch = router.next_batch(3)
        self.assertEqual([t.task_id for t in batch], ["urgent", "medium", "low"])
        self.assertEqual(router.pending_count(), 0)

    def test_priority_tie_breaks_fifo_by_created_seq(self) -> None:
        router = TaskRouter()
        router.enqueue(RouteTask("first", priority=5, created_seq=10, estimated_tokens=200))
        router.enqueue(RouteTask("second", priority=5, created_seq=11, estimated_tokens=200))
        router.enqueue(RouteTask("third", priority=5, created_seq=12, estimated_tokens=200))
        router.enqueue(RouteTask("urgent", priority=9, created_seq=20, estimated_tokens=150))

        batch = router.next_batch(4)
        self.assertEqual([t.task_id for t in batch], ["urgent", "first", "second", "third"])

    def test_budget_tracks_active_usage(self) -> None:
        budget = SlidingWindowBudget(max_tokens=1000, window_seconds=60.0)
        budget.record_usage(10.0, 350)
        budget.record_usage(25.0, 250)

        self.assertEqual(budget.used_tokens(40.0), 600)
        self.assertEqual(budget.remaining_tokens(40.0), 400)
        self.assertTrue(budget.can_admit(40.0, 300))
        self.assertFalse(budget.can_admit(40.0, 450))

    def test_expired_entry_at_window_boundary_is_pruned(self) -> None:
        budget = SlidingWindowBudget(max_tokens=1000, window_seconds=60.0)
        budget.record_usage(0.0, 700)
        budget.record_usage(30.0, 200)

        # At t=60.0, the t=0.0 event has age == 60.0 >= window_seconds and must expire.
        self.assertEqual(budget.used_tokens(60.0), 200)
        self.assertEqual(budget.remaining_tokens(60.0), 800)

    def test_exact_budget_capacity_is_admitted(self) -> None:
        budget = SlidingWindowBudget(max_tokens=1000, window_seconds=60.0)
        budget.record_usage(10.0, 600)

        # Exactly 400 tokens remaining: requesting 400 must be admitted (<= max_tokens).
        self.assertTrue(budget.can_admit(15.0, 400))
        self.assertFalse(budget.can_admit(15.0, 401))

    def test_dispatch_within_budget_integrates_router_and_budget(self) -> None:
        budget = SlidingWindowBudget(max_tokens=1000, window_seconds=60.0)
        budget.record_usage(0.0, 500)  # Expires at t=60.0

        router = TaskRouter()
        router.enqueue(RouteTask("p5_first", priority=5, created_seq=1, estimated_tokens=600))
        router.enqueue(RouteTask("p5_second", priority=5, created_seq=2, estimated_tokens=400))
        router.enqueue(RouteTask("p5_overflow", priority=5, created_seq=3, estimated_tokens=300))

        # At t=60.0, t=0.0 usage expired -> full 1000 budget available.
        # p5_first (600) + p5_second (400) == 1000 exact capacity; p5_overflow stays queued.
        dispatched = router.dispatch_within_budget(budget, now_s=60.0, max_tasks=3)
        self.assertEqual([t.task_id for t in dispatched], ["p5_first", "p5_second"])
        self.assertEqual(budget.used_tokens(60.0), 1000)
        self.assertEqual(budget.remaining_tokens(60.0), 0)
        self.assertEqual(router.pending_count(), 1)


if __name__ == "__main__":
    unittest.main()
