"""Smoke tests verifying Locust load test suite structure and failure-threshold listener."""

from __future__ import annotations

import os
from types import SimpleNamespace

# Prevent gevent.monkey.patch_all() from patching pytest's active threading/asyncio runtime.
os.environ.setdefault("LOCUST_SKIP_MONKEY_PATCH", "1")

import load_tests.locustfile as locustfile


def test_locust_user_defines_weighted_tasks_and_exit_listener() -> None:
    user_cls = locustfile.LearnSphereUser
    assert hasattr(user_cls, "on_start")
    assert hasattr(user_cls, "unique_query")
    assert hasattr(user_cls, "cached_query")
    assert hasattr(user_cls, "guardrail_probe")

    task_names = {fn.__name__ for fn in user_cls.tasks}
    assert {"unique_query", "cached_query", "guardrail_probe"}.issubset(task_names)

    # Listener passes when fail_ratio <= 0.01 and exits 1 when fail_ratio > 0.01
    ok_env = SimpleNamespace(
        stats=SimpleNamespace(total=SimpleNamespace(fail_ratio=0.005)),
        process_exit_code=0,
    )
    locustfile.enforce_failure_threshold(ok_env)
    assert ok_env.process_exit_code == 0

    bad_env = SimpleNamespace(
        stats=SimpleNamespace(total=SimpleNamespace(fail_ratio=0.05)),
        process_exit_code=0,
    )
    locustfile.enforce_failure_threshold(bad_env)
    assert bad_env.process_exit_code == 1
