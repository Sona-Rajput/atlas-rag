"""Exponential backoff with jitter for transient upstream failures."""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable


def _compute_delay(attempt: int, base_delay: float, max_delay: float) -> float:
    exp_delay = min(max_delay, base_delay * (2**attempt))
    return random.uniform(0.0, exp_delay)


def retry_sync[T](
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Callable[[BaseException], bool] | None = None,
) -> T:
    """Execute a synchronous callable with exponential backoff and full jitter."""
    for attempt in range(max_attempts):
        try:
            return operation()
        except retry_on as exc:
            is_last = attempt >= max_attempts - 1
            if is_last or (should_retry is not None and not should_retry(exc)):
                raise
            time.sleep(_compute_delay(attempt, base_delay, max_delay))
    raise AssertionError("Unreachable retry loop exit")


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Callable[[BaseException], bool] | None = None,
) -> T:
    """Execute an async callable with exponential backoff and full jitter."""
    for attempt in range(max_attempts):
        try:
            return await operation()
        except retry_on as exc:
            is_last = attempt >= max_attempts - 1
            if is_last or (should_retry is not None and not should_retry(exc)):
                raise
            await asyncio.sleep(_compute_delay(attempt, base_delay, max_delay))
    raise AssertionError("Unreachable retry loop exit")
