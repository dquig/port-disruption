import logging
import time
from contextlib import contextmanager


@contextmanager
def log_task(task_name: str, logger: logging.Logger):
    logger.info(f"Starting: {task_name}")
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"Completed: {task_name} in {elapsed:.2f}s")
