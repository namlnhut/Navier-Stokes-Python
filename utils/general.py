"""
General utility functions for memory management and error handling.
"""

import gc
import torch
from config.config import logger


def aggressive_memory_cleanup():
    """
    Perform ultra-aggressive memory cleanup for GPU and CPU.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()


def safe_execution(func, *args, **kwargs):
    """
    Execute a function with error handling and memory cleanup.

    Args:
        func: Function to execute.
        *args, **kwargs: Arguments for the function.

    Returns:
        Result of the function or None if error occurs.
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        logger.error(f"Error in {func.__name__}: {str(e)}")
        aggressive_memory_cleanup()
        return None