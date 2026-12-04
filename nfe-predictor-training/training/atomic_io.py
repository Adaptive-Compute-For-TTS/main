"""Retry atomic replacement when Windows readers briefly deny file deletion.

The temporary file is complete before this function runs. A sharing conflict
must never fall back to truncating the live file or suppress a permanent error.
"""
from __future__ import annotations

import os
import time
from pathlib import Path


def atomic_replace(source: Path, destination: Path, *, timeout: float = 10.0) -> None:
    """Replace a complete file, with bounded backoff for Windows lock errors."""
    deadline = time.monotonic() + timeout
    delay = 0.02
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            # These native codes can result from readers/indexers that opened
            # the destination without FILE_SHARE_DELETE. POSIX ACL errors have
            # no winerror and must propagate immediately.
            if getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.25)
