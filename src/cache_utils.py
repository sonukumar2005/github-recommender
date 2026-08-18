"""
cache_utils.py
--------------
A tiny JSON-file cache with a time-to-live (TTL). Used so that repeated
or repeated-topic queries don't re-hit the GitHub API every time, and so
we have *something* to fall back on if the API is down or rate-limited.

This is intentionally simple (no Redis/DB dependency) since the whole
app is a single-process Streamlit demo.
"""

import os
import json
import time
from typing import Any, Optional

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
DEFAULT_TTL_SECONDS = 60 * 30  # 30 minutes


def _cache_path(key: str) -> str:
    safe_key = "".join(c if c.isalnum() else "_" for c in key.lower())
    return os.path.join(CACHE_DIR, f"{safe_key}.json")


def get(key: str, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> Optional[Any]:
    """Return cached value if present and not expired, else None."""
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if time.time() - payload["cached_at"] > ttl_seconds:
            return None
        return payload["value"]
    except (json.JSONDecodeError, KeyError, OSError):
        return None


def set(key: str, value: Any) -> None:
    """Save a value to the cache, tagged with the current time."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(key)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"cached_at": time.time(), "value": value}, f)
    except OSError:
        pass  # caching is a nice-to-have, never let it break the app
