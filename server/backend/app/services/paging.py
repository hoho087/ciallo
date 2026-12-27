"""Size-bounded paging of conversation messages.

A DataChannel message has a hard size limit negotiated by the peers (commonly 256 KiB), and a
JSON-RPC response must fit in one message. Pages are therefore cut by count *and* by encoded
size, newest first, so the client always receives the most recent part of a conversation and
can ask for older pages with `before`.
"""

from __future__ import annotations

import json

PAGE_BUDGET_BYTES = 160 * 1024     # leaves headroom under 256 KiB for the envelope and other fields
TRUNCATION_NOTE = "\n\n…（內容過長，已截斷）"


def encoded_size(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _shrink(message: dict, budget: int) -> dict:
    """Make one oversized message fit the budget: trim reasoning first, then content."""
    m = dict(message)
    for field in ("reasoning", "content"):
        text = m.get(field) or ""
        if not text or encoded_size(m) <= budget:
            continue
        m["truncated"] = True
        # Characters take 1 to 6 bytes once encoded (ASCII, CJK, JSON escapes), so the longest
        # prefix that fits is searched for by its real size instead of being estimated.
        room = budget - encoded_size(m | {field: ""})
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if encoded_size(text[:mid] + TRUNCATION_NOTE) - 2 <= room:    # 2 = the quotes
                low = mid
            else:
                high = mid - 1
        m[field] = text[:low] + TRUNCATION_NOTE
    return m


def page_messages(newest_first: list[dict], limit: int, budget: int = PAGE_BUDGET_BYTES) -> tuple[list[dict], bool]:
    """Take messages from newest to oldest until `limit` or `budget` is reached.

    `newest_first` may hold one row more than `limit` so that "more exists" can be detected.
    Returns the page in chronological order and whether older messages remain.
    """
    page: list[dict] = []
    used = 0
    for i, message in enumerate(newest_first):
        size = encoded_size(message)
        if page and (len(page) >= limit or used + size > budget):
            return list(reversed(page)), True
        if size > budget:
            message = _shrink(message, budget)
            size = encoded_size(message)
        page.append(message)
        used += size
    return list(reversed(page)), False
