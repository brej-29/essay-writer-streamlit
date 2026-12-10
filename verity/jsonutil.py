"""Tolerant JSON extraction for models that wrap JSON in prose or code fences."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def _balanced_slice(text: str) -> Optional[str]:
    """Return the first balanced {...} or [...] block in text."""
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def _loads(s: str) -> Any:
    try:
        return json.loads(s)
    except Exception:
        pass
    # common repairs: trailing commas, smart quotes
    s2 = re.sub(r",\s*([}\]])", r"\1", s)
    s2 = s2.replace("“", '"').replace("”", '"')
    try:
        return json.loads(s2)
    except Exception:
        return None


def extract_json(text: str) -> Any:
    if not text:
        return None
    text = text.strip()
    # strip <think>...</think> blocks emitted by some reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    val = _loads(text)
    if val is not None:
        return val
    for m in _FENCE.finditer(text):
        val = _loads(m.group(1).strip())
        if val is not None:
            return val
    block = _balanced_slice(text)
    if block:
        return _loads(block)
    return None
