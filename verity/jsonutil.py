"""Tolerant JSON extraction for models that wrap JSON in prose or code fences."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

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


def conform(data: Any, shape: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a model's JSON to the object a prompt asked for, so an odd reply degrades a step instead of crashing a run.
    `shape` maps each key to str, [str] or [dict]. Values that can't be coerced are dropped, so .get() defaults apply.
    Keys outside the shape pass through untouched."""
    if isinstance(data, list):
        wrapped = next((d for d in data if isinstance(d, dict) and any(k in shape for k in d)), None)
        rows = [k for k, t in shape.items() if t == [dict]]
        data = wrapped if wrapped is not None else {rows[0]: data} if len(rows) == 1 else {}
    if not isinstance(data, dict):
        return {}
    out = {k: v for k, v in data.items() if k not in shape}
    for k, want in shape.items():
        v = data.get(k)
        if want is str:
            v = str(v).strip() if isinstance(v, (str, int, float)) and not isinstance(v, bool) else ""
        else:
            v = v if isinstance(v, list) else [v]
            if want == [dict]:
                v = [x for x in v if isinstance(x, dict)]
            else:  # [str]; some models wrap each string in an object: {"question": "..."}
                v = [next((y for y in x.values() if isinstance(y, str)), "") if isinstance(x, dict) else x for x in v]
                v = [x.strip() for x in v if isinstance(x, str) and x.strip()]
        if v:
            out[k] = v
    return out
