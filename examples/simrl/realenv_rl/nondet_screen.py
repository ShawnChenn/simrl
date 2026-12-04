"""Screen transitions that introduce unknowable runtime randomness (uuid4 keys/values).

For next-state prediction, a newly appearing UUID is *knowable* iff it already
appears in ``action.arguments`` (caller-supplied / post-injected ID) or in
``state_before``. Otherwise the env generated it at execution time and LWM
cannot be scored fairly under strict match (see env_159 / ``<AUTO>`` notes).

Usage::

    from nondet_screen import has_unknowable_uuid, summarize_unknowable_uuid
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

# Same pattern as rollout_test.metrics._is_uuid_like
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_DESC_RANDOM_RE = re.compile(
    r"(?i)\buuid4?\b|randomly\s+generat|auto[- ]?generat(?:ed)?\s+(?:id|uuid|key)"
)


def is_uuid_like(s: Any) -> bool:
    return isinstance(s, str) and bool(_UUID_RE.match(s))


def action_scalar_values(action: Optional[Mapping[str, Any]]) -> Set[str]:
    values: Set[str] = set()
    if not isinstance(action, Mapping):
        return values

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
        elif node is not None:
            values.add(str(node))

    walk(action.get("arguments", {}))
    return values


def _collect_uuid_strings(node: Any, into: Set[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if is_uuid_like(str(k)):
                into.add(str(k))
            _collect_uuid_strings(v, into)
    elif isinstance(node, list):
        for v in node:
            _collect_uuid_strings(v, into)
    elif is_uuid_like(node):
        into.add(str(node))


def unknowable_uuid_hits(
    state_before: Any,
    state_after: Any,
    action: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Return paths where a new UUID key/value is not knowable from action or S_t."""
    knowable = action_scalar_values(action)
    before_uuids: Set[str] = set()
    _collect_uuid_strings(state_before, before_uuids)
    knowable |= before_uuids
    hits: List[Dict[str, str]] = []

    def walk(before: Any, after: Any, path: str) -> None:
        if isinstance(after, dict):
            before_dict = before if isinstance(before, dict) else {}
            for key, value in after.items():
                key_str = str(key)
                child_path = f"{path}/{key_str}" if path else f"/{key_str}"
                if key_str not in before_dict and is_uuid_like(key_str):
                    if key_str not in knowable:
                        hits.append({"kind": "new_key", "path": child_path, "value": key_str})
                walk(before_dict.get(key), value, child_path)
            return
        if isinstance(after, list) and isinstance(before, list):
            for i, (bv, av) in enumerate(zip(before, after)):
                walk(bv, av, f"{path}/{i}")
            # newly appended list elements
            for i in range(len(before), len(after)):
                walk(None, after[i], f"{path}/{i}")
            return
        if is_uuid_like(after) and after != before:
            val = str(after)
            if val not in knowable:
                hits.append({"kind": "new_value", "path": path or "/", "value": val})

    walk(state_before, state_after, "")
    return hits


def has_unknowable_uuid(rec: Mapping[str, Any]) -> bool:
    return bool(
        unknowable_uuid_hits(
            rec.get("state_before"),
            rec.get("state_after"),
            rec.get("action"),
        )
    )


def tool_desc_claims_random(rec: Mapping[str, Any]) -> bool:
    """Soft signal: matched tool description mentions uuid/random generation."""
    name = (rec.get("action") or {}).get("name") if isinstance(rec.get("action"), dict) else None
    for t in rec.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") or {}
        if fn.get("name") == name:
            return bool(_DESC_RANDOM_RE.search(str(fn.get("description") or "")))
    return False


def summarize_unknowable_uuid(rec: Mapping[str, Any]) -> Dict[str, Any]:
    hits = unknowable_uuid_hits(
        rec.get("state_before"), rec.get("state_after"), rec.get("action")
    )
    return {
        "has_unknowable_uuid": bool(hits),
        "n_hits": len(hits),
        "hits": hits[:8],
        "tool_desc_claims_random": tool_desc_claims_random(rec),
        "op": rec.get("op") or (rec.get("action") or {}).get("name"),
        "env_id": rec.get("env_id"),
    }
