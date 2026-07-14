# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TypeAlias

try:
    from .vlm_detection_types import JsonValue
except ImportError:
    from vlm_detection_types import JsonValue


@dataclass(frozen=True, slots=True)
class JsonArrayResult:
    items: list[JsonValue]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class JsonParseFailure:
    message: str


JsonArrayParseResult: TypeAlias = JsonArrayResult | JsonParseFailure


def load_json_array(raw_response: str) -> JsonArrayParseResult:
    candidates = (raw_response, _strip_markdown_fence(raw_response), _extract_first_array(raw_response))
    failures: list[str] = []
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as error:
            failures.append(str(error))
            continue
        match parsed:
            case list() as items:
                return JsonArrayResult(items=items)
            case _:
                failures.append("top-level JSON value is not an array")
    recovered = _recover_truncated_array(raw_response)
    if recovered is not None:
        return JsonArrayResult(
            items=recovered,
            warnings=("recovered complete items from a truncated JSON array",),
        )
    return JsonParseFailure("; ".join(failures) if failures else "no JSON array found")


def _strip_markdown_fence(text: str) -> str | None:
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return None
    lines = stripped.splitlines()
    if len(lines) < 3:
        return None
    return "\n".join(lines[1:-1]).strip()


def _extract_first_array(text: str) -> str | None:
    start = text.find("[")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            escaped = char == "\\" and not escaped
            if char == '"' and not escaped:
                in_string = False
            elif char != "\\":
                escaped = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _recover_truncated_array(text: str) -> list[JsonValue] | None:
    candidate = _strip_markdown_fence(text) or text
    start = candidate.find("[")
    if start < 0:
        return None
    last_object_end = _last_complete_top_level_object(candidate, start)
    if last_object_end is None:
        return None
    recovered_text = candidate[start : last_object_end + 1] + "]"
    try:
        parsed = json.loads(recovered_text)
    except json.JSONDecodeError:
        return None
    match parsed:
        case list() as items if len(items) > 0:
            return items
        case _:
            return None


def _last_complete_top_level_object(text: str, array_start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    last_object_end: int | None = None
    for index, char in enumerate(text[array_start:], start=array_start):
        if in_string:
            escaped = char == "\\" and not escaped
            if char == '"' and not escaped:
                in_string = False
            elif char != "\\":
                escaped = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            if char == "}" and depth == 2:
                last_object_end = index
            depth -= 1
            if depth <= 0:
                return None
    return last_object_end
