# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Final, TypeAlias, TypeGuard

try:
    from .vlm_detection_json import JsonArrayResult, load_json_array
    from .vlm_detection_types import JsonValue
except ImportError:
    from vlm_detection_json import JsonArrayResult, load_json_array
    from vlm_detection_types import JsonValue

BBox: TypeAlias = tuple[float, float, float, float]
PixelBox: TypeAlias = tuple[int, int, int, int]

PROMPT_PATTERN: Final = re.compile(r"^\s*detect\s*\{\s*(?P<body>.*?)\s*\}\s*$", re.IGNORECASE)
LABEL_PATTERN: Final = re.compile(r"\[\s*(?P<label>[^\[\]]+?)\s*\]")
NO_OBJECT_PATTERN: Final = re.compile(
    r"\b(no object belonging to the provided categories|no same[- ]class|no same[- ]type|no matching object)\b",
    re.IGNORECASE,
)
@dataclass(frozen=True, slots=True)
class PromptParseError(Exception):
    line_number: int
    text: str
    reason: str

    def __str__(self) -> str:
        return f"line {self.line_number}: {self.reason}: {self.text}"


@dataclass(frozen=True, slots=True)
class DetectionPrompt:
    line_number: int
    text: str
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    bbox_relative: BBox
    original_bbox_relative: BBox


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    status: str
    detections: tuple[Detection, ...]
    warnings: tuple[str, ...]
    discarded: int
    parse_error: str | None


def parse_detection_prompt(text: str, line_number: int) -> DetectionPrompt:
    match = PROMPT_PATTERN.match(text)
    if match is None:
        raise PromptParseError(line_number=line_number, text=text, reason="expected detect {[class], [class]}")
    body = match.group("body").strip()
    if body == "":
        raise PromptParseError(line_number=line_number, text=text, reason="empty class list")

    labels: list[str] = []
    seen: set[str] = set()
    cursor = 0
    for label_match in LABEL_PATTERN.finditer(body):
        separator = body[cursor : label_match.start()]
        if separator.strip(", \t\r\n") != "":
            raise PromptParseError(line_number=line_number, text=text, reason="malformed class list")
        if cursor > 0 and "," not in separator:
            raise PromptParseError(line_number=line_number, text=text, reason="missing comma between classes")
        label = label_match.group("label").strip()
        if label == "":
            raise PromptParseError(line_number=line_number, text=text, reason="empty class label")
        normalized = label.casefold()
        if normalized not in seen:
            seen.add(normalized)
            labels.append(label)
        cursor = label_match.end()

    tail = body[cursor:]
    if len(labels) == 0:
        raise PromptParseError(line_number=line_number, text=text, reason="empty class list")
    if tail.strip(", \t\r\n") != "":
        raise PromptParseError(line_number=line_number, text=text, reason="malformed class list")
    return DetectionPrompt(line_number=line_number, text=text.strip(), labels=tuple(labels))


def parse_prompt_lines(lines: list[str]) -> tuple[DetectionPrompt, ...]:
    prompts: list[DetectionPrompt] = []
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        prompts.append(parse_detection_prompt(line, line_number=index))
    return tuple(prompts)


def build_model_prompt(labels: tuple[str, ...]) -> str:
    quoted = ", ".join(f'"{label}"' for label in labels)
    return (
        f"Locate every instance that belongs to the following categories: {quoted}. "
        'Return only a valid JSON array. Each element must be exactly {"bbox_2d": [x1, y1, x2, y2], '
        '"label": "<requested class>"}. Use relative coordinates from 0 to 1000. '
        "Return [] when none are visible."
    )


def parse_raw_response(raw_response: str, requested_labels: tuple[str, ...]) -> ParsedResponse:
    requested_by_casefold = {label.casefold(): label for label in requested_labels}
    if _is_no_object_response(raw_response):
        return ParsedResponse("empty", (), (), 0, None)
    parsed_json = load_json_array(raw_response)
    if isinstance(parsed_json, JsonArrayResult):
        return _parse_items(parsed_json.items, _requested_label_resolver(requested_by_casefold), parsed_json.warnings)
    return ParsedResponse("parse_error", (), (), 0, parsed_json.message)


def parse_reference_response(raw_response: str) -> ParsedResponse:
    if _is_no_object_response(raw_response):
        return ParsedResponse("empty", (), (), 0, None)
    parsed_json = load_json_array(raw_response)
    if isinstance(parsed_json, JsonArrayResult):
        return _parse_items(parsed_json.items, _reference_label_resolver, parsed_json.warnings)
    return ParsedResponse("parse_error", (), (), 0, parsed_json.message)


def relative_to_pixel_box(bbox: BBox, width: int, height: int) -> PixelBox:
    x_min, y_min, x_max, y_max = bbox
    return (
        _clamp(round(x_min / 1000 * width), 0, width),
        _clamp(round(y_min / 1000 * height), 0, height),
        _clamp(round(x_max / 1000 * width), 0, width),
        _clamp(round(y_max / 1000 * height), 0, height),
    )


def _parse_items(
    items: list[JsonValue],
    label_resolver: Callable[[str, int], LabelParseResult],
    initial_warnings: tuple[str, ...] = (),
) -> ParsedResponse:
    detections: list[Detection] = []
    warnings: list[str] = list(initial_warnings)
    discarded = 0
    for index, item in enumerate(items):
        match item:
            case {"bbox_2d": [x_min, y_min, x_max, y_max], "label": str(label)}:
                warning = _append_detection(
                    detections,
                    label_resolver,
                    label,
                    (x_min, y_min, x_max, y_max),
                    index,
                )
                if warning is not None:
                    warnings.append(warning)
                    discarded += 1
            case _:
                warnings.append(f"item {index}: expected object with bbox_2d and label")
                discarded += 1
    status = "ok" if len(detections) > 0 and len(warnings) == 0 else "partial" if len(detections) > 0 else "empty"
    return ParsedResponse(status, tuple(detections), tuple(warnings), discarded, None)


def _is_no_object_response(raw_response: str) -> bool:
    stripped = raw_response.strip().rstrip(".")
    return NO_OBJECT_PATTERN.search(stripped) is not None


def _append_detection(
    detections: list[Detection],
    label_resolver: Callable[[str, int], LabelParseResult],
    label: str,
    raw_bbox: tuple[JsonValue, JsonValue, JsonValue, JsonValue],
    index: int,
) -> str | None:
    label_result = label_resolver(label, index)
    match label_result:
        case LabelParseFailure(message=message):
            return message
        case LabelParseSuccess(value=value):
            parsed_label = value
    bbox = _bbox_from_json(raw_bbox)
    match bbox:
        case BBoxParseFailure(message=message):
            return f"item {index}: {message}"
        case BBoxParseSuccess(value=value):
            parsed_bbox = value
    x_min, y_min, x_max, y_max = parsed_bbox
    if x_min >= x_max or y_min >= y_max:
        return f"item {index}: bbox_2d must satisfy x_min < x_max and y_min < y_max"
    clamped: BBox = (
        min(1000.0, max(0.0, x_min)),
        min(1000.0, max(0.0, y_min)),
        min(1000.0, max(0.0, x_max)),
        min(1000.0, max(0.0, y_max)),
    )
    detections.append(
        Detection(
            label=parsed_label,
            bbox_relative=clamped,
            original_bbox_relative=parsed_bbox,
        )
    )
    return None


def _requested_label_resolver(requested_by_casefold: dict[str, str]) -> Callable[[str, int], LabelParseResult]:
    def resolve(label: str, index: int) -> LabelParseResult:
        normalized_label = label.casefold()
        if normalized_label not in requested_by_casefold:
            return LabelParseFailure(f"item {index}: label {label!r} was not requested")
        return LabelParseSuccess(requested_by_casefold[normalized_label])

    return resolve


def _reference_label_resolver(label: str, index: int) -> LabelParseResult:
    normalized_label = label.strip()
    if normalized_label == "":
        return LabelParseFailure(f"item {index}: label must not be empty")
    return LabelParseSuccess(normalized_label)


@dataclass(frozen=True, slots=True)
class LabelParseSuccess:
    value: str


@dataclass(frozen=True, slots=True)
class LabelParseFailure:
    message: str


LabelParseResult: TypeAlias = LabelParseSuccess | LabelParseFailure


@dataclass(frozen=True, slots=True)
class BBoxParseSuccess:
    value: BBox


@dataclass(frozen=True, slots=True)
class BBoxParseFailure:
    message: str


BBoxParseResult: TypeAlias = BBoxParseSuccess | BBoxParseFailure


def _bbox_from_json(raw_bbox: tuple[JsonValue, JsonValue, JsonValue, JsonValue]) -> BBoxParseResult:
    raw_x_min, raw_y_min, raw_x_max, raw_y_max = raw_bbox
    if not _is_finite_number(raw_x_min):
        return BBoxParseFailure("bbox_2d must contain four finite numeric values")
    if not _is_finite_number(raw_y_min):
        return BBoxParseFailure("bbox_2d must contain four finite numeric values")
    if not _is_finite_number(raw_x_max):
        return BBoxParseFailure("bbox_2d must contain four finite numeric values")
    if not _is_finite_number(raw_y_max):
        return BBoxParseFailure("bbox_2d must contain four finite numeric values")
    return BBoxParseSuccess((float(raw_x_min), float(raw_y_min), float(raw_x_max), float(raw_y_max)))


def _is_finite_number(value: JsonValue) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _clamp(value: int, lower: int, upper: int) -> int:
    return min(upper, max(lower, value))
