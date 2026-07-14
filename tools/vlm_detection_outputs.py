# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module, metadata
from pathlib import Path
from typing import Mapping

try:
    from .vlm_detection_core import DetectionPrompt, parse_raw_response, relative_to_pixel_box
    from .vlm_detection_render import draw_detections
    from .vlm_detection_types import JsonValue
except ImportError:
    from vlm_detection_core import DetectionPrompt, parse_raw_response, relative_to_pixel_box
    from vlm_detection_render import draw_detections
    from vlm_detection_types import JsonValue


@dataclass(slots=True)
class RunCounts:
    attempted: int = 0
    successful_parses: int = 0
    failed_parses: int = 0
    total_detections: int = 0
    invalid_boxes_discarded: int = 0


@dataclass(frozen=True, slots=True)
class PredictionOutcome:
    record: dict[str, JsonValue]
    parse_status: str
    detection_count: int
    discarded_count: int


def prepare_output_paths(
    output_dir: Path,
    images_output_dir: Path,
    raw_path: Path,
    predictions_path: Path,
    summary_path: Path,
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    images_output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        return
    existing = [path for path in (raw_path, predictions_path, summary_path) if path.exists()]
    if len(existing) > 0:
        paths = ", ".join(str(path) for path in existing)
        raise SystemExit(f"refusing to overwrite existing outputs: {paths}")


def raw_record(job, model: str, raw_response: str) -> dict[str, str]:
    return {
        "image": str(job.image_path),
        "prompt_id": job.prompt_id,
        "user_prompt": job.user_prompt.text,
        "model_prompt": job.model_prompt,
        "model": model,
        "raw_response": raw_response,
    }


def prediction_record(job, model: str, raw_response: str, images_output_dir: Path) -> PredictionOutcome:
    parsed = parse_raw_response(raw_response, job.user_prompt.labels)
    rendered_path = images_output_dir / f"{job.image_path.stem}__{job.prompt_id}.jpg"
    draw_detections(job.image_path, rendered_path, parsed.detections)
    width, height = image_size(job.image_path)
    detections: list[JsonValue] = []
    for detection in parsed.detections:
        relative: list[JsonValue] = list(detection.bbox_relative)
        original: list[JsonValue] = list(detection.original_bbox_relative)
        pixel: list[JsonValue] = list(relative_to_pixel_box(detection.bbox_relative, width=width, height=height))
        detections.append(
            {
                "label": detection.label,
                "bbox_relative": relative,
                "bbox_relative_original": original,
                "bbox_pixel": pixel,
            }
        )
    record: dict[str, JsonValue] = {
        "image": str(job.image_path),
        "prompt_id": job.prompt_id,
        "requested_classes": list(job.user_prompt.labels),
        "detections": detections,
        "rendered_image": str(rendered_path),
        "parse_status": parsed.status,
        "warnings": list(parsed.warnings),
        "parse_error": parsed.parse_error,
        "model": model,
    }
    return PredictionOutcome(record, parsed.status, len(parsed.detections), parsed.discarded)


def write_jsonl(handle, record: Mapping[str, JsonValue]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def image_size(path: Path) -> tuple[int, int]:
    image_module = import_module("PIL.Image")
    with image_module.open(path) as image:
        return image.size


def run_summary(
    model: str,
    start_time: datetime,
    end_time: datetime,
    image_paths: tuple[Path, ...],
    prompts: tuple[DetectionPrompt, ...],
    counts: RunCounts,
    output_dir: Path,
) -> dict[str, JsonValue]:
    return {
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "repository_commit": command_text(["git", "rev-parse", "HEAD"]),
        "model_checkpoint": model,
        "runtime": runtime_info(),
        "dependency_versions": dependency_versions(),
        "gpu_information": command_text(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"]),
        "num_images": len(image_paths),
        "num_prompts": len(prompts),
        "attempted_image_prompt_pairs": counts.attempted,
        "successful_parses": counts.successful_parses,
        "failed_parses": counts.failed_parses,
        "total_detections": counts.total_detections,
        "invalid_boxes_discarded": counts.invalid_boxes_discarded,
        "output_directory": str(output_dir),
        "flash_attention_status": "standalone flash-attn not installed; vLLM kernels used; FlashInfer sampler disabled by default",
    }


def validate_outputs(predictions_path: Path, raw_path: Path, summary_path: Path) -> None:
    raw_records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prediction_records = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if len(raw_records) != len(prediction_records):
        raise SystemExit("raw response and prediction counts differ")
    if summary["attempted_image_prompt_pairs"] != len(raw_records):
        raise SystemExit("summary attempted count does not match JSONL outputs")
    for record in prediction_records:
        _validate_prediction_record(record)


def runtime_info() -> dict[str, JsonValue]:
    return {
        "operating_system": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "cuda": command_text(["nvcc", "--version"]),
        "torch_cuda": torch_status(),
    }


def dependency_versions() -> dict[str, JsonValue]:
    packages = ("torch", "transformers", "accelerate", "qwen-vl-utils", "vllm", "Pillow")
    versions: dict[str, JsonValue] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def torch_status() -> str:
    torch = import_module("torch")
    return f"{torch.__version__}, cuda={torch.version.cuda}, available={torch.cuda.is_available()}"


def command_text(command: list[str]) -> str:
    try:
        result = subprocess.run(command, check=False, text=True, capture_output=True)
    except OSError as error:
        return str(error)
    output = result.stdout.strip()
    error_output = result.stderr.strip()
    return output if output != "" else error_output


def _validate_prediction_record(record) -> None:
    image_module = import_module("PIL.Image")
    rendered_path = Path(record["rendered_image"])
    if not rendered_path.exists():
        raise SystemExit(f"rendered image is missing: {rendered_path}")
    with image_module.open(rendered_path) as image:
        image.verify()
    requested = {label.casefold() for label in record["requested_classes"]}
    width, height = image_size(Path(record["image"]))
    for detection in record["detections"]:
        if detection["label"].casefold() not in requested:
            raise SystemExit(f"unrequested label in predictions: {detection['label']}")
        x_min, y_min, x_max, y_max = detection["bbox_pixel"]
        if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
            raise SystemExit(f"pixel box outside image bounds: {detection['bbox_pixel']}")
