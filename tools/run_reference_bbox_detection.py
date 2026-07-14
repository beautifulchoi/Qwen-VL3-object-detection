# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from .vlm_detection_core import BBox, parse_reference_response
    from .vlm_detection_outputs import dependency_versions, runtime_info, write_jsonl
    from .vlm_detection_render import draw_detections
except ImportError:
    from vlm_detection_core import BBox, parse_reference_response
    from vlm_detection_outputs import dependency_versions, runtime_info, write_jsonl
    from vlm_detection_render import draw_detections


DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"


@dataclass(frozen=True, slots=True)
class ReferenceInputs:
    reference_image: Path
    target_image: Path
    reference_box: BBox | None


def main() -> int:
    args = _parse_args()
    started = datetime.now(timezone.utc)
    output_dir: Path = args.output_dir
    images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    inputs = ReferenceInputs(args.reference_image, args.target_image, _parse_box(args.reference_box))
    boxed_reference = _prepare_reference_image(inputs, images_dir)

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    processor = import_module("transformers").AutoProcessor.from_pretrained(args.model)
    vllm = import_module("vllm")
    sampling_params = vllm.SamplingParams(temperature=0, top_p=1, max_tokens=args.max_new_tokens, seed=args.seed)
    llm = vllm.LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        limit_mm_per_prompt={"image": 2},
        mm_encoder_tp_mode="data",
    )

    prompt = reference_prompt()
    model_input = _prepare_model_input(boxed_reference, inputs.target_image, prompt, processor)
    outputs = llm.generate([model_input], sampling_params=sampling_params)
    raw_response = outputs[0].outputs[0].text
    parsed = parse_reference_response(raw_response)
    rendered_target = images_dir / f"{inputs.target_image.stem}__reference_match.jpg"
    draw_detections(inputs.target_image, rendered_target, parsed.detections)

    raw_path = output_dir / "raw_response.jsonl"
    prediction_path = output_dir / "prediction.json"
    summary_path = output_dir / "run_summary.json"
    with raw_path.open("w", encoding="utf-8") as raw_file:
        write_jsonl(
            raw_file,
            {
                "reference_image": str(boxed_reference),
                "target_image": str(inputs.target_image),
                "model_prompt": prompt,
                "model": args.model,
                "raw_response": raw_response,
            },
        )
    prediction = {
        "reference_image": str(boxed_reference),
        "target_image": str(inputs.target_image),
        "detections": [
            {
                "label": detection.label,
                "bbox_relative": list(detection.bbox_relative),
                "bbox_relative_original": list(detection.original_bbox_relative),
            }
            for detection in parsed.detections
        ],
        "rendered_image": str(rendered_target),
        "parse_status": parsed.status,
        "warnings": list(parsed.warnings),
        "parse_error": parsed.parse_error,
        "model": args.model,
    }
    prediction_path.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "start_time": started.isoformat(),
                "end_time": datetime.now(timezone.utc).isoformat(),
                "model_checkpoint": args.model,
                "runtime": runtime_info(),
                "dependency_versions": dependency_versions(),
                "reference_image": str(boxed_reference),
                "target_image": str(inputs.target_image),
                "parse_status": parsed.status,
                "total_detections": len(parsed.detections),
                "output_directory": str(output_dir),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-image", type=Path, required=True)
    parser.add_argument("--target-image", type=Path, required=True)
    parser.add_argument("--reference-box", help="optional x1,y1,x2,y2 pixel box to draw on the reference image")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_reference_bbox"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for path in (args.reference_image, args.target_image):
        if not path.exists():
            parser.error(f"image does not exist: {path}")
    if args.gpu_memory_utilization <= 0 or args.gpu_memory_utilization > 1:
        parser.error("--gpu-memory-utilization must be greater than 0 and at most 1")
    return args


def _parse_box(text: str | None) -> BBox | None:
    if text is None:
        return None
    values = [float(part.strip()) for part in text.split(",")]
    if len(values) != 4:
        raise SystemExit("--reference-box must contain four comma-separated numbers")
    x_min, y_min, x_max, y_max = values
    if x_min >= x_max or y_min >= y_max:
        raise SystemExit("--reference-box must satisfy x1 < x2 and y1 < y2")
    return x_min, y_min, x_max, y_max


def _prepare_reference_image(inputs: ReferenceInputs, images_dir: Path) -> Path:
    if inputs.reference_box is None:
        return inputs.reference_image
    image_module = import_module("PIL.Image")
    draw_module = import_module("PIL.ImageDraw")
    target = images_dir / f"{inputs.reference_image.stem}__boxed_reference.jpg"
    with image_module.open(inputs.reference_image) as image:
        rendered = image.convert("RGB")
    draw = draw_module.Draw(rendered)
    draw.rectangle(inputs.reference_box, outline="red", width=5)
    rendered.save(target)
    return target


def reference_prompt() -> str:
    return (
        "Image 1 contains one reference object highlighted by a red bounding box. "
        "Infer the same fine-grained visual class or type of the boxed object, not the exact same physical object identity. "
        "For example, if the boxed object is a golden retriever, find all golden retrievers or very similar retriever-type dogs, not every dog and not only that one individual dog. "
        "Image 2 is the search image. Locate every object in Image 2 from the same breed, model, subtype, or visually similar category as the boxed reference. "
        'Return only a valid JSON array. Each element must be exactly {"bbox_2d": [x1, y1, x2, y2], "label": "<inferred same class/type>"}. '
        'The label should name the inferred class/type, such as "golden retriever" when appropriate. '
        "Use relative coordinates from 0 to 1000 for Image 2. Return [] when no same-class or same-type object is visible."
    )


def _prepare_model_input(reference_image: Path, target_image: Path, prompt: str, processor):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(reference_image)},
                {"type": "image", "image": str(target_image)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    process_vision_info = import_module("qwen_vl_utils").process_vision_info
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    mm_data = {}
    if image_inputs:
        mm_data["image"] = image_inputs
    if video_inputs:
        mm_data["video"] = video_inputs
    return {"prompt": text, "multi_modal_data": mm_data, "mm_processor_kwargs": video_kwargs}


if __name__ == "__main__":
    raise SystemExit(main())
