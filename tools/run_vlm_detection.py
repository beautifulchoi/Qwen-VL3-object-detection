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

from vlm_detection_core import (
    DetectionPrompt,
    PromptParseError,
    build_model_prompt,
    parse_detection_prompt,
    parse_prompt_lines,
)
from vlm_detection_outputs import (
    RunCounts,
    prepare_output_paths,
    prediction_record,
    raw_record,
    run_summary,
    validate_outputs,
    write_jsonl,
)


DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


@dataclass(frozen=True, slots=True)
class DetectionJob:
    image_path: Path
    prompt_id: str
    user_prompt: DetectionPrompt
    model_prompt: str


def main() -> int:
    args = _parse_args()
    start_time = datetime.now(timezone.utc)
    output_dir: Path = args.output_dir
    raw_path = output_dir / "raw_responses.jsonl"
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "run_summary.json"
    images_output_dir = output_dir / "images"
    prepare_output_paths(output_dir, images_output_dir, raw_path, predictions_path, summary_path, args.overwrite)

    try:
        prompts = _load_prompts(args)
    except PromptParseError as error:
        raise SystemExit(str(error)) from None
    image_paths = _load_images(args)
    jobs = _build_jobs(image_paths, prompts, args.limit)
    if len(jobs) == 0:
        raise SystemExit("no image-prompt pairs to process")

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    processor = import_module("transformers").AutoProcessor.from_pretrained(args.model)
    vllm = import_module("vllm")
    sampling_params = vllm.SamplingParams(
        temperature=0,
        top_p=1,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    llm = vllm.LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        limit_mm_per_prompt={"image": 1},
        mm_encoder_tp_mode="data",
    )

    counts = RunCounts()
    with raw_path.open("w", encoding="utf-8") as raw_file, predictions_path.open("w", encoding="utf-8") as predictions_file:
        for job in jobs:
            counts.attempted += 1
            model_input = _prepare_model_input(job, processor)
            outputs = llm.generate([model_input], sampling_params=sampling_params)
            raw_response = outputs[0].outputs[0].text
            write_jsonl(raw_file, raw_record(job, args.model, raw_response))
            prediction = prediction_record(job, args.model, raw_response, images_output_dir)
            write_jsonl(predictions_file, prediction.record)
            if prediction.parse_status in {"ok", "partial", "empty"}:
                counts.successful_parses += 1
            else:
                counts.failed_parses += 1
            counts.total_detections += prediction.detection_count
            counts.invalid_boxes_discarded += prediction.discarded_count

    summary = run_summary(
        args.model,
        start_time,
        datetime.now(timezone.utc),
        image_paths,
        prompts,
        counts,
        output_dir,
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    validate_outputs(predictions_path, raw_path, summary_path)
    if counts.attempted == 0:
        raise SystemExit("zero samples were processed")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.image is None) == (args.image_dir is None):
        parser.error("provide exactly one of --image or --image-dir")
    if (args.prompt is None) == (args.prompt_file is None):
        parser.error("provide exactly one of --prompt or --prompt-file")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.gpu_memory_utilization <= 0 or args.gpu_memory_utilization > 1:
        parser.error("--gpu-memory-utilization must be greater than 0 and at most 1")
    return args


def _load_prompts(args: argparse.Namespace) -> tuple[DetectionPrompt, ...]:
    if args.prompt is not None:
        return (parse_detection_prompt(args.prompt, line_number=1),)
    try:
        lines = args.prompt_file.read_text(encoding="utf-8").splitlines()
        return parse_prompt_lines(lines)
    except PromptParseError as error:
        raise SystemExit(str(error)) from error


def _load_images(args: argparse.Namespace) -> tuple[Path, ...]:
    if args.image is not None:
        if not args.image.exists():
            raise SystemExit(f"image does not exist: {args.image}")
        return (args.image,)
    image_paths = tuple(sorted(path for path in args.image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}))
    if len(image_paths) == 0:
        raise SystemExit(f"no images found in {args.image_dir}")
    return image_paths


def _build_jobs(
    image_paths: tuple[Path, ...],
    prompts: tuple[DetectionPrompt, ...],
    limit: int | None,
) -> tuple[DetectionJob, ...]:
    jobs: list[DetectionJob] = []
    for image_path in image_paths:
        for prompt_index, prompt in enumerate(prompts, start=1):
            jobs.append(
                DetectionJob(
                    image_path=image_path,
                    prompt_id=f"prompt_{prompt_index:03d}",
                    user_prompt=prompt,
                    model_prompt=build_model_prompt(prompt.labels),
                )
            )
            if limit is not None and len(jobs) >= limit:
                return tuple(jobs)
    return tuple(jobs)


def _prepare_model_input(job: DetectionJob, processor):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(job.image_path)},
                {"type": "text", "text": job.model_prompt},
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
