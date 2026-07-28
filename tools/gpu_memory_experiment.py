#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Final, Literal, TypedDict

import torch


MODEL_NAME: Final = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_BUDGETS: Final = (8, 6, 4, 3, 2)
FailureStage = Literal["setup", "model_load", "generation", "measurement", "cleanup", "outer_loop"]


class GpuMemory(TypedDict):
    allocated_bytes: int
    reserved_bytes: int


class GpuMetadata(TypedDict):
    index: int
    name: str
    total_memory_bytes: int


class TrialResult(TypedDict):
    budget_gib: int
    cpu_memory_gib: int
    model: str
    status: Literal["success", "cuda_oom", "runtime_failure"]
    gpu_max_memory: dict[str, str]
    gpus: list[GpuMetadata]
    memory_before: list[GpuMemory]
    memory_after: list[GpuMemory]
    memory_peak: list[GpuMemory]
    failure_stage: FailureStage | None
    failure_type: str | None
    failure_message: str | None


def parse_budgets(value: str) -> tuple[int, ...]:
    try:
        budgets = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("--gpu-budgets must be comma-separated integers") from error
    if not budgets or any(budget <= 0 for budget in budgets):
        raise argparse.ArgumentTypeError("--gpu-budgets must contain one or more positive GiB values")
    return budgets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure Qwen3-VL Transformers GPU memory across placement budgets.")
    parser.add_argument("--gpu-budgets", type=parse_budgets, default=DEFAULT_BUDGETS, metavar="GIB,...")
    parser.add_argument("--cpu-memory-gib", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_memory_gib <= 0:
        parser.error("--cpu-memory-gib must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    return args


def gpu_metadata() -> list[GpuMetadata]:
    return [
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
        }
        for index in range(torch.cuda.device_count())
    ]


def memory_snapshot() -> list[GpuMemory]:
    return [
        {
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "reserved_bytes": torch.cuda.memory_reserved(index),
        }
        for index in range(torch.cuda.device_count())
    ]


def peak_memory_snapshot() -> list[GpuMemory]:
    return [
        {
            "allocated_bytes": torch.cuda.max_memory_allocated(index),
            "reserved_bytes": torch.cuda.max_memory_reserved(index),
        }
        for index in range(torch.cuda.device_count())
    ]


def clear_cuda() -> None:
    gc.collect()
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def new_trial_result(budget_gib: int, cpu_memory_gib: int) -> TrialResult:
    return {
        "budget_gib": budget_gib,
        "cpu_memory_gib": cpu_memory_gib,
        "model": MODEL_NAME,
        "status": "success",
        "gpu_max_memory": {},
        "gpus": [],
        "memory_before": [],
        "memory_after": [],
        "memory_peak": [],
        "failure_stage": None,
        "failure_type": None,
        "failure_message": None,
    }


def record_failure(result: TrialResult, stage: FailureStage, error: ImportError | OSError | RuntimeError | ValueError) -> None:
    if result["status"] != "success":
        return
    result["status"] = "cuda_oom" if isinstance(error, torch.OutOfMemoryError) else "runtime_failure"
    result["failure_stage"] = stage
    result["failure_type"] = type(error).__name__
    result["failure_message"] = str(error)


def record_final_measurements(result: TrialResult) -> None:
    try:
        result["memory_after"] = memory_snapshot()
        result["memory_peak"] = peak_memory_snapshot()
    except (OSError, RuntimeError, ValueError) as error:
        record_failure(result, "measurement", error)


def clean_up(result: TrialResult) -> None:
    try:
        clear_cuda()
    except (OSError, RuntimeError, ValueError) as error:
        record_failure(result, "cleanup", error)


def run_trial(
    budget_gib: int,
    cpu_memory_gib: int,
    max_new_tokens: int,
) -> TrialResult:
    result = new_trial_result(budget_gib, cpu_memory_gib)
    model = None
    processor = None
    try:
        try:
            clear_cuda()
            device_count = torch.cuda.device_count()
            result["gpu_max_memory"] = {str(index): f"{budget_gib}GiB" for index in range(device_count)}
            max_memory: dict[int | str, str] = {index: f"{budget_gib}GiB" for index in range(device_count)}
            max_memory["cpu"] = f"{cpu_memory_gib}GiB"
        except (OSError, RuntimeError, ValueError) as error:
            record_failure(result, "setup", error)
        else:
            try:
                result["gpus"] = gpu_metadata()
                result["memory_before"] = memory_snapshot()
                for index in range(device_count):
                    torch.cuda.reset_peak_memory_stats(index)
            except (OSError, RuntimeError, ValueError) as error:
                record_failure(result, "measurement", error)
            else:
                try:
                    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

                    model = Qwen3VLForConditionalGeneration.from_pretrained(
                        MODEL_NAME,
                        torch_dtype="auto",
                        device_map="auto",
                        max_memory=max_memory,
                        offload_state_dict=True,
                        low_cpu_mem_usage=True,
                    )
                    processor = AutoProcessor.from_pretrained(MODEL_NAME)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    record_failure(result, "model_load", error)
                else:
                    try:
                        messages = [{"role": "user", "content": [{"type": "text", "text": "Reply with the word ready."}]}]
                        inputs = processor.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            return_dict=True,
                            return_tensors="pt",
                        ).to(model.device)
                        getattr(model, "generate")(**inputs, max_new_tokens=max_new_tokens)
                    except (OSError, RuntimeError, ValueError) as error:
                        record_failure(result, "generation", error)
    finally:
        del model, processor
        record_final_measurements(result)
        clean_up(result)
    return result


def write_results(output_path: Path, results: list[TrialResult]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this experiment")
    results: list[TrialResult] = []
    for budget_gib in args.gpu_budgets:
        try:
            results.append(run_trial(budget_gib, args.cpu_memory_gib, args.max_new_tokens))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            result = new_trial_result(budget_gib, args.cpu_memory_gib)
            record_failure(result, "outer_loop", error)
            results.append(result)
    write_results(args.output, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
