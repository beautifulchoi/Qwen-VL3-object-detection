import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tools import gpu_memory_experiment as experiment


MEMORY = [{"allocated_bytes": 10, "reserved_bytes": 20}]
GPU = [{"index": 0, "name": "Fake GPU", "total_memory_bytes": 100}]


class FakeInputs(dict[str, object]):
    def to(self, _device: str) -> "FakeInputs":
        return self


class FakeProcessor:
    @classmethod
    def from_pretrained(cls, _model_name: str) -> "FakeProcessor":
        return cls()

    def apply_chat_template(self, *_args: object, **_kwargs: object) -> FakeInputs:
        return FakeInputs(input_ids=[])


class FakeModel:
    device: str = "cuda:0"

    @classmethod
    def from_pretrained(cls, _model_name: str, **_kwargs: object) -> "FakeModel":
        return cls()

    def generate(self, **_kwargs: object) -> None:
        return None


def fake_transformers_module() -> types.ModuleType:
    module = types.ModuleType("transformers")
    setattr(module, "AutoProcessor", FakeProcessor)
    setattr(module, "Qwen3VLForConditionalGeneration", FakeModel)
    return module


class GpuMemoryExperimentTests(unittest.TestCase):
    def test_run_trial_records_missing_transformers_as_model_load_failure(self) -> None:
        with patch.dict(sys.modules, {"transformers": None}):
            with patch.object(experiment, "clear_cuda"), patch.object(
                experiment, "gpu_metadata", return_value=GPU
            ), patch.object(experiment, "memory_snapshot", return_value=MEMORY), patch.object(
                experiment, "peak_memory_snapshot", return_value=MEMORY
            ), patch.object(torch.cuda, "device_count", return_value=1), patch.object(
                torch.cuda, "reset_peak_memory_stats"
            ):
                result = experiment.run_trial(8, 64, 4)

        self.assertEqual(result["status"], "runtime_failure")
        self.assertEqual(result["failure_stage"], "model_load")
        self.assertEqual(result["failure_type"], "ModuleNotFoundError")
        failure_message = result["failure_message"]
        if failure_message is None:
            self.fail("expected the missing-module message")
        self.assertIn("transformers", failure_message)

    def test_run_trial_records_post_generation_measurement_runtime_failure(self) -> None:
        with patch.dict(sys.modules, {"transformers": fake_transformers_module()}):
            with patch.object(experiment, "clear_cuda"), patch.object(
                experiment, "gpu_metadata", return_value=GPU
            ), patch.object(
                experiment,
                "memory_snapshot",
                side_effect=[MEMORY, RuntimeError("post-generation memory unavailable")],
            ), patch.object(experiment, "peak_memory_snapshot", return_value=MEMORY):
                with patch.object(torch.cuda, "reset_peak_memory_stats"):
                    result = experiment.run_trial(8, 64, 4)

        self.assertEqual(result["status"], "runtime_failure")
        self.assertEqual(result["failure_type"], "RuntimeError")
        self.assertEqual(result["failure_message"], "post-generation memory unavailable")

    def test_main_continues_after_escaped_trial_failure_and_writes_json_array(self) -> None:
        successful_trial = {
            "budget_gib": 6,
            "cpu_memory_gib": 64,
            "model": experiment.MODEL_NAME,
            "status": "success",
            "gpu_max_memory": {"0": "6GiB"},
            "gpus": GPU,
            "memory_before": MEMORY,
            "memory_after": MEMORY,
            "memory_peak": MEMORY,
            "failure_stage": None,
            "failure_type": None,
            "failure_message": None,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "results.json"
            args = argparse.Namespace(
                gpu_budgets=(8, 6),
                cpu_memory_gib=64,
                max_new_tokens=4,
                output=output_path,
            )
            with patch.object(experiment, "parse_args", return_value=args), patch.object(
                torch.cuda, "is_available", return_value=True
            ), patch.object(
                experiment,
                "run_trial",
                side_effect=[ImportError("transformers unavailable"), successful_trial],
            ):
                exit_code = experiment.main()

            results = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual([result["budget_gib"] for result in results], [8, 6])
        self.assertEqual(results[0]["status"], "runtime_failure")
        self.assertEqual(results[0]["failure_stage"], "outer_loop")
        self.assertEqual(results[0]["failure_type"], "ImportError")
        self.assertEqual(results[0]["failure_message"], "transformers unavailable")
        self.assertEqual(results[1], successful_trial)


if __name__ == "__main__":
    unittest.main()
