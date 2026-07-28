import json
import tempfile
import unittest
from pathlib import Path
from typing import final, no_type_check
from unittest.mock import patch

from tools.infer import (
    DEFAULT_OUTPUT_PATH,
    TransformersTextGenerator,
    build_text_message,
    load_questions,
    run_inference,
)


@final
class SequentialGenerator:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.messages: list[list[dict[str, object]]] = []

    def generate(self, messages: list[dict[str, object]]) -> str:
        self.messages.append(messages)
        return self.responses[len(self.messages) - 1]


@final
class FakeBatch:
    def __init__(self) -> None:
        self.input_ids = [[10, 11]]
        self.device: str | None = None

    def to(self, device: str) -> "FakeBatch":
        self.device = device
        return self

    def keys(self) -> tuple[str]:
        return ("input_ids",)

    def __getitem__(self, key: str) -> list[list[int]]:
        return self.input_ids


@final
class FakeProcessor:
    def __init__(self, batch: FakeBatch) -> None:
        self.batch = batch
        self.messages: list[dict[str, object]] = []
        self.template_kwargs: dict[str, bool | str] = {}
        self.decoded_token_ids: list[list[int]] = []
        self.decode_kwargs: dict[str, bool] = {}

    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs: bool | str) -> FakeBatch:
        self.messages = messages
        self.template_kwargs = kwargs
        return self.batch

    def batch_decode(self, token_ids: list[list[int]], **kwargs: bool) -> list[str]:
        self.decoded_token_ids = token_ids
        self.decode_kwargs = kwargs
        return ["decoded response"]


@final
class FakeModel:
    device = "fake-device"

    def __init__(self) -> None:
        self.generate_kwargs: dict[str, int | list[list[int]]] = {}

    def generate(self, **kwargs: int | list[list[int]]) -> list[list[int]]:
        self.generate_kwargs = kwargs
        return [[10, 11, 20, 21]]


class InferTests(unittest.TestCase):
    def test_default_output_path_uses_approved_filename(self) -> None:
        self.assertEqual(
            DEFAULT_OUTPUT_PATH,
            Path(__file__).resolve().parents[1] / "tools" / "inference_results.json",
        )

    def test_load_questions_skips_blank_lines_and_comments_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            question_path = Path(temporary_directory) / "questions.txt"
            question_path.write_text(
                "\n# Ignore this comment\n first question \n   \n# Another comment\nsecond question\n",
                encoding="utf-8",
            )

            questions = load_questions(question_path)

        self.assertEqual(questions, ["first question", "second question"])

    def test_load_questions_rejects_file_without_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            question_path = Path(temporary_directory) / "empty-questions.txt"
            question_path.write_text("\n# only a comment\n  \n", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_questions(question_path)

    def test_build_text_message_contains_only_text_content(self) -> None:
        message = build_text_message("What is the capital of France?")

        self.assertEqual(
            message,
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "What is the capital of France?"}],
                }
            ],
        )
        content_types = [item["type"] for item in message[0]["content"]]
        self.assertNotIn("image", content_types)
        self.assertNotIn("video", content_types)

    @no_type_check
    def test_transformers_generator_uses_text_template_and_decodes_new_tokens(self) -> None:
        batch = FakeBatch()
        processor = FakeProcessor(batch)
        model = FakeModel()
        message = build_text_message("Say hello")

        response = TransformersTextGenerator(model, processor).generate(message)

        self.assertEqual(response, "decoded response")
        self.assertEqual(processor.messages, message)
        self.assertEqual(
            processor.template_kwargs,
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": True,
                "return_tensors": "pt",
            },
        )
        self.assertEqual(batch.device, model.device)
        self.assertEqual(model.generate_kwargs, {"input_ids": [[10, 11]], "max_new_tokens": 128})
        self.assertEqual(processor.decoded_token_ids, [[20, 21]])
        self.assertEqual(
            processor.decode_kwargs,
            {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
        )

    def test_run_inference_generates_one_ordered_response_per_question(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            question_path = directory / "questions.txt"
            output_path = directory / "results.json"
            question_path.write_text("first\nsecond\nthird\n", encoding="utf-8")
            generator = SequentialGenerator(["answer 1", "answer 2", "answer 3"])

            with patch("tools.infer.load_model", return_value=generator) as load_model:
                records = run_inference(question_path, output_path)

        load_model.assert_called_once_with()
        self.assertEqual(
            records,
            [
                {"question": "first", "response": "answer 1"},
                {"question": "second", "response": "answer 2"},
                {"question": "third", "response": "answer 3"},
            ],
        )
        self.assertEqual(len(generator.messages), 3)

    def test_run_inference_writes_reloadable_ordered_json_array(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            question_path = directory / "questions.txt"
            output_path = directory / "results.json"
            question_path.write_text("alpha\nbeta\n", encoding="utf-8")
            generator = SequentialGenerator(["A", "B"])

            with patch("tools.infer.load_model", return_value=generator):
                run_inference(question_path, output_path)

            reloaded_records = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(
            reloaded_records,
            [
                {"question": "alpha", "response": "A"},
                {"question": "beta", "response": "B"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
