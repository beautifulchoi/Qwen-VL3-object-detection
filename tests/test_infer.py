import json
import tempfile
import unittest
from pathlib import Path
from typing import final
from unittest.mock import patch

from tools.infer import DEFAULT_OUTPUT_PATH, build_text_message, load_questions, run_inference


@final
class SequentialGenerator:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.messages: list[list[dict[str, object]]] = []

    def generate(self, messages: list[dict[str, object]]) -> str:
        self.messages.append(messages)
        return self.responses[len(self.messages) - 1]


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
