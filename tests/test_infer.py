import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import final, no_type_check
from unittest.mock import patch

from tools.infer import (
    DEFAULT_IMAGE_QUESTION,
    DEFAULT_VIDEO_QUESTION,
    DEFAULT_OUTPUT_PATH,
    TransformersTextGenerator,
    build_image_message,
    build_text_message,
    build_video_message,
    load_questions,
    parse_args,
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
class FakeMediaProcessor:
    image_processor = type("FakeImageProcessor", (), {"patch_size": 14})()

    def __init__(self, batch: FakeBatch) -> None:
        self.batch = batch
        self.template_messages: list[dict[str, object]] = []
        self.processor_kwargs: dict[str, object] = {}

    def apply_chat_template(self, messages: list[dict[str, object]], **_kwargs: bool | str) -> str:
        self.template_messages = messages
        return "formatted multimodal prompt"

    def __call__(self, **kwargs: object) -> FakeBatch:
        self.processor_kwargs = kwargs
        return self.batch

    def batch_decode(self, _token_ids: list[list[int]], **_kwargs: bool) -> list[str]:
        return ["decoded media response"]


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

    def test_build_image_message_places_image_before_default_question(self) -> None:
        message = build_image_message(Path("sample.jpg"))

        self.assertEqual(
            message,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "sample.jpg"},
                        {"type": "text", "text": DEFAULT_IMAGE_QUESTION},
                    ],
                }
            ],
        )

    def test_build_video_message_places_video_before_default_question(self) -> None:
        message = build_video_message(Path("sample.mp4"))

        self.assertEqual(
            message,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": "sample.mp4"},
                        {"type": "text", "text": DEFAULT_VIDEO_QUESTION},
                    ],
                }
            ],
        )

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

    @no_type_check
    def test_transformers_generator_prepares_multimodal_processor_inputs(self) -> None:
        batch = FakeBatch()
        processor = FakeMediaProcessor(batch)
        model = FakeModel()
        message = build_image_message(Path("sample.jpg"))

        response = TransformersTextGenerator(model, processor).generate(message)

        self.assertEqual(response, "decoded media response")
        self.assertEqual(processor.template_messages, message)
        self.assertEqual(
            processor.processor_kwargs,
            {
                "text": ["formatted multimodal prompt"],
                "images": ["sample.jpg"],
                "videos": None,
                "padding": True,
                "return_tensors": "pt",
                "do_sample_frames": False,
                "video_metadata": None,
            },
        )

    @no_type_check
    def test_transformers_generator_prepares_video_frames_and_metadata(self) -> None:
        batch = FakeBatch()
        processor = FakeMediaProcessor(batch)
        model = FakeModel()
        message = build_video_message(Path("sample.mp4"))

        with patch("tools.infer._load_video_frames", return_value=("frames", "metadata")) as load_video_frames:
            response = TransformersTextGenerator(model, processor).generate(message)

        self.assertEqual(response, "decoded media response")
        load_video_frames.assert_called_once_with(Path("sample.mp4"))
        self.assertEqual(processor.processor_kwargs["images"], None)
        self.assertEqual(processor.processor_kwargs["videos"], ["frames"])
        self.assertEqual(processor.processor_kwargs["video_metadata"], ["metadata"])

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

    @no_type_check
    def test_run_inference_processes_text_image_and_video_sequentially(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            question_path = directory / "questions.txt"
            output_path = directory / "results.json"
            image_path = directory / "sample.jpg"
            video_path = directory / "sample.mp4"
            question_path.write_text("text question\n", encoding="utf-8")
            generator = SequentialGenerator(["text answer", "image answer", "video answer"])

            with patch("tools.infer.load_model", return_value=generator):
                records = run_inference(
                    question_path,
                    output_path,
                    image_paths=(image_path,),
                    video_paths=(video_path,),
                )

        self.assertEqual(
            [message[0]["content"][0]["type"] for message in generator.messages],
            ["text", "image", "video"],
        )
        self.assertEqual(
            records,
            [
                {"question": "text question", "response": "text answer"},
                {
                    "question": DEFAULT_IMAGE_QUESTION,
                    "response": "image answer",
                    "input_type": "image",
                    "input_path": str(image_path),
                },
                {
                    "question": DEFAULT_VIDEO_QUESTION,
                    "response": "video answer",
                    "input_type": "video",
                    "input_path": str(video_path),
                },
            ],
        )

    def test_run_inference_prints_step_and_total_timings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            question_path = directory / "questions.txt"
            output_path = directory / "results.json"
            question_path.write_text("one\ntwo\n", encoding="utf-8")
            generator = SequentialGenerator(["answer 1", "answer 2"])
            output = io.StringIO()

            with patch("tools.infer.load_model", return_value=generator), redirect_stdout(output):
                run_inference(question_path, output_path)

        printed = output.getvalue()
        self.assertIn("Loaded questions", printed)
        self.assertIn("Text inference 1/2", printed)
        self.assertIn("Text inference 2/2", printed)
        self.assertIn("Saved results", printed)
        self.assertIn("Total time", printed)

    def test_parse_args_accepts_repeated_media_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            questions_path = directory / "questions.txt"
            first_image_path = directory / "first.jpg"
            second_image_path = directory / "second.jpg"
            video_path = directory / "sample.mp4"
            for path in (questions_path, first_image_path, second_image_path, video_path):
                path.touch()

            with patch(
                "sys.argv",
                [
                    "infer.py",
                    "--questions",
                    str(questions_path),
                    "--image",
                    str(first_image_path),
                    "--image",
                    str(second_image_path),
                    "--video",
                    str(video_path),
                ],
            ):
                args = parse_args()

        self.assertEqual(args.image, [first_image_path, second_image_path])
        self.assertEqual(args.video, [video_path])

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
