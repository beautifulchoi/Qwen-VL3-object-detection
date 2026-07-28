# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict, final

from typing_extensions import NotRequired, assert_never

if TYPE_CHECKING:
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


MODEL_NAME: Final = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_QUESTIONS_PATH: Final = Path(__file__).resolve().with_name("questions.txt")
DEFAULT_OUTPUT_PATH: Final = Path(__file__).resolve().with_name("inference_results.json")
DEFAULT_IMAGE_QUESTION: Final = "Describe the image in detail."
DEFAULT_VIDEO_QUESTION: Final = "Describe the video in detail."


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class ImageContent(TypedDict):
    type: Literal["image"]
    image: str


class VideoContent(TypedDict):
    type: Literal["video"]
    video: str


Content = TextContent | ImageContent | VideoContent


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[Content]


class InferenceRecord(TypedDict):
    question: str
    response: str
    input_type: NotRequired[Literal["image", "video"]]
    input_path: NotRequired[str]


class QuestionsFileEmptyError(ValueError):
    def __init__(self, path: Path) -> None:
        super().__init__(f"No questions found in {path}")


class TextGenerator(Protocol):
    def generate(self, messages: list[UserMessage]) -> str: ...


@final
class TransformersTextGenerator:
    def __init__(self, model: Qwen3VLForConditionalGeneration, processor: Qwen3VLProcessor) -> None:
        self._model = model
        self._processor = processor

    def generate(self, messages: list[UserMessage]) -> str:
        has_media = any(content["type"] in {"image", "video"} for content in messages[0]["content"])
        if has_media:
            media_content = next(content for content in messages[0]["content"] if content["type"] != "text")
            image_inputs = None
            video_inputs = None
            video_metadata = None
            match media_content:
                case {"type": "image", "image": image_path}:
                    image_inputs = [image_path]
                case {"type": "video", "video": video_path}:
                    video_frames, metadata = _load_video_frames(Path(video_path))
                    video_inputs = [video_frames]
                    video_metadata = [metadata]
                case unreachable:
                    assert_never(unreachable)

            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                do_sample_frames=False,
                video_metadata=video_metadata,
            ).to(self._model.device)
        else:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
        generated_ids = self._model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]


def load_questions(path: Path) -> list[str]:
    questions = [
        question
        for line in path.read_text(encoding="utf-8").splitlines()
        if (question := line.strip()) and not question.startswith("#")
    ]
    if not questions:
        raise QuestionsFileEmptyError(path)
    return questions


def build_text_message(question: str) -> list[UserMessage]:
    return [{"role": "user", "content": [{"type": "text", "text": question}]}]


def build_image_message(image_path: Path) -> list[UserMessage]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": DEFAULT_IMAGE_QUESTION},
            ],
        }
    ]


def build_video_message(video_path: Path) -> list[UserMessage]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path)},
                {"type": "text", "text": DEFAULT_VIDEO_QUESTION},
            ],
        }
    ]


def _load_video_frames(video_path: Path) -> tuple[torch.Tensor, VideoMetadata]:
    import cv2
    import torch
    from transformers.video_utils import VideoMetadata

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Unable to open video: {video_path}")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError(f"Video has no readable frames: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
        frame_count = min(total_frames, 32)
        frame_indices = [
            round(index * (total_frames - 1) / max(frame_count - 1, 1))
            for index in range(frame_count)
        ]
        frames: list[torch.Tensor] = []
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                raise OSError(f"Unable to read frame {frame_index} from video: {video_path}")
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(rgb_frame).permute(2, 0, 1))
    finally:
        capture.release()

    return torch.stack(frames), VideoMetadata(
        total_num_frames=total_frames,
        fps=fps,
        frames_indices=frame_indices,
        video_backend="opencv",
    )


def _print_timing(label: str, started_at: float, total_started_at: float) -> None:
    step_seconds = time.perf_counter() - started_at
    total_seconds = time.perf_counter() - total_started_at
    print(f"[{total_seconds:.2f}s] {label}: {step_seconds:.2f}s", flush=True)


@lru_cache(maxsize=1)
def load_model() -> TextGenerator:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    started_at = time.perf_counter()
    model_started_at = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    _print_timing("Loaded model", model_started_at, started_at)
    processor_started_at = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    _print_timing("Loaded processor", processor_started_at, started_at)
    return TransformersTextGenerator(model, processor)


def run_inference(
    question_path: Path,
    output_path: Path,
    image_paths: tuple[Path, ...] = (),
    video_paths: tuple[Path, ...] = (),
) -> list[InferenceRecord]:
    total_started_at = time.perf_counter()
    questions_started_at = time.perf_counter()
    questions = load_questions(question_path)
    _print_timing("Loaded questions", questions_started_at, total_started_at)

    model_started_at = time.perf_counter()
    generator = load_model()
    _print_timing("Loaded inference model", model_started_at, total_started_at)

    records: list[InferenceRecord] = []
    for question_index, question in enumerate(questions, start=1):
        inference_started_at = time.perf_counter()
        records.append({"question": question, "response": generator.generate(build_text_message(question))})
        _print_timing(
            f"Text inference {question_index}/{len(questions)}",
            inference_started_at,
            total_started_at,
        )

    for image_index, image_path in enumerate(image_paths, start=1):
        inference_started_at = time.perf_counter()
        records.append(
            {
                "question": DEFAULT_IMAGE_QUESTION,
                "response": generator.generate(build_image_message(image_path)),
                "input_type": "image",
                "input_path": str(image_path),
            }
        )
        _print_timing(
            f"Image inference {image_index}/{len(image_paths)} ({image_path})",
            inference_started_at,
            total_started_at,
        )

    for video_index, video_path in enumerate(video_paths, start=1):
        inference_started_at = time.perf_counter()
        records.append(
            {
                "question": DEFAULT_VIDEO_QUESTION,
                "response": generator.generate(build_video_message(video_path)),
                "input_type": "video",
                "input_path": str(video_path),
            }
        )
        _print_timing(
            f"Video inference {video_index}/{len(video_paths)} ({video_path})",
            inference_started_at,
            total_started_at,
        )

    output_started_at = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_timing("Saved results", output_started_at, total_started_at)
    total_seconds = time.perf_counter() - total_started_at
    print(f"[{total_seconds:.2f}s] Total time: {total_seconds:.2f}s", flush=True)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sequential Qwen3-VL text, image, and video inference.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--image", action="append", type=Path, default=[])
    parser.add_argument("--video", action="append", type=Path, default=[])
    args = parser.parse_args()
    if not args.questions.is_file():
        parser.error(f"questions file does not exist: {args.questions}")
    for media_path in (*args.image, *args.video):
        if not media_path.is_file():
            parser.error(f"media file does not exist: {media_path}")
    return args


def main() -> int:
    args = parse_args()
    run_inference(args.questions, args.output, tuple(args.image), tuple(args.video))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
