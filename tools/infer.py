# pyright: reportArgumentType=false, reportAttributeAccessIssue=false
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, final

if TYPE_CHECKING:
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().with_name("questions.txt")
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().with_name("inference_results.json")


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[TextContent]


class InferenceRecord(TypedDict):
    question: str
    response: str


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


@lru_cache(maxsize=1)
def load_model() -> TextGenerator:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    return TransformersTextGenerator(model, processor)


def run_inference(question_path: Path, output_path: Path) -> list[InferenceRecord]:
    generator = load_model()
    records: list[InferenceRecord] = [
        {"question": question, "response": generator.generate(build_text_message(question))}
        for question in load_questions(question_path)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return records


def main() -> None:
    run_inference(DEFAULT_QUESTIONS_PATH, DEFAULT_OUTPUT_PATH)


if __name__ == "__main__":
    main()
