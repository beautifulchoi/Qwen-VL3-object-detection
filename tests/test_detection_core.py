import unittest

from tools.vlm_detection_core import (
    PromptParseError,
    parse_detection_prompt,
    parse_prompt_lines,
    parse_raw_response,
    relative_to_pixel_box,
)


class DetectionPromptTests(unittest.TestCase):
    def test_parse_one_class_when_prompt_has_single_label(self) -> None:
        parsed = parse_detection_prompt("detect {[person]}", line_number=1)

        self.assertEqual(parsed.labels, ("person",))

    def test_parse_multiple_classes_when_prompt_has_canonical_syntax(self) -> None:
        parsed = parse_detection_prompt("detect {[person], [bicycle], [car]}", line_number=2)

        self.assertEqual(parsed.labels, ("person", "bicycle", "car"))

    def test_parse_extra_whitespace_when_prompt_uses_case_variation(self) -> None:
        parsed = parse_detection_prompt("  DeTeCt  { [Person] , [car] }  ", line_number=3)

        self.assertEqual(parsed.labels, ("Person", "car"))

    def test_parse_deduplicates_when_classes_repeat(self) -> None:
        parsed = parse_detection_prompt("detect {[person], [car], [Person]}", line_number=4)

        self.assertEqual(parsed.labels, ("person", "car"))

    def test_parse_raises_clear_error_when_braces_are_malformed(self) -> None:
        with self.assertRaises(PromptParseError) as raised:
            parse_detection_prompt("detect [person], [car]", line_number=5)

        self.assertIn("line 5", str(raised.exception))
        self.assertIn("detect [person], [car]", str(raised.exception))

    def test_parse_raises_clear_error_when_class_list_is_empty(self) -> None:
        with self.assertRaises(PromptParseError) as raised:
            parse_detection_prompt("detect {}", line_number=6)

        self.assertIn("empty class list", str(raised.exception))

    def test_parse_prompt_lines_skips_comments_and_keeps_line_numbers(self) -> None:
        prompts = parse_prompt_lines(["# comment", "", "detect {[dog]}"])

        self.assertEqual(prompts[0].line_number, 3)
        self.assertEqual(prompts[0].labels, ("dog",))


class DetectionResponseTests(unittest.TestCase):
    def test_parse_response_keeps_valid_requested_boxes(self) -> None:
        parsed = parse_raw_response(
            '[{"bbox_2d": [100, 200, 400, 800], "label": "Person"}]',
            requested_labels=("person", "car"),
        )

        self.assertEqual(parsed.status, "ok")
        self.assertEqual(len(parsed.detections), 1)
        self.assertEqual(parsed.detections[0].label, "person")
        self.assertEqual(parsed.detections[0].bbox_relative, (100.0, 200.0, 400.0, 800.0))

    def test_parse_response_extracts_fenced_json_when_present(self) -> None:
        parsed = parse_raw_response(
            '```json\n[{"bbox_2d": [0, 0, 1000, 1000], "label": "car"}]\n```',
            requested_labels=("car",),
        )

        self.assertEqual(parsed.status, "ok")
        self.assertEqual(len(parsed.detections), 1)

    def test_parse_response_discards_unrequested_and_invalid_boxes(self) -> None:
        parsed = parse_raw_response(
            "["
            '{"bbox_2d": [5, 5, 5, 20], "label": "person"},'
            '{"bbox_2d": [10, 10, 20, 20], "label": "dog"}'
            "]",
            requested_labels=("person",),
        )

        self.assertEqual(parsed.status, "empty")
        self.assertEqual(parsed.discarded, 2)
        self.assertEqual(len(parsed.warnings), 2)

    def test_parse_response_recovers_complete_items_from_truncated_array(self) -> None:
        parsed = parse_raw_response(
            "["
            '{"bbox_2d": [10, 20, 30, 40], "label": "person"},'
            '{"bbox_2d": [50, 60, 70, 80], "label": "person"},'
            '{"bbox_2d": [90, 100',
            requested_labels=("person",),
        )

        self.assertEqual(parsed.status, "partial")
        self.assertEqual(len(parsed.detections), 2)
        self.assertEqual(parsed.discarded, 0)
        self.assertIn("truncated JSON array", parsed.warnings[0])

    def test_parse_response_accepts_no_object_sentence_as_empty(self) -> None:
        parsed = parse_raw_response(
            "There is no object belonging to the provided categories: dog, cat.",
            requested_labels=("dog", "cat"),
        )

        self.assertEqual(parsed.status, "empty")
        self.assertEqual(parsed.detections, ())
        self.assertIsNone(parsed.parse_error)

    def test_relative_to_pixel_box_clamps_after_scaling(self) -> None:
        pixel_box = relative_to_pixel_box((-10.0, 100.0, 1100.0, 900.0), width=640, height=480)

        self.assertEqual(pixel_box, (0, 48, 640, 432))


if __name__ == "__main__":
    unittest.main()
