import unittest

from tools.vlm_detection_core import parse_reference_response
from tools.run_reference_bbox_detection import reference_prompt


class ReferencePromptTests(unittest.TestCase):
    def test_prompt_requests_same_visual_class_not_same_object_identity(self) -> None:
        prompt = reference_prompt().casefold()

        self.assertIn("same fine-grained visual class or type", prompt)
        self.assertIn("not the exact same physical object", prompt)
        self.assertIn("same breed, model, subtype, or visually similar category", prompt)
        self.assertIn('"label": "<inferred same class/type>"', prompt)

    def test_reference_response_accepts_inferred_class_label(self) -> None:
        parsed = parse_reference_response('[{"bbox_2d": [607, 171, 783, 812], "label": "person"}]')

        self.assertEqual(parsed.status, "ok")
        self.assertEqual(len(parsed.detections), 1)
        self.assertEqual(parsed.detections[0].label, "person")
        self.assertEqual(parsed.detections[0].bbox_relative, (607.0, 171.0, 783.0, 812.0))

    def test_reference_response_accepts_same_class_no_object_sentence_as_empty(self) -> None:
        parsed = parse_reference_response("There is no same-class or same-type object visible in Image 2.")

        self.assertEqual(parsed.status, "empty")
        self.assertEqual(parsed.detections, ())
        self.assertIsNone(parsed.parse_error)

    def test_reference_response_discards_empty_inferred_label(self) -> None:
        parsed = parse_reference_response('[{"bbox_2d": [607, 171, 783, 812], "label": "  "}]')

        self.assertEqual(parsed.status, "empty")
        self.assertEqual(parsed.discarded, 1)
        self.assertIn("label must not be empty", parsed.warnings[0])


if __name__ == "__main__":
    unittest.main()
