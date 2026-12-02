"""source 연결, 누수, 실제 rendering과 model 입력 분리를 검사합니다."""
from copy import deepcopy
import json
import math
import unittest

from PIL import Image, ImageDraw

from apply_normal_confirmation import read_jsonl
from build_training_manifest import HERE
from build_sft_inputs import assemble, geometry, message_record, rect, render, validate_inheritance


class SFTInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = read_jsonl(HERE / "data_v2/pair_inventory.jsonl")
        cls.assignments = json.loads((HERE / "positive_target_assignments_v1.json").read_text())
        cls.schema = json.loads((HERE / "answer_schema.json").read_text())

    def test_every_human_annotation_is_accounted_for_once(self):
        examples, held = assemble(self.records, self.assignments, self.schema)
        original = sorted(a["sheet_row"] for r in self.records for a in r.get("annotations", []))
        actual = sorted(n for e in examples + held for n in e["sheet_rows"])
        self.assertEqual(actual, original)
        self.assertEqual(len(examples), 86)
        self.assertEqual(sorted(n for e in held for n in e["sheet_rows"]), [23, 24, 43])
        self.assertEqual(len([e for e in examples if e["class_label"] != "error"]), 30)
        validate_inheritance(examples, self.records)

    def test_missing_or_duplicate_annotation_rejected(self):
        for mutation in ["missing", "duplicate"]:
            assignments = deepcopy(self.assignments)
            choices = assignments["pairs"][0]["assignments"]
            if mutation == "missing":
                choices.clear()
            else:
                choices.append(deepcopy(choices[0]))
            with self.assertRaises(ValueError):
                assemble(self.records, assignments, self.schema)

    def test_changed_source_hash_rejected(self):
        assignments = deepcopy(self.assignments)
        assignments["pairs"][0]["source_image_sha256"][0] = "changed"
        with self.assertRaises(ValueError):
            assemble(self.records, assignments, self.schema)

    def test_box_must_fit_selected_panel(self):
        with self.assertRaises(ValueError):
            geometry({"size": [1000, 2000]}, {"ref": [100, 200, 600, 900], "ref_view": [0, 0, 1000, 500]}, "ref")
        with self.assertRaises(ValueError):
            rect([0, 0, float("nan"), 100], [100, 100])

    def test_child_split_cannot_change(self):
        examples, _ = assemble(self.records, self.assignments, self.schema)
        examples[0]["split"] = "validation" if examples[0]["split"] == "train" else "train"
        with self.assertRaises(ValueError):
            validate_inheritance(examples, self.records)

    def test_rendered_pixel_leakage_rejected(self):
        examples, _ = assemble(self.records, self.assignments, self.schema)
        train = next(e for e in examples if e["split"] == "train")
        validation = next(e for e in examples if e["split"] == "validation")
        train["rendered_pixel_sha256"] = ["same", "a"]
        validation["rendered_pixel_sha256"] = ["same", "b"]
        with self.assertRaises(ValueError):
            validate_inheritance([train, validation], self.records)

    def test_render_matches_frozen_baseline_for_large_and_small_images(self):
        for size in [(1080, 1600), (330, 740)]:
            im = Image.new("RGB", size, (12, 34, 56))
            box = [17, 24, size[0]-7, size[1]-13]
            expected = im.copy()
            scale = min(1.0, math.sqrt(800000 / (im.width*im.height)))
            if scale < 1:
                expected = expected.resize((max(1, int(im.width*scale)), max(1, int(im.height*scale))), Image.Resampling.LANCZOS)
            ImageDraw.Draw(expected).rectangle([v*scale for v in box], outline=(255, 40, 30), width=4)
            actual = render(im, box)
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_target_stays_out_of_inference_input(self):
        examples, _ = assemble(self.records, self.assignments, self.schema)
        e = {**examples[0], "images": ["images/a.png", "images/b.png"]}
        inference = message_record(e, "고정 prompt", False)
        self.assertEqual([m["role"] for m in inference["messages"]], ["user"])
        self.assertNotIn("annotations", inference)
        self.assertEqual(inference["messages"][0]["content"][-1]["text"], "고정 prompt")

    def test_multiple_valid_props_not_duplicated_as_conflicting_inputs(self):
        examples, _ = assemble(self.records, self.assignments, self.schema)
        for rows in [[48, 49], [53, 54]]:
            e = next(e for e in examples if e["sheet_rows"] == rows)
            self.assertEqual(len(e["acceptable_targets"]), 2)
            self.assertEqual(e["assistant_target"], e["acceptable_targets"][0])
            self.assertEqual({a["소품"] for a in e["acceptable_targets"]}, {"검", "검집"})


if __name__ == "__main__":
    unittest.main()
