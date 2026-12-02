"""검수 확인 반영 시 identity와 split이 보존되는지 검사합니다."""
from copy import deepcopy
import json
import unittest

from apply_normal_confirmation import accept_review
from build_training_manifest import HERE


class NormalConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads((HERE / "answer_schema.json").read_text())
        image = {"path": "작품/ep001/episode.png", "size": [100, 50],
                 "crop": {"y0": 100, "y1": 150, "box": [1, 2, 90, 45]}}
        self.records = [{"id": f"fp_c0{i}", "review_id": f"c0{i}", "source": "fp_check_sample",
                         "label_status": "pending_full_scope_human_review", "images": [deepcopy(image), deepcopy(image)],
                         "group_id": "g1", "split": "train", "leakage_keys": ["episode:작품/ep001"],
                         "blockers": ["user_requires_rereview"], "assistant_target": None}
                        for i in [1, 2]]
        self.records.append({"id": "err1", "source": "human_train_check", "split": "validation", "assistant_target": None})
        self.review = {"who": "기존 검수자", "date": "2026-11-24", "ans": {"c01": "same", "c01_t": "no", "c02": "diff", "c02_t": "no"}}
        self.confirmation = {"scope": ["좌우", "생성소멸"], "decision": "accept_existing_full_scope_review",
                             "review_ids": ["c01", "c02"], "human_review_sha256": "review", "sample_sha256": "sample"}

    def apply(self):
        return accept_review(self.records, self.review, self.confirmation, "review", "sample", self.schema)

    def test_same_and_different_person_targets(self):
        same, different, _ = self.apply()
        self.assertEqual(same["assistant_target"]["같은인물"], "예")
        self.assertEqual(different["assistant_target"]["같은인물"], "아니오")
        self.assertEqual(different["class_label"], "different_person")
        for row in [same, different]:
            self.assertEqual(row["assistant_target"]["종류"], "없음")
            self.assertTrue(row["label_and_box_ready"])
            self.assertFalse(row["ready_for_training"])
            self.assertEqual(row["blockers"], ["sft_input_packaging_pending"])

    def test_sources_splits_and_error_records_unchanged(self):
        before = deepcopy(self.records)
        after = self.apply()
        self.assertEqual(self.records, before)
        self.assertEqual(after[2], before[2])
        for i in [0, 1]:
            for key in ["id", "images", "group_id", "split", "leakage_keys"]:
                self.assertEqual(after[i][key], before[i][key])
        self.assertEqual(after[0]["provenance"]["reviewer_as_recorded"], "기존 검수자")

    def test_changed_source_or_scope_rejected(self):
        original = deepcopy(self.confirmation)
        for key, value in [("human_review_sha256", "changed"), ("sample_sha256", "changed"),
                           ("scope", ["좌우"]), ("decision", "unconfirmed")]:
            with self.subTest(key=key):
                self.confirmation = {**original, key: value}
                with self.assertRaises(ValueError):
                    self.apply()

    def test_incomplete_or_duplicate_confirmation_ids_rejected(self):
        for ids in [["c01"], ["c01", "c02", "c02"], ["c01", "c02", "c03"]]:
            self.confirmation["review_ids"] = ids
            with self.assertRaises(ValueError):
                self.apply()

    def test_unknown_identity_or_positive_answer_rejected(self):
        original = deepcopy(self.review["ans"])
        for key, value in [("c01", "unknown"), ("c01_t", "yes")]:
            self.review["ans"] = {**original, key: value}
            with self.assertRaises(ValueError):
                self.apply()

    def test_missing_review_id_rejected(self):
        del self.review["ans"]["c02"]
        with self.assertRaises(ValueError):
            self.apply()

    def test_invalid_box_rejected(self):
        self.records[0]["images"][0]["crop"]["box"] = [0, 0, 200, 50]
        with self.assertRaises(ValueError):
            self.apply()

    def test_repeated_promotion_rejected(self):
        self.records = self.apply()
        with self.assertRaises(ValueError):
            self.apply()


if __name__ == "__main__":
    unittest.main()
