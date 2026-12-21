"""학습 데이터 연결과 split 경계의 실패 조건을 확인합니다."""
import tempfile
import unittest
import unicodedata
from pathlib import Path

from PIL import Image

from build_training_manifest import (
    assign_split, episode, group_records, held_out, image_info,
    match_review, resolve, validate_split,
)


class ManifestTests(unittest.TestCase):
    def test_unicode_resolution_and_traversal(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, unicodedata.normalize("NFD", "작품")).mkdir()
            p = Path(root, unicodedata.normalize("NFD", "작품"), "a.png")
            p.touch()
            self.assertEqual(resolve(root, "작품/a.png"), p.resolve())
            for bad in ["../a", "/a", "작품/../a", "작품//a"]:
                with self.assertRaises(ValueError):
                    resolve(root, bad)

    def test_review_rows_are_remapped_by_image(self):
        rows = [{"row": 98, "error_path": "새작품/ep003/error_cut.png"},
                {"row": 111, "error_path": "로판/ep027/error_cut.png"}]
        check = {"id": "r98", "row": 98, "ep": "ep027", "file": "error_cut.png"}
        self.assertEqual(match_review(check, rows)["row"], 111)
        rows.append({"row": 120, "error_path": "다른작품/ep027/error_cut.png"})
        with self.assertRaises(ValueError):
            match_review(check, rows)

    def test_missing_review_identity_fails(self):
        with self.assertRaises(ValueError):
            match_review({"id": "r1", "row": 1, "ep": "ep027", "file": "error_cut.png"}, [])

    def test_episode_canonicalization_and_test_exclusions(self):
        self.assertEqual(episode("신의탑_3부/ep65/a.png"), "신의탑_3부/ep065")
        for p in ["히어로킬러/ep040/a.png", "44교시 생존 수업/ep001/a.png",
                  "_no_error/사신소년_2부/ep129/episode.png", "사신소년_2부/ep155/a.png",
                  "AI 작품/ep001/a.png"]:
            self.assertTrue(held_out(p, {"AI 작품"}))
        self.assertFalse(held_out("사신소년_2부/ep128/a.png", set()))
        self.assertFalse(held_out("사신소년_2부/ep156/a.png", set()))

    def test_reencoded_identical_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            im = Image.new("RGB", (10, 10), "red")
            im.save(Path(root, "a.png"), compress_level=0)
            im.save(Path(root, "b.png"), compress_level=9)
            a, b = image_info(root, "a.png"), image_info(root, "b.png")
            self.assertNotEqual(a["sha256"], b["sha256"])
            self.assertEqual(a["pixel_sha256"], b["pixel_sha256"])

    def make_records(self):
        return [{"id": str(i), "source": "human_train_check", "work": "작품",
                 "images": [{"path": f"작품/ep{i:03}/a.png"}],
                 "types": ["좌우" if i % 2 else "생성소멸"],
                 "leakage_keys": [f"episode:작품/ep{i:03}"]} for i in range(1, 11)]

    def test_transitive_episode_and_pixel_grouping(self):
        rows = self.make_records()
        rows[0]["leakage_keys"].append("episode:작품/ep002")
        rows[1]["leakage_keys"].append("pixel:same")
        rows[2]["leakage_keys"].append("pixel:same")
        group_records(rows)
        self.assertEqual(len({r["group_id"] for r in rows[:3]}), 1)

    def test_deterministic_disjoint_split(self):
        rows = group_records(self.make_records())
        first = assign_split(rows)
        self.assertEqual(first, assign_split(list(reversed(rows))))
        validate_split(rows, set())
        self.assertEqual({r["split"] for r in rows}, {"train", "validation"})

    def test_test_reference_rejected(self):
        rows = group_records(self.make_records())
        assign_split(rows)
        rows[0]["images"].append({"path": "히어로킬러/ep040/normal.png"})
        with self.assertRaises(ValueError):
            validate_split(rows, set())

    def test_shared_image_across_splits_rejected(self):
        rows = group_records(self.make_records())
        assign_split(rows)
        train = next(r for r in rows if r["split"] == "train")
        val = next(r for r in rows if r["split"] == "validation")
        train["leakage_keys"].append("pixel:same")
        val["leakage_keys"].append("pixel:same")
        with self.assertRaises(ValueError):
            validate_split(rows, set())


if __name__ == "__main__":
    unittest.main()
