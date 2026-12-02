"""학습 전 loss mask·scope·부정확한 평가 집계를 차단합니다."""
from copy import deepcopy
import json
import unittest

import torch

from lora_experiment_core import accumulation_windows, assistant_labels, score_predictions
from run_lora_experiment import CONFIG


class LoRAExperimentTest(unittest.TestCase):
    def test_only_assistant_suffix_is_supervised(self):
        full = torch.tensor([[10, 151655, 151655, 20, 30, 40, 50]])
        prefix = full[:, :4]
        labels = assistant_labels(full, prefix)
        self.assertEqual(labels.tolist(), [[-100, -100, -100, -100, 30, 40, 50]])
        self.assertEqual(full.tolist(), [[10, 151655, 151655, 20, 30, 40, 50]])

    def test_mismatched_prefix_or_empty_target_rejected(self):
        for prefix in [torch.tensor([[1, 9]]), torch.tensor([[1, 2, 3]])]:
            with self.assertRaises(ValueError):
                assistant_labels(torch.tensor([[1, 2, 3]]), prefix)

    def test_last_accumulation_window_is_not_dropped_or_overweighted(self):
        windows = accumulation_windows(list(range(70)), 4)
        self.assertEqual(len(windows), 18)
        self.assertEqual(windows[-1], [68, 69])
        self.assertEqual([i for window in windows for i in window], list(range(70)))
        self.assertEqual(sum(1/len(windows[-1]) for _ in windows[-1]), 1)

    def rows_and_answers(self):
        sword = {"같은인물":"예", "차이":"있음", "종류":"생성소멸", "부위":"소품", "소품":"검", "근거":"검이 없습니다."}
        sheath = {**sword, "소품":"검집"}
        negative = {"같은인물":"아니오", "차이":"없음", "종류":"없음", "부위":"없음", "소품":"없음", "근거":"다른 인물입니다."}
        rows = [{"id":"positive", "metadata":{"assistant_target":sword, "acceptable_targets":[sword,sheath]}},
                {"id":"negative", "metadata":{"assistant_target":negative, "acceptable_targets":[negative]}}]
        answers = [{"key":"positive", "answer":json.dumps(sheath), "output_validation":{"status":"ok"}},
                   {"key":"negative", "answer":json.dumps(negative), "output_validation":{"status":"ok"}}]
        return rows, answers

    def test_alternate_prop_is_valid_without_matching_free_text(self):
        rows, answers = self.rows_and_answers()
        score = score_predictions(rows, answers)
        self.assertEqual(score["structured_target_hits"], 2)
        self.assertEqual(score["typed_micro"]["f1"], 1)

    def test_invalid_output_is_not_a_correct_negative(self):
        rows, answers = self.rows_and_answers()
        answers[1]["output_validation"]["status"] = "missing_eos"
        score = score_predictions(rows, answers)
        self.assertFalse(score["valid_for_reporting"])
        self.assertEqual(score["binary"]["tn"], 0)
        self.assertEqual(score["structured_target_hits"], 1)

    def test_duplicate_or_missing_answers_rejected(self):
        rows, answers = self.rows_and_answers()
        for bad in [answers[:1], answers + [answers[0]]]:
            with self.assertRaises(ValueError):
                score_predictions(rows, bad)

    def test_lora_targets_only_decoder_attention_on_actual_model_structure(self):
        from accelerate import init_empty_weights
        from peft import get_peft_model, LoraConfig
        from transformers import AutoConfig, AutoModelForImageTextToText
        config = AutoConfig.from_pretrained(CONFIG["model"], revision=CONFIG["model_revision"], local_files_only=True)
        with init_empty_weights():
            model = AutoModelForImageTextToText.from_config(config)
            model = get_peft_model(model, LoraConfig(r=8,lora_alpha=16,target_modules=CONFIG["target_modules"],task_type="CAUSAL_LM"))
        names = [name for name,p in model.named_parameters() if p.requires_grad]
        self.assertEqual(len(names), config.text_config.num_hidden_layers*4*2)
        self.assertTrue(all('.language_model.layers.' in name and 'lora_' in name for name in names))
        self.assertFalse(any('visual' in name for name in names))


if __name__ == "__main__":
    unittest.main()
