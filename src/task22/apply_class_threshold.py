"""저장된 원래 답·score에 예측 종류별 threshold를 적용하고 비교합니다."""
import argparse
from copy import deepcopy
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import math
from pathlib import Path
import shutil
from jsonschema import validate
from lora_experiment_core import read_jsonl, score_predictions, sha
from longtrain_metrics import comparison_metrics
from threshold_diagnostic import apply_threshold, is_error, likelihood_margin


def apply_class_threshold(answers, margins, thresholds):
    """Gold를 받지 않으며 원래 예측 종류로만 threshold를 고릅니다."""
    if set(thresholds) != {'좌우', '생성소멸'} or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in thresholds.values()):
        raise ValueError('두 종류의 유한한 threshold가 필요합니다')
    keys = [r['key'] for r in answers]
    if len(keys) != len(set(keys)):
        raise ValueError('예측 ID 중복입니다')
    predictions, decisions = [], []
    for record in answers:
        key = record['key']
        if not is_error(record):
            predictions.append(deepcopy(record))
            decisions.append({'key': key, 'action': 'unchanged_non_error_or_invalid'})
            continue
        if key not in margins or not math.isfinite(margins[key]):
            raise ValueError('원래 오류 예측에 유효한 score가 없습니다')
        kind = json.loads(record['answer'])['종류']
        threshold = thresholds[kind]
        output, suppressed = apply_threshold([record], margins, threshold)
        if suppressed:
            output[0]['decision_source'] = 'class_threshold_suppression'
            output[0]['routing_kind'] = kind
        predictions.extend(output)
        decisions.append({'key': key, 'original_predicted_kind': kind, 'margin': margins[key],
                          'threshold': threshold, 'action': 'suppressed' if suppressed else 'retained'})
    return predictions, decisions


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=Path(__file__).with_name('class_threshold_policy.json'))
    args = p.parse_args()
    prior = args.prior.resolve()
    checks = json.loads((prior / 'artifact_checksums.json').read_text())
    for name, digest in checks.items():
        file = (prior / name).resolve()
        if not file.is_relative_to(prior) or sha(file) != digest:
            raise ValueError('기존 artifact checksum 불일치: ' + name)
    core = ['threshold_diagnostic.py', 'lora_experiment_core.py', 'longtrain_metrics.py', 'evaluate.py']
    for name in core:
        if sha(Path(__file__).parent / name) != sha(prior / 'code' / name):
            raise ValueError('기존 채점 source가 바뀌었습니다: ' + name)
    policy = json.loads(args.policy.read_text())
    assert policy['thresholds'] == {'좌우': 4.44, '생성소멸': 1.69}
    prior_state = json.loads((prior / 'run.json').read_text())
    assert prior_state['status'] == 'complete'
    curve = json.loads((prior / 'thresholds.json').read_text())
    previous = next(r for r in curve['rows'] if r['id'] == curve['selected_candidate'])
    answers = read_jsonl(prior / 'original_validation/answers.jsonl')
    records = read_jsonl(prior / 'likelihoods.jsonl')
    margins = {}
    for record in records:
        score = likelihood_margin(*[c['token_log_probs'] for c in record['candidates']])
        assert record['margin'] == score and record['key'] not in margins
        margins[record['key']] = score
    rows = [{'id': m['id'], 'metadata': m} for m in read_jsonl(prior / 'inputs/validation.metadata.jsonl')]
    assert len(rows) == len(answers) == len(records) == 16
    assert score_predictions(rows, answers) == json.loads((prior / 'original_validation/score.json').read_text())
    schema = json.loads((prior / 'code/answer_schema.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'; code.mkdir()
    for name in core + ['apply_class_threshold.py', 'test_class_threshold.py', 'class_threshold_policy.json']:
        shutil.copy2(Path(__file__).parent / name, code / name)
    evidence = args.output / 'evidence'; evidence.mkdir()
    for source, name in [('original_validation/answers.jsonl', 'original_answers.jsonl'),
                         ('likelihoods.jsonl', 'likelihoods.jsonl'),
                         ('inputs/validation.metadata.jsonl', 'validation.metadata.jsonl'),
                         ('input_audit.jsonl', 'input_audit.jsonl'),
                         ('contract.json', 'prior_contract.json'), ('run.json', 'prior_run.json'),
                         ('code/answer_schema.json', 'answer_schema.json')]:
        shutil.copy2(prior / source, evidence / name)
    settings = [('no_threshold', None), ('previous_common', previous['threshold']),
                ('common_1_69', 1.69), ('class_specific', policy['thresholds'])]
    results = {}
    for name, setting in settings:
        if isinstance(setting, dict):
            output, decisions = apply_class_threshold(answers, margins, setting)
            suppressed = [r['key'] for r in decisions if r['action'] == 'suppressed']
        else:
            output, suppressed = apply_threshold(answers, margins, setting)
            decisions = []
        for record in output:
            validate(json.loads(record['answer']), schema)
        score = score_predictions(rows, output)
        metrics = comparison_metrics(rows, score)
        metrics.update(lr_kind_hits=score['by_code']['좌우']['tp'], lr_count=10,
                       binary_recall_fraction=score['binary']['recall_fraction'])
        if name == 'previous_common':
            assert output == previous['predictions'] and score == previous['score']
        folder = args.output / name; folder.mkdir()
        write_jsonl(folder / 'answers.jsonl', output)
        save(folder / 'score.json', score); save(folder / 'metrics.json', metrics)
        if decisions: write_jsonl(folder / 'decisions.jsonl', decisions)
        results[name] = {'threshold': setting, 'metrics': metrics, 'suppressed_ids': suppressed}
    save(args.output / 'comparison.json', results)
    state = {'status': 'complete', 'finished_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
             'mode': 'saved_output_postprocessing_no_model_execution', 'policy': policy,
             'prior_run': 'sft_v1_a100_threshold_e20_01',
             'prior_manifest_sha256': sha(prior / 'artifact_checksums.json'),
             'adapter_tensor_sha256': prior_state['adapter_final_sha256'],
             'source_inference_gpu': prior_state['gpu'], 'current_gpu_execution': False,
             'source_sha256': {f.name: sha(f) for f in code.iterdir()},
             'new_generation_count': 0, 'likelihood_forward_count': 0, 'optimizer_updates': 0,
             'train_generation_count': 0, 'test_generation_count': 0, 'validation_pairs': 16,
             'final_adoption': False}
    save(args.output / 'run.json', state)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == '__main__':
    main()
