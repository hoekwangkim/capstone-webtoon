import sys, json, hashlib, importlib.util
from pathlib import Path
from collections import Counter
from jsonschema import Draft202012Validator
run = Path(sys.argv[1])
old = Path(sys.argv[2])
load = lambda name: json.loads((run / name).read_text())
rows = lambda path: [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
meta, score = load('run.json'), load('score.json')
inputs, answers = rows(run / 'inputs.jsonl'), rows(run / 'answers.jsonl')
assert meta['expected_gpu'] == 'H100' and 'H100' in meta['env']['gpu']
assert meta['dtype'] == 'bfloat16' and meta['quantization'] is None
assert meta['status'] == 'complete' and meta['completed_pairs'] == 63
assert len(inputs) == len(answers) == len({a['key'] for a in answers}) == 63
assert {a['key'] for a in inputs} == {a['key'] for a in answers}
assert Counter(r['group'] for r in inputs) == {'error':13, 'nodiff':39, 'parting':11}
assert sha(run / 'inputs.jsonl') == meta['input_sha256'] == sha(old / 'inputs.jsonl')
assert sha(run / 'judge_v4.txt') == meta['prompt_sha256'] == sha(old / 'judge_v4.txt')
for key, name in [('runner_sha256','run_baseline.py'),('scorer_sha256','evaluate.py'),('schema_sha256','answer_schema.json'),('protocol_sha256','output_protocol.py')]:
    assert meta[key] == sha(run / name)
validator = Draft202012Validator(load('answer_schema.json'))
for a in answers:
    validator.validate(json.loads(a['answer']))
    assert a['output_validation'] == {'status':'ok','ended_with_eos':True,'hit_token_limit':False}
    assert a['finish_token_id'] in meta['eos_token_ids']
    assert 0 < a['out_tokens'] <= meta['max_new_tokens']
    assert len(a['sizes']) == len(a['image_sha256']) == 2
old_answers = {r['key']:r for r in rows(old / 'answers.jsonl')}
assert all(a['image_sha256'] == old_answers[a['key']]['image_sha256'] for a in answers)
spec = importlib.util.spec_from_file_location('frozen_eval', run / 'evaluate.py')
scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
assert scorer.evaluate(inputs, answers) == score
assert score['valid_for_reporting'] and score['diagnostics'] == {'ok':63}
print(json.dumps({'checks':'passed','answers_sha256':sha(run / 'answers.jsonl'), 'max_out_tokens':max(a['out_tokens'] for a in answers), 'typed_micro':score['typed_micro'], 'by_code':score['by_code'], 'binary':score['binary']},ensure_ascii=False,indent=2))
