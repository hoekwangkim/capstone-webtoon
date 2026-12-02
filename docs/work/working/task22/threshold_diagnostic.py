"""고정 모델의 오류 경고에 상대 likelihood threshold를 적용합니다."""
from copy import deepcopy
import json
import math
from lora_experiment_core import score_predictions
from longtrain_metrics import comparison_metrics

POLICY = {'score':'sum_logp_present_minus_sum_logp_absent',
          'candidate_format':'canonical_json_prefix_through_closed_difference_value',
          'identity_source':'greedy_prediction_not_gold',
          'normalization':'none; full_vocabulary_log_softmax_before_schema_constraint',
          'candidate_values':['있음','없음'], 'common_prefix_excluded':True,
          'retain_rule':'existing_error_and_margin_greater_than_or_equal_to_threshold',
          'original_no_error_unchanged':True, 'calibrated_probability':False,
          'thresholds':'all_distinct_existing_error_score_breakpoints',
          'selection':'min_normal_fp_then_different_fp_then_max_structure_then_lower_threshold',
          'constraints':'normal_fp_decreases; LR_kind/presence_kind/presence_structure_counts_not_lower_than_baseline',
          'selection_split':'development_validation_only; no_final_adoption'}


def candidate_text(identity, value):
    if identity not in {'예','아니오'} or value not in {'있음','없음'}:
        raise ValueError('허용하지 않는 후보 값입니다')
    return json.dumps({'같은인물':identity,'차이':value},ensure_ascii=False)[:-1]


def common_prefix_length(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    if n==min(len(a),len(b)):raise ValueError('서로 다른 두 후보의 분기점이 필요합니다')
    return n


def likelihood_margin(present,absent):
    if not present or not absent or not all(math.isfinite(x) and x<=1e-5 for x in present+absent):
        raise ValueError('유효한 token log probability가 아닙니다')
    return math.fsum(present)-math.fsum(absent)


def suffix_log_probs(logits,input_ids,start):
    """start 위치 token은 start-1 logits로 채점합니다. 전체 vocab을 정규화합니다."""
    import torch
    if logits.ndim!=3 or input_ids.ndim!=2 or logits.shape[:2]!=input_ids.shape or input_ids.shape[0]!=1:
        raise ValueError('단일 sequence의 logits와 token이 필요합니다')
    if not 1<=start<input_ids.shape[1]:raise ValueError('후보 suffix 범위가 잘못됐습니다')
    selected=torch.log_softmax(logits[:,start-1:-1,:].float(),dim=-1)
    return selected.gather(-1,input_ids[:,start:].unsqueeze(-1)).squeeze(-1)[0]


def is_error(record):
    if record.get('output_validation',{}).get('status','ok')!='ok':return False
    answer=json.loads(record['answer'])
    return answer['같은인물']=='예' and answer['차이']=='있음' and answer['종류'] in {'좌우','생성소멸'}


def threshold_points(values):
    values=sorted(set(values))
    if any(not math.isfinite(x) for x in values):raise ValueError('유효하지 않은 점수입니다')
    result=[{'id':'baseline','threshold':None,'lower_exclusive':None,'upper_inclusive':None}]
    for i,lo in enumerate(values):
        hi=values[i+1] if i+1<len(values) else None
        t=math.nextafter(lo,math.inf) if hi is None else lo+(hi-lo)/2
        if hi is not None and not lo<t<=hi:t=hi
        if not math.isfinite(t):raise ValueError('유효하지 않은 threshold입니다')
        result.append({'id':f'threshold_{i+1:02}','threshold':t,'lower_exclusive':lo,'upper_inclusive':hi})
    return result


def apply_threshold(answers,margins,threshold):
    if threshold is not None and not math.isfinite(threshold):raise ValueError('유효하지 않은 threshold입니다')
    result=[];suppressed=[]
    for r in answers:
        q=deepcopy(r)
        if threshold is not None and is_error(r):
            margin=margins[r['key']]
            if not math.isfinite(margin):raise ValueError('유효하지 않은 점수입니다')
            if margin<threshold:
                parsed=json.loads(r['answer'])
                parsed.update({'차이':'없음','종류':'없음','부위':'없음','소품':'없음',
                               '근거':'오류 판정 상대 점수가 threshold 미만이어서 경고를 보류했습니다.'})
                q={'key':r['key'],'answer':json.dumps(parsed,ensure_ascii=False),
                   'image_sha256':r.get('image_sha256'),
                   'output_validation':{'status':'ok','origin':'schema_valid_postprocessing_not_generation'},
                   'decision_source':'threshold_suppression','original_answer':r['answer'],
                   'threshold':threshold,'margin':margin}
                suppressed.append(r['key'])
        result.append(q)
    return result,suppressed


def summarize_thresholds(rows,answers,records):
    margins={r['key']:r['margin'] for r in records}
    assert len(margins)==len(records) and {r['id'] for r in rows}=={r['key'] for r in answers}
    points=threshold_points([margins[r['key']] for r in answers if is_error(r)])
    results=[]
    for point in points:
        predictions,suppressed=apply_threshold(answers,margins,point['threshold'])
        score=score_predictions(rows,predictions);metrics=comparison_metrics(rows,score)
        metrics.update({'lr_kind_hits':score['by_code']['좌우']['tp'],'lr_count':score['by_code']['좌우']['tp']+score['by_code']['좌우']['fn'],
                        'binary_recall':score['binary']['recall'],'binary_recall_fraction':score['binary']['recall_fraction']})
        results.append({**point,'metrics':metrics,'score':score,'suppressed_ids':suppressed,'predictions':predictions})
    baseline=results[0]['metrics']
    for r in results:
        m=r['metrics'];r['preserves_required_recall']=all(m[k]>=baseline[k] for k in ['lr_kind_hits','presence_kind_hits','presence_structured_hits'])
        r['eligible_candidate']=r['preserves_required_recall'] and m['normal_fp']<baseline['normal_fp']
    eligible=[r for r in results if r['eligible_candidate']]
    selected=min(eligible,key=lambda r:(r['metrics']['normal_fp'],r['metrics']['different_person_fp'],-r['metrics']['structured_hits'],r['threshold'])) if eligible else None
    return {'policy':POLICY,'rows':results,'selected_candidate':selected['id'] if selected else None,
            'candidate_count':len(eligible),'final_adoption':False,'development_only':True}
