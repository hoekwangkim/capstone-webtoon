"""진단 표본의 train 제한·균형·상충 제외와 종료 기준을 검사합니다."""
import copy
import unittest
from collections import Counter
from overfit_subset import select_subset, reached_goal, input_signature


def row(key,kind,identity='예'):
    target={'같은인물':identity,'차이':'없음' if kind=='없음' else '있음','종류':kind,'부위':'없음','소품':'없음','근거':'검사'}
    return {'id':key,'messages':[{'role':'user','content':'고정 prompt'}],
            'metadata':{'split':'train','work':key,'group_id':key,'rendered_pixel_sha256':[key+'a',key+'b'],
                        'assistant_target':target,'acceptable_targets':[target]}}


class SubsetTest(unittest.TestCase):
    def pool(self):
        return [row('lr'+str(i),'좌우') for i in range(5)]+[row('pr'+str(i),'생성소멸') for i in range(5)]+[row('no'+str(i),'없음') for i in range(5)]+[row('other','없음','아니오')]

    def test_balanced_unique_and_existing_targets_unchanged(self):
        pool=self.pool();before=copy.deepcopy(pool);selected,conflicts=select_subset(pool)
        self.assertEqual(pool,before);self.assertFalse(conflicts)
        self.assertEqual(Counter(r['metadata']['assistant_target']['종류'] for r in selected),{'좌우':4,'생성소멸':4,'없음':4})
        self.assertEqual(len({input_signature(r) for r in selected}),12)
        self.assertEqual(sum(r['metadata']['assistant_target']['같은인물']=='아니오' for r in selected),1)

    def test_conflicting_identical_input_is_excluded(self):
        pool=self.pool();extra=row('conflict','생성소멸');extra['metadata']['rendered_pixel_sha256']=pool[0]['metadata']['rendered_pixel_sha256'];pool.append(extra)
        selected,conflicts=select_subset(pool)
        self.assertEqual(len(conflicts),1);self.assertNotIn('lr0',[r['id'] for r in selected]);self.assertNotIn('conflict',[r['id'] for r in selected])

    def test_validation_cannot_enter_subset(self):
        pool=self.pool();pool[0]['metadata']['split']='validation'
        with self.assertRaises(ValueError):select_subset(pool)

    def test_only_twelve_valid_structured_hits_can_stop(self):
        score={'pairs':12,'valid_for_reporting':True,'structured_target_hits':12}
        self.assertTrue(reached_goal(score))
        for change in [{'pairs':11},{'structured_target_hits':11},{'valid_for_reporting':False}]:self.assertFalse(reached_goal({**score,**change}))


if __name__=='__main__':unittest.main()
