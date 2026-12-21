"""고정12건에서 split·시트·정답 구성 오염을 차단합니다."""
import unittest
from copy import deepcopy
from sheet_overfit_subset import select_sheet_overfit
class SheetOverfitTest(unittest.TestCase):
 def rows(self):
  result=[]
  for i in range(12):
   kind='좌우' if i<4 else '생성소멸' if i<8 else '없음';target={'같은인물':'아니오' if i==8 else '예','차이':'없음' if kind=='없음' else '있음','종류':kind,'부위':'없음','소품':'없음'}
   result.append({'id':str(i),'images':['a','b','s'],'messages':[{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':'fixed'}]}],'metadata':{'split':'train','rendered_pixel_sha256':[str(i),'b','s'],'assistant_target':target,'acceptable_targets':[target]}})
  return result
 def test_fixed_order(self):
  rows=self.rows();ids=[r['id'] for r in reversed(rows)];self.assertEqual([r['id'] for r in select_sheet_overfit(rows,ids)],ids)
 def test_validation_missing_sheet_duplicate_and_conflict(self):
  for mode in ['validation','sheet','duplicate','conflict']:
   rows=self.rows();ids=[r['id'] for r in rows]
   if mode=='validation':rows[0]['metadata']['split']='validation'
   if mode=='sheet':rows[0]['images']=rows[0]['images'][:2]
   if mode=='duplicate':ids[-1]=ids[0]
   if mode=='conflict':
    x=deepcopy(rows[0]);x['id']='extra';x['metadata']['acceptable_targets'][0]['種類']='ignored';x['metadata']['acceptable_targets'][0]['종류']='생성소멸';rows.append(x)
   with self.subTest(mode=mode):
    with self.assertRaises(ValueError):select_sheet_overfit(rows,ids)
if __name__=='__main__':unittest.main()
