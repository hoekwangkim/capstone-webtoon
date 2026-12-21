"""시트 입력의 누수 차단과 정답 보존 경계를 검증합니다."""
import unittest
from sheet_sft_core import forbidden_asset, make_messages
class SheetSFTTest(unittest.TestCase):
 def test_validation_and_reserved_sources_rejected(self):
  held={('복학왕',88),('사신소년_2부',53)}
  for f,e in [('복학왕',88),('사신소년_2부',53),('사신소년_2부',129),('사신소년_2부',155),('히어로킬러',40),('44교시 생존 수업',1)]:self.assertTrue(forbidden_asset(f,e,held))
  self.assertFalse(forbidden_asset('사신소년_1부',53,held));self.assertFalse(forbidden_asset('복학왕',89,held))
 def test_shared_prompt_and_gold_unchanged(self):
  original=[{'role':'user','content':[{'type':'image'},{'type':'image'},{'type':'text','text':'원래 기준'}]},{'role':'assistant','content':[{'type':'text','text':'검수 정답'}]}]
  a=make_messages(original,False);b=make_messages(original,True)
  self.assertEqual(a[1],original[1]);self.assertEqual(b[1],original[1]);self.assertEqual(a[0]['content'][-1],b[0]['content'][-1]);self.assertEqual(len(original[0]['content']),3)
  self.assertEqual([x['type'] for x in b[0]['content']],['image','image','image','text'])
 def test_bad_original_shape_rejected(self):
  with self.assertRaises(ValueError):make_messages([{'role':'assistant','content':[]}],True)
if __name__=='__main__':unittest.main()
