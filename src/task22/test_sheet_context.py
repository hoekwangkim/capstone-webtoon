"""시트 추가 시 입력·비대상 보존과 형식 실패 처리를 검증합니다."""
import unittest
from copy import deepcopy
from sheet_context import with_sheet, merge_covered, SHEET_NOTE


class SheetContextTest(unittest.TestCase):
    def test_only_third_image_and_fixed_note_added(self):
        original=[{'role':'user','content':[{'type':'image'},{'type':'image'},{'type':'text','text':'원래 prompt'}]}]
        before=deepcopy(original);new=with_sheet(original)
        self.assertEqual(original,before)
        self.assertEqual(new[0]['content'][:2],before[0]['content'][:2])
        self.assertEqual([c['type'] for c in new[0]['content']],['image','image','image','text'])
        self.assertEqual(new[0]['content'][-1]['text'],'원래 prompt'+SHEET_NOTE)

    def test_assistant_and_wrong_image_count_rejected(self):
        for value in [[{'role':'assistant','content':[]}],[{'role':'user','content':[{'type':'text'}]}]]:
            with self.assertRaises(ValueError):with_sheet(value)

    def test_uncovered_record_and_order_preserved(self):
        old=[{'key':k,'answer':'old','output_validation':{'status':'ok'}} for k in ['a','b']]
        before=deepcopy(old);new=[{**old[0],'answer':'new'}]
        merged=merge_covered(old,new,['a'])
        self.assertEqual(old,before);self.assertEqual(merged,[new[0],old[1]])

    def test_missing_duplicate_extra_and_invalid_abort(self):
        record={'key':'a','output_validation':{'status':'ok'}}
        for new,ids in [([],['a']),([record,record],['a']),([{**record,'key':'x'}],['a']),([{**record,'output_validation':{'status':'invalid_json'}}],['a'])]:
            with self.assertRaises(ValueError):merge_covered([record],new,ids)


if __name__=='__main__':unittest.main()
