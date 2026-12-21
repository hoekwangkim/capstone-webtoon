"""경계와 box 보존, 기존 렌더링 동등성을 검사합니다."""
import math
import unittest
from PIL import Image
from input_crop import crop_window, render_view
from build_sft_inputs import render


class InputCropTest(unittest.TestCase):
    def test_margin_and_rounding(self):
        self.assertEqual(crop_window((100,100), [31,32,70,72]), [21,22,80,82])

    def test_edges_clamp_and_preserve(self):
        for box in [[0,0,100,100], [0,0,8,8], [99,99,100,100], [20,0,80,100]]:
            w=crop_window((100,100),box)
            self.assertTrue(0<=w[0]<=box[0]<box[2]<=w[2]<=100)
            self.assertTrue(0<=w[1]<=box[1]<box[3]<=w[3]<=100)

    def test_invalid_input(self):
        for box in [[-1,0,10,10], [0,0,101,10], [5,0,5,10], [0,0,math.nan,10]]:
            with self.assertRaises(ValueError):crop_window((100,100),box)
        with self.assertRaises(ValueError):crop_window((100,100),[0,0,10,10],-1)

    def test_full_render_matches_existing(self):
        for size in [(1200,1600), (203,101)]:
            image=Image.new('RGB',size,(123,87,47)); box=[10,20,size[0]-8,size[1]-7]
            new,info=render_view(image,box)
            old=render(image,box)
            self.assertEqual(new.size,old.size);self.assertEqual(new.tobytes(),old.tobytes())
            self.assertLessEqual(new.width*new.height,800000)

    def test_crop_translation_no_preprocessor_upscale(self):
        image=Image.new('RGB',(100,100),(123,87,47));box=[40,30,60,70]
        result,info=render_view(image,box,crop_window(image.size,box))
        self.assertEqual(result.size,(30,60));self.assertEqual(info['box_in_rendered'],[5,10,25,50])
        self.assertEqual(info['render_scale'],1)

    def test_reject_cut_target(self):
        with self.assertRaises(ValueError):render_view(Image.new('RGB',(100,100)),[10,10,90,90],[20,20,80,80])


if __name__=='__main__':unittest.main()
