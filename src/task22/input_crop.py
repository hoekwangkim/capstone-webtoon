"""정답을 보지 않고 고정 box와 여백으로 진단 입력을 만듭니다."""
import math
from PIL import Image, ImageDraw

POLICY = {'margin_per_side': 0.25, 'max_pixels': 800000,
          'upscale_before_processor': False, 'outline_rgb': [255, 40, 30],
          'outline_width_after_resize': 4, 'source': 'original_view_before_render',
          'box_change': False, 'processor_change': False}


def crop_window(size, box, margin=0.25):
    w, h = size
    if not math.isfinite(margin) or margin < 0 or len(box) != 4:
        raise ValueError('유효하지 않은 여백 또는 box입니다')
    if not all(math.isfinite(v) for v in box):
        raise ValueError('유효하지 않은 좌표입니다')
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError('box가 원래 view 범위 밖입니다')
    dx, dy = (x1-x0)*margin, (y1-y0)*margin
    return [max(0, math.floor(x0-dx)), max(0, math.floor(y0-dy)),
            min(w, math.ceil(x1+dx)), min(h, math.ceil(y1+dy))]


def render_view(image, box, window=None):
    crop_window(image.size, box, 0)
    window = window or [0, 0, *image.size]
    l, t, r, b = window
    if not 0 <= l <= box[0] < box[2] <= r <= image.width or not 0 <= t <= box[1] < box[3] <= b <= image.height:
        raise ValueError('crop이 원래 target box를 보존하지 않습니다')
    piece = image.convert('RGB').crop(window)
    moved = [box[0]-l, box[1]-t, box[2]-l, box[3]-t]
    scale = min(1., math.sqrt(POLICY['max_pixels']/(piece.width*piece.height)))
    if scale < 1:
        piece = piece.resize((max(1,int(piece.width*scale)), max(1,int(piece.height*scale))), Image.Resampling.LANCZOS)
    rendered_box = [v*scale for v in moved]
    ImageDraw.Draw(piece).rectangle(rendered_box, outline=tuple(POLICY['outline_rgb']), width=POLICY['outline_width_after_resize'])
    return piece, {'window_in_original_view': list(window), 'render_scale': scale,
                   'rendered_size': list(piece.size), 'box_in_rendered': rendered_box,
                   'box_area_fraction': (rendered_box[2]-rendered_box[0])*(rendered_box[3]-rendered_box[1])/(piece.width*piece.height)}
