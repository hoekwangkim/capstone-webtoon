"""Train 허용 ep029 원고의 panel과 기존 annotation 위치를 로컬로 확인합니다."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/Users/a/Documents/Codex/2026-11-26/lo');HERE=ROOT/'work/negative_candidates'
sys.path.insert(0,'/Users/a/capstone-webtoon/docs/work/working/task22')
from build_training_manifest import resolve
Image.MAX_IMAGE_PIXELS=None
DATA=Path(json.loads((ROOT/'work/data_audit/paths.json').read_text())['data'])
ep='공작님의 아이만 필요합니다/ep029';path=resolve(DATA,ep+'/episode.png')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='3de4f9c5fcf630385ac2ce110e4034c76307a97dbfcf01fc0aca1606dfbbb975'
font=ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',16)
with Image.open(path) as im:
    im.load();a=np.asarray(im.convert('L'))[:,40:-40];blank=np.ptp(a.astype(np.int16),axis=1)<=12
    # 긴 단색 gutter 중심을 경계로 사용하고 짧은 조각은 사람이 확인합니다.
    changes=np.flatnonzero(np.diff(np.r_[False,blank,False].astype(int)))
    boundaries=[0]+[(int(s)+int(e))//2 for s,e in zip(changes[::2],changes[1::2]) if e-s>=25]+[im.height]
    panels=[(s,e) for s,e in zip(boundaries,boundaries[1:]) if e-s>=180]
    rows=[]
    for i,(s,e) in enumerate(panels):
        if e-s>3000:continue
        pid=f'C{i+1:03}'
        crop=im.crop((0,s,im.width,e)).convert('RGB');crop.save(HERE/'crops'/f'{pid}.png')
        rows.append({'id':pid,'episode':ep,'y0':s,'y1':e,'size':list(crop.size)})
    (HERE/'romance_panels.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    for start in range(0,len(rows),12):
        sheet=Image.new('RGB',(1000,1800),'#ddd');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:start+12]):
            x=(j%4)*250;y=(j//4)*600
            draw.text((x+3,y+5),f'{r["id"]} y={r["y0"]}',font=font,fill='black')
            c=Image.open(HERE/'crops'/f'{r["id"]}.png');c.thumbnail((244,560));sheet.paste(c,(x+3,y+32))
        sheet.save(HERE/f'C_sheet{start//12+1:02}.jpg',quality=93)
    targets=[(116,22043,23344,34311,35465),(117,40861,42141,56327,57568),(118,58472,59605,66539,67815)]
    sheet=Image.new('RGB',(1000,1800),'#ddd');draw=ImageDraw.Draw(sheet)
    for j,(row,s,e,s2,e2) in enumerate(targets):
        for idx,(ys,ye) in enumerate([(s,e),(s2,e2)]):
            crop=im.crop((0,ys,im.width,ye)).convert('RGB');crop.save(HERE/'crops'/f'R{row}_{idx}.png')
            crop.thumbnail((480,545));sheet.paste(crop,(idx*500,j*600+30))
        draw.text((5,j*600+5),f'R{row}',font=font,fill='black')
    sheet.save(HERE/'R_romance.jpg',quality=93)
print('panels',len(rows))
