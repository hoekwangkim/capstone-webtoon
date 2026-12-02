"""후보 원본 crop과 검토용 contact sheet를 만듭니다. 합성은 하지 않습니다."""
from pathlib import Path
import json,sys,collections,random,unicodedata
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/Users/a/Documents/Codex/2026-11-26/lo')
HERE=ROOT/'work/negative_candidates'
REPO=Path('/Users/a/capstone-webtoon')
sys.path.insert(0,str(REPO/'docs/work/working/task22'))
from build_training_manifest import resolve
Image.MAX_IMAGE_PIXELS=None
DATA=Path(json.loads((ROOT/'work/data_audit/paths.json').read_text())['data'])
pool=json.loads((HERE/'pool.json').read_text())
rng=random.Random(20261127)

def pick(rows,n,epmax=3):
    rows=list(rows);rng.shuffle(rows)
    selected=[];eps=collections.Counter()
    for r in sorted(rows,key=lambda r:eps[r['episode']]):
        if eps[r['episode']]>=epmax:continue
        selected.append(r);eps[r['episode']]+=1
        if len(selected)==n:break
    return selected

hn=pick([r for r in pool if r['mining_answer']['종류']=='좌우'],36,3)
small={'Coca-Cola 병','휴대폰','책','신문','상자','아이폰','아이디 카드','병','펜','식기','연필','컵','이어폰','폰','pistol','무선전화','봉투'}
acc={'타이','가방끈','발饰','크라운','관자놀이에 있는 점','관자놀이에 있는 흰색 장식','흰색 장식','마스크','벨트','목줄','모자','안경','얼굴 문신'}
large={'검','채찍','창','가방','꽃다발','도구','가죽 막대'}
pp=[]
for tag,values,n in [('small',small,14),('accessory',acc,12),('large',large,10)]:
    candidates=[r for r in pool if r['mining_answer'].get('소품') in values and r['mining_answer']['종류']!='좌우']
    # 동일 물체명에만 편중되지 않게 먼저 하나씩 고릅니다.
    rng.shuffle(candidates);byprop=collections.defaultdict(list)
    for r in candidates:byprop[r['mining_answer']['소품']].append(r)
    ordered=[]
    while any(byprop.values()):
        for vals in byprop.values():
            if vals:ordered.append(vals.pop())
    chosen=[];eps=collections.Counter()
    for r in ordered:
        if eps[r['episode']]>=3:continue
        r={**r,'proposed_bucket':tag};chosen.append(r);eps[r['episode']]+=1
        if len(chosen)==n:break
    pp.extend(chosen)
actual=[{**r,'proposed_bucket':'real_suspect'} for r in pool if r['mining_answer']['종류']=='생성소멸']
selected=[]
for tag,rows in [('H',hn),('P',pp),('R',actual)]:
    for i,r in enumerate(rows,1):selected.append({'preview_id':f'{tag}{i:02}',**r})
(HERE/'preview_index.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
(HERE/'crops').mkdir(exist_ok=True)
eps=collections.defaultdict(list)
for r in selected:eps[r['episode']].append(r)
for ep,rs in eps.items():
    path=resolve(DATA,ep+'/episode.png')
    with Image.open(path) as image:
        image.load()
        for r in rs:
            for idx,side in enumerate([r['prev'],r['query']]):
                crop=image.crop((0,side['y0'],image.width,side['y1'])).convert('RGB')
                crop.save(HERE/'crops'/f'{r["preview_id"]}_{idx}.png')
                box=side['box'];draw=ImageDraw.Draw(crop);draw.rectangle(box,outline='#e72d3c',width=5)
                crop.thumbnail((470,420),Image.Resampling.LANCZOS)
                crop.save(HERE/'crops'/f'{r["preview_id"]}_{idx}_preview.png')
    print(ep,len(rs),flush=True)
font=ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',21)
smallfont=ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',16)
for tag in ['H','P','R']:
    rows=[r for r in selected if r['preview_id'].startswith(tag)]
    for offset in range(0,len(rows),4):
        sheet=Image.new('RGB',(1000,4*500),'#eeeeee');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[offset:offset+4]):
            y=j*500; a=r['mining_answer']
            draw.text((10,y+5),r['preview_id']+' '+r['episode']+' '+a.get('소품','')+' / '+a.get('종류',''),font=font,fill='black')
            for idx in range(2):
                im=Image.open(HERE/'crops'/f'{r["preview_id"]}_{idx}_preview.png');sheet.paste(im,(10+idx*495,y+38))
            text=a.get('근거','')
            draw.text((10,y+465),text[:70],font=smallfont,fill='black')
        sheet.save(HERE/f'{tag}_sheet{offset//4+1:02}.jpg',quality=90)
print('완료',len(selected),flush=True)
