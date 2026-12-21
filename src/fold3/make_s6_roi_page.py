"""task_28 S6(정답 위치 상한) 1단계: 오류 111쌍에서 40쌍을 고르고, 사람이 양쪽 그림에 오류 위치(ROI)를 그리는 단독 HTML을 만든다(2026-12-05, 계획서 S6).
- 고르기: 작품 × 종류(좌우·생성소멸) 16칸으로 층화. 칸마다 1쌍씩 먼저 주고(16), 남은 24쌍은 (칸 크기 − 1)에 비례해 최대 나머지 방식으로 나눈다.
  칸 안에서는 id의 sha256 순서로 고른다(정답 내용·모델 답을 보지 않음). 결과는 s6_roi_sample.json(id만, 레포에 둠).
- 소품 크기 구간(표시 전에 고정, 계획서 S6 「소품 크기 구간은 표시 전에 고정」): ROI의 긴 변을 S2 그림(모델이 본 그림) px로 잰다.
  Qwen3-VL은 patch 16px를 2×2로 합쳐 visual token 하나가 32×32px라서, 긴 변 <32px(token 1개 미만) / 32~96px(1~3개) / ≥96px(3개 초과)로 나눈다.
  두 그림 중 긴 변이 더 짧은 쪽을 그 쌍의 크기로 쓴다(작은 쪽이 보기 어려움).
- 그림: S2 bundle의 렌더 그림(빨간 인물 box가 그려진, 모델이 본 그림)을 그대로 넣는다. ROI 좌표는 그 그림의 px(natural size)로 저장한다.
  원본 해상도로 자르는 것은 2단계(S6 crop bundle)에서 S7과 같은 view 찾기로 한다.
- 페이지: 한 화면에 한 쌍. 왼쪽 = 기준 컷(그림 1), 오른쪽 = 검사 컷(그림 2). 정답 종류·부위·소품·근거를 보여 준다.
  그림 위를 끌어서 ROI를 그린다(다시 끌면 바뀜). 생성소멸에서 한쪽에 물건이 없으면 있어야 할 자리를 그린다.
  단축키: ←/→ 이전·다음, Enter 확인 후 다음, 1 왼쪽 지움, 2 오른쪽 지움, C 둘 다 지움, 3 「위치를 못 찾겠음」 표시 켜고 끔.
  브라우저 localStorage에 자동 저장하고, 「JSON 내보내기」로 s6_roi_labels.json을 내려받는다.
- 만든 html은 원고 그림이 들어 있어 레포에 넣지 않는다(기본 출력은 레포 밖 outputs/s6_roi/).
쓰는 법: python make_s6_roi_page.py [fold3_v3 폴더] [만들 html]
"""
import base64
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/s6_roi/s6_roi_page.html")
N_PICK = 40
SIZE_BINS = {"basis": "ROI 긴 변, S2 렌더 그림 px. 두 그림 중 짧은 쪽. visual token 1개 = 32×32px(patch 16 × merge 2)",
             "bins": [["<32px", 0, 32], ["32-96px", 32, 96], [">=96px", 96, None]]}
FOLDS = ["C", "A", "B"]

rows = []
for F in FOLDS:
    for x in (SRC / f"eval_{F}/t44.metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            r["fold"] = F
            rows.append(r)
err = [r for r in rows if r["group"] == "error"]
assert len(err) == 111, len(err)
cells = defaultdict(list)
for r in err:
    cells[(r["work"], r["assistant_target"]["종류"])].append(r)
for k in cells:
    cells[k].sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
keys = sorted(cells)
quota = {k: 1 for k in keys}
rest = N_PICK - len(keys)
pool = sum(len(cells[k]) - 1 for k in keys)
share = {k: rest * (len(cells[k]) - 1) / pool for k in keys}
for k in keys:
    quota[k] += int(share[k])
left = N_PICK - sum(quota.values())
for k in sorted(keys, key=lambda k: (-(share[k] - int(share[k])), k))[:left]:
    quota[k] += 1
assert sum(quota.values()) == N_PICK and all(quota[k] <= len(cells[k]) for k in keys)
pick = [r for k in keys for r in cells[k][:quota[k]]]

sample = {"task": "task_28 S6 정답 위치 상한", "made": "2026-12-05", "n_pick": N_PICK, "n_error": len(err),
          "rule": "작품×종류 16칸, 칸마다 1 + 남은 24를 (칸 크기−1) 비례 최대 나머지, 칸 안 id sha256 순서",
          "size_bins": SIZE_BINS,
          "cells": [{"work": k[0], "종류": k[1], "n": len(cells[k]), "pick": quota[k]} for k in keys],
          "ids": [{"fold": r["fold"], "id": r["id"], "work": r["work"], "종류": r["assistant_target"]["종류"], "real": r["real"]} for r in pick]}
(HERE / "s6_roi_sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")

items = []
for r in pick:
    imgs = []
    for p, g in zip(r["images"], r["geometry"]):
        b = (SRC / f"eval_{r['fold']}" / p).read_bytes()
        imgs.append({"src": "data:image/png;base64," + base64.b64encode(b).decode(), "w": g["rendered_size"][0], "h": g["rendered_size"][1]})
    t = r["assistant_target"]
    items.append({"fold": r["fold"], "id": r["id"], "work": r["work"], "real": r["real"], "종류": t["종류"], "부위": t["부위"],
                  "소품": t["소품"], "근거": t["근거"], "imgs": imgs})

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>S6 오류 위치(ROI) 표시</title>
<style>
body{margin:0;font-family:-apple-system,"Apple SD Gothic Neo",sans-serif;background:#f4f4f2;color:#1d1d1f}
header{display:flex;gap:16px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid #ddd;position:sticky;top:0;z-index:5}
header b{font-size:15px} .info{padding:8px 16px;font-size:14px;line-height:1.6;background:#fffbe6;border-bottom:1px solid #eee}
.pair{display:flex;gap:16px;padding:12px 16px;justify-content:center}
.side{display:flex;flex-direction:column;align-items:center;gap:4px}
.wrap{position:relative;cursor:crosshair;user-select:none;border:1px solid #ccc;background:#fff}
.wrap img{display:block;max-height:calc(100vh - 190px);max-width:46vw;pointer-events:none}
.roi{position:absolute;border:3px solid #0a84ff;background:rgba(10,132,255,.12);pointer-events:none}
.lab{font-size:13px;color:#555} .flag{color:#c00;font-weight:600}
button{font-size:13px;padding:4px 10px} kbd{background:#eee;border-radius:3px;padding:0 4px;font-size:12px}
</style></head><body>
<header><b id="pos"></b><span id="done"></span><span class="lab">끌어서 ROI · <kbd>←</kbd><kbd>→</kbd> 이동 · <kbd>Enter</kbd> 확인 후 다음 · <kbd>1</kbd>/<kbd>2</kbd> 왼/오 지움 · <kbd>C</kbd> 둘 다 지움 · <kbd>3</kbd> 위치를 못 찾겠음</span>
<button id="exp">JSON 내보내기</button></header>
<div class="info" id="info"></div>
<div class="pair"><div class="side"><div class="lab">그림 1 · 기준 컷</div><div class="wrap" id="w0"><img id="i0"><div class="roi" id="r0" hidden></div></div></div>
<div class="side"><div class="lab">그림 2 · 검사 컷</div><div class="wrap" id="w1"><img id="i1"><div class="roi" id="r1" hidden></div></div></div></div>
<script>
const ITEMS=__ITEMS__;const KEY='s6_roi_v1';
let S=JSON.parse(localStorage.getItem(KEY)||'{}');let cur=0;
const k=it=>it.fold+'|'+it.id;
function save(){localStorage.setItem(KEY,JSON.stringify(S));}
function entOf(it){const id=k(it);return S[id]||(S[id]={roi:[null,null],cannot:false,confirmed:false});}
const ent=()=>entOf(ITEMS[cur]);
function draw(){const it=ITEMS[cur],e=ent();
 document.getElementById('pos').textContent=(cur+1)+' / '+ITEMS.length+'  '+it.id;
 const n=ITEMS.filter(x=>S[k(x)]&&S[k(x)].confirmed).length;document.getElementById('done').textContent='확인 '+n+'개';
 document.getElementById('info').innerHTML='<b>'+it.work+'</b> · 종류 <b>'+it.종류+'</b> · 부위 <b>'+it.부위+'</b> · 소품 <b>'+it.소품+'</b><br>정답 근거: '+it.근거+
  (e.cannot?' <span class="flag">[위치를 못 찾겠음]</span>':'')+(e.confirmed?' ✓ 확인함':'');
 for(const s of [0,1]){const im=document.getElementById('i'+s);if(im.dataset.k!==k(it)+s){im.src=it.imgs[s].src;im.dataset.k=k(it)+s;}
  im.onload=()=>box(s);box(s);}}
function box(s){const it=ITEMS[cur],e=ent(),im=document.getElementById('i'+s),r=document.getElementById('r'+s),b=e.roi[s];
 if(!b||!im.clientWidth){r.hidden=true;return;}const f=im.clientWidth/it.imgs[s].w;
 Object.assign(r.style,{left:b[0]*f+'px',top:b[1]*f+'px',width:(b[2]-b[0])*f+'px',height:(b[3]-b[1])*f+'px'});r.hidden=false;}
for(const s of [0,1]){const w=document.getElementById('w'+s);let st=null;
 const pt=ev=>{const im=document.getElementById('i'+s),rc=im.getBoundingClientRect(),f=ITEMS[cur].imgs[s].w/rc.width;
  return [Math.max(0,Math.min(ITEMS[cur].imgs[s].w,(ev.clientX-rc.left)*f)),Math.max(0,Math.min(ITEMS[cur].imgs[s].h,(ev.clientY-rc.top)*f))];};
 w.onmousedown=ev=>{st=pt(ev);ev.preventDefault();};
 window.addEventListener('mousemove',ev=>{if(!st)return;const p=pt(ev);ent().roi[s]=[Math.min(st[0],p[0]),Math.min(st[1],p[1]),Math.max(st[0],p[0]),Math.max(st[1],p[1])].map(Math.round);box(s);});
 window.addEventListener('mouseup',()=>{if(!st)return;st=null;const b=ent().roi[s];if(b&&(b[2]-b[0]<3||b[3]-b[1]<3))ent().roi[s]=null;ent().confirmed=false;save();draw();});}
document.addEventListener('keydown',ev=>{const e=ent();
 if(ev.key==='ArrowRight'){cur=Math.min(ITEMS.length-1,cur+1);}
 else if(ev.key==='ArrowLeft'){cur=Math.max(0,cur-1);}
 else if(ev.key==='Enter'){if(!(e.cannot||(e.roi[0]&&e.roi[1]))){alert('양쪽 ROI를 그리거나 3(위치를 못 찾겠음)을 누르세요');return;}e.confirmed=true;save();cur=Math.min(ITEMS.length-1,cur+1);}
 else if(ev.key==='1'){e.roi[0]=null;e.confirmed=false;}
 else if(ev.key==='2'){e.roi[1]=null;e.confirmed=false;}
 else if(ev.key==='c'||ev.key==='C'){e.roi=[null,null];e.confirmed=false;}
 else if(ev.key==='3'){e.cannot=!e.cannot;e.confirmed=false;}
 else return;ev.preventDefault();save();draw();});
document.getElementById('exp').onclick=()=>{const out={task:'task_28 S6',page:KEY,exported_at:new Date().toISOString(),coord:'S2 렌더 그림 px [x0,y0,x1,y1]',
  labels:ITEMS.map(it=>({fold:it.fold,id:it.id,...entOf(it)}))};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));a.download='s6_roi_labels.json';a.click();};
window.onresize=()=>{box(0);box(1);};
const first=ITEMS.findIndex(x=>!(S[k(x)]&&S[k(x)].confirmed));cur=first<0?0:first;draw();
</script></body></html>"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
print(json.dumps({"page": str(OUT), "mb": round(OUT.stat().st_size / 2**20, 1), "n": len(items),
                  "cells": {f"{k[0]}/{k[1]}": f"{quota[k]}/{len(cells[k])}" for k in keys}}, ensure_ascii=False, indent=1))
