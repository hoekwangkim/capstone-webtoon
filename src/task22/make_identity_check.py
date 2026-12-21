"""동일 인물 불확실 사례를 사람이 확인하는 페이지를 만듭니다(한 화면에 한 사례, 키보드 단축키).
사용: python make_identity_check.py --manifest <manifest_all.jsonl>... --boxes <synth_box_assignments_vK.json> --drive <webtoon_data> --out <html>
이미지는 HTML 안에 base64로 넣습니다. 실제 웹툰 이미지가 들어가므로 레포에 커밋하지 않습니다."""
import argparse, base64, io, json
from pathlib import Path
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None


def draw(im, boxes, maxh=640, maxw=620):
    im = im.convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    lw = max(3, int(max(w, h) / 250))
    for b, color in boxes:
        if b:
            d.rectangle([b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000], outline=color, width=lw)
    s = min(maxh / h, maxw / w, 2.5)
    im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main(manifest, boxes, drive, out):
    B = json.loads(boxes.read_text())["cases"]
    E = {}
    for m in manifest:
        for x in m.read_text().splitlines():
            r = json.loads(x)
            if r["pair_kind"] == "합성 오류":
                E[r["case_id"]] = r
    ids = sorted(k for k, v in B.items() if v["ref"] is None or v["ref_identity"] != "clear")
    items = []
    for cid in ids:
        r, b = E[cid], B[cid]
        rc = r["reference_cut"]
        with Image.open(drive / rc["source"]) as im:
            ref = im.convert("RGB").crop(tuple(rc["box_in_episode_xyxy"]))
        qpath = Path(r["check_cut"]["path"].replace("error_cut", "normal_cut"))
        with Image.open(qpath if qpath.is_absolute() else drive / qpath) as im:
            q = im.convert("RGB")
        cb = r["box"]["change_bbox_in_check_cut"]
        w, h = q.size
        edit = [cb[0] * 1000 / w, cb[1] * 1000 / h, cb[2] * 1000 / w, cb[3] * 1000 / h]
        t = r["target"]
        items.append({"id": cid, "work": r["work"], "episode": str(r["episode"]), "person": t["person"],
                      "kind": t["종류"], "prop": t["소품"], "change": t.get("change_raw") or t["change"],
                      "note": b.get("note", ""), "ref_size": list(ref.size),
                      "ref": draw(ref, [(b["ref"], (255, 40, 30))]),
                      "query": draw(q, [(b["query"], (255, 40, 30)), (edit, (0, 200, 0))])})
    html = TEMPLATE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
    out.write_text(html)
    print(len(items), ids)


TEMPLATE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>동일 인물 확인</title>
<style>
body{font-family:-apple-system,"Apple SD Gothic Neo",sans-serif;margin:0;background:#f4f4f2;color:#222}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:#fff;border-bottom:1px solid #ddd}
header b{font-size:18px}.prog{margin-left:auto;font-size:14px;color:#555}
.meta{padding:10px 18px;font-size:15px;line-height:1.55}.meta .k{color:#777;margin-right:4px}
.panes{display:flex;gap:18px;padding:0 18px;align-items:flex-start}
.pane{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}
.pane h3{margin:0 0 6px;font-size:14px;color:#444}.pane img{display:block;max-width:100%}
.q{padding:12px 18px;font-size:16px}.opts{display:flex;gap:10px;margin-top:8px}
.opt{padding:8px 14px;border:2px solid #bbb;border-radius:8px;background:#fff;cursor:pointer;font-size:15px}
.opt.sel{border-color:#d33;background:#fde8e6;font-weight:600}
.help{padding:4px 18px 16px;font-size:13px;color:#666}
.done{color:#0a7d2c;font-weight:600}
#out{width:96%;margin:8px 18px;height:90px;font-size:12px}
</style></head><body>
<header><b>동일 인물 확인</b><span id="cid"></span><span class="prog" id="prog"></span></header>
<div class="meta" id="meta"></div>
<div class="panes">
 <div class="pane"><h3>기준 컷 (빨간 상자 = assistant가 고른 대상 인물)</h3><img id="ref"></div>
 <div class="pane"><h3>검사 컷, 수정 전 원본 (빨간 상자 = 대상 인물, 초록 상자 = 수정될 곳)</h3><img id="query"></div>
</div>
<div class="q"><b>기준 컷의 빨간 상자 인물(또는 물건)이 검사 컷의 대상과 같은가요?</b>
 <div class="opts" id="opts"></div></div>
<div class="help">단축키: <b>1</b> 같음 · <b>2</b> 다름/기준 컷에 없음 · <b>3</b> 판단 불가 · <b>←/→</b> 이동 · <b>Enter</b> 고르지 않고 다음 · <b>C</b> 답 복사(채팅에 붙여 넣기). 고르면 다음 사례로 넘어갑니다. 답은 이 브라우저에 저장됩니다.</div>
<textarea id="out" readonly></textarea>
<script>
const ITEMS=__ITEMS__;
const OPTS=[["1","같음"],["2","다름/없음"],["3","판단 불가"]];
const KEY="identity_check_v1";
let ans=JSON.parse(localStorage.getItem(KEY)||"{}"),i=0;
function txt(el,s){el.textContent=s}
function render(){
 const it=ITEMS[i];
 txt(document.getElementById("cid"),it.id);
 const n=Object.keys(ans).length;
 const p=document.getElementById("prog");p.textContent=`${i+1} / ${ITEMS.length} · 답한 수 ${n}`;p.className="prog"+(n===ITEMS.length?" done":"");
 const m=document.getElementById("meta");m.replaceChildren();
 [["작품",it.work+" "+it.episode],["대상",it.person],["오류",it.kind+" · "+(it.prop||"")],["편집 내용",it.change],["기준 컷 크기",it.ref_size.join("×")+"px"],["assistant 메모",it.note||"-"]].forEach(([k,v])=>{
  const d=document.createElement("div");const s=document.createElement("span");s.className="k";s.textContent=k;d.append(s,document.createTextNode(v));m.append(d)});
 document.getElementById("ref").src=it.ref;document.getElementById("query").src=it.query;
 const o=document.getElementById("opts");o.replaceChildren();
 OPTS.forEach(([k,l])=>{const b=document.createElement("button");b.className="opt"+(ans[it.id]===l?" sel":"");b.textContent=k+" "+l;b.onclick=()=>pick(l);o.append(b)});
 document.getElementById("out").value=JSON.stringify(ans);
}
function pick(l){ans[ITEMS[i].id]=l;localStorage.setItem(KEY,JSON.stringify(ans));if(i<ITEMS.length-1)i++;render()}
document.addEventListener("keydown",e=>{
 const o=OPTS.find(x=>x[0]===e.key);
 if(o){pick(o[1]);return}
 if(e.key==="ArrowRight"||e.key==="Enter"){if(i<ITEMS.length-1)i++;render()}
 else if(e.key==="ArrowLeft"){if(i>0)i--;render()}
 else if(e.key==="c"||e.key==="C"){navigator.clipboard.writeText(JSON.stringify(ans));document.getElementById("out").select()}
});
render();
</script></body></html>"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, nargs="+", required=True)
    for a in ["boxes", "drive", "out"]:
        p.add_argument("--" + a, type=Path, required=True)
    main(**vars(p.parse_args()))
