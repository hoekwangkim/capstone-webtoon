# 라벨 검수 페이지를 만든다. 회차 4개를 탭으로 담은 HTML 1개. 그림은 썸네일로 파일 안에 넣는다.
# 쓰는 법: python make_review.py <그림 출력 폴더(레포 밖)> <만들 html 경로(레포 밖)>
# 레포에는 그림이 든 HTML을 넣지 않는다. 이 스크립트만 레포에 둔다.
import base64
import csv
import io
import json
import os
import sys
from collections import Counter, OrderedDict

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
EPISODES = [  # (태그, 탭 이름) — 판정에 쓰이는 시험용을 앞에 둔다
    ("복학왕_ep263", "복학왕 263화 · 시험용"),
    ("사신소년_2부_ep128", "사신소년 2부 128화 · 시험용"),
    ("복학왕_ep111", "복학왕 111화 · 개발용"),
    ("사신소년_2부_ep058", "사신소년 2부 58화 · 개발용"),
]
SPECIAL = ["UNSURE", "MULTI", "NOT_PERSON"]


def b64(im, side, q):
    im = im.convert("RGB")
    s = min(1.0, side / max(im.size))
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def episode(tag, title, out):
    spans = json.load(open(os.path.join(HERE, "piece_range.json"))).get(tag, [[1, 10 ** 9]])
    keep = lambda n: any(lo <= int(n[1:4]) <= hi for lo, hi in spans)
    labels = [r for r in csv.DictReader(open(os.path.join(HERE, f"labels_{tag}.csv"), encoding="utf-8")) if keep(r["crop"])]
    ids = {r["id"]: r for r in csv.DictReader(open(os.path.join(HERE, f"ids_{tag}.csv"), encoding="utf-8"))}
    cnt = Counter(r["id"].strip() for r in labels)
    order = sorted([i for i in cnt if i not in SPECIAL], key=lambda i: (-cnt[i], i)) + [i for i in SPECIAL if i in cnt]
    rows = OrderedDict((i, []) for i in order)
    first_piece = {}
    for r in labels:
        i = r["id"].strip()
        rows[i].append({"crop": r["crop"], "note": r.get("note", "").strip(),
                        "img": b64(Image.open(os.path.join(out, "crops", tag, r["crop"] + ".jpg")), 240, 78)})
        first_piece.setdefault(i, int(r["crop"][1:4]))
    people = []
    for i in order:
        info = ids.get(i, {})
        rep = None
        if i not in SPECIAL:
            rep = b64(Image.open(os.path.join(out, "boxes", tag, f"p{first_piece[i]:03d}.jpg")), 520, 70)
        people.append({"id": i, "name": info.get("name", "").strip(), "desc": info.get("description", "").strip(),
                       "rep": rep, "rep_piece": first_piece.get(i), "items": rows[i]})
    return {"tag": tag, "title": title, "n": len(labels), "people": people}


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>인물 라벨 검수</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f1f1f;--sub:#6b6b6b;--line:#dcdcd8;--accent:#0969da;--warn:#d9a400;--bad:#d63031;--ok:#1a7f37}
@media (prefers-color-scheme: dark){:root{--bg:#18181a;--card:#232326;--ink:#ececec;--sub:#a0a0a0;--line:#3a3a3e;--accent:#58a6ff;--warn:#e3b341;--bad:#ff6b6b;--ok:#3fb950}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,"Apple SD Gothic Neo",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px}
.top{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
h1{font-size:17px;margin:0 12px 0 0}
input[type=text]{padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
button{padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.tab{padding:6px 12px;border-radius:999px;border:1px solid var(--line);cursor:pointer;background:var(--bg)}
.tab.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tab .c{font-size:12px;opacity:.75;margin-left:6px}
main{padding:12px 16px 120px}
.help{color:var(--sub);margin:4px 0 12px}
.done{display:inline-flex;align-items:center;gap:6px;margin:0 0 10px;font-weight:600}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:0 0 12px;padding:10px}
.rh{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;margin-bottom:8px}
.rid{font-weight:700;font-size:15px}.rname{color:var(--accent);font-weight:600}.rdesc{color:var(--sub)}
.rh button{font-size:12px;padding:3px 8px}
.grid{display:flex;flex-wrap:wrap;gap:8px}
.it{position:relative;width:132px;border:3px solid transparent;border-radius:8px;background:var(--bg);cursor:pointer;padding:2px}
.it img{display:block;width:100%;height:150px;object-fit:contain}
.it .n{font-size:11px;color:var(--sub);text-align:center}
.it.note{border-color:var(--warn)}
.it.sel{outline:3px solid var(--accent);outline-offset:1px}
.it.chg{border-color:var(--bad)}
.it .to{position:absolute;top:4px;left:4px;background:var(--bad);color:#fff;font-size:11px;font-weight:700;padding:1px 5px;border-radius:4px}
.rep{margin-top:8px}.rep img{max-width:100%;max-height:520px;border-radius:6px}
.bar{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:10px 16px;display:none;gap:10px;align-items:center;flex-wrap:wrap;z-index:6}
.bar.on{display:flex}
select{padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink);max-width:min(560px,90vw)}
.tip{position:fixed;z-index:7;max-width:320px;background:var(--ink);color:var(--bg);padding:6px 8px;border-radius:6px;font-size:12px;pointer-events:none;display:none}
.legend span{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 4px -1px 10px;border:3px solid}
</style></head><body>
<header><div class="top">
<h1>인물 라벨 검수</h1>
<label>검수자 <input type="text" id="who" placeholder="이름" size="8"></label>
<span id="stat"></span>
<button class="primary" id="dl">내려받기 (CSV)</button>
<button id="reset">이 브라우저의 기록 지우기</button>
</div><div class="tabs" id="tabs"></div></header>
<main>
<p class="help">같은 줄에 <b>다른 사람</b>이 섞인 그림을 클릭하세요. 여러 개를 클릭해 한 번에 고칠 수 있습니다. 아래 막대에서 맞는 ID를 고르고 「적용」을 누릅니다.
<span class="legend"><span style="border-color:var(--warn)"></span>라벨 붙인 AI가 애매하다고 적은 그림(마우스를 올리면 메모)<span style="border-color:var(--bad)"></span>고친 그림</span></p>
<div id="view"></div></main>
<div class="bar" id="bar"><b id="nsel"></b><select id="target"></select><button class="primary" id="apply">적용</button><button id="undo">원래 ID로</button><button id="clear">선택 해제</button></div>
<div class="tip" id="tip"></div>
<script>
const DATA = __DATA__;
const KEY = "ccip-review-v1";
let state = {who:"", changes:{}, done:{}, newIds:{}};   // changes[tag][crop] = newId
try { const s = localStorage.getItem(KEY); if (s) state = Object.assign(state, JSON.parse(s)); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
let cur = 0, sel = new Set();
const $ = id => document.getElementById(id);
const el = (t, cls, txt) => { const e = document.createElement(t); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
$("who").value = state.who || "";
$("who").oninput = e => { state.who = e.target.value.trim(); save(); };

function orig(ep) { const m = {}; ep.people.forEach(p => p.items.forEach(it => m[it.crop] = p.id)); return m; }
const ORIG = DATA.map(orig);
function chg(ep) { return state.changes[ep.tag] || (state.changes[ep.tag] = {}); }
function stat() {
  const total = DATA.reduce((a, ep) => a + Object.keys(chg(ep)).length, 0);
  $("stat").textContent = `고친 그림 ${total}개 · 검수 완료 ${DATA.filter(ep => state.done[ep.tag]).length}/${DATA.length}회차`;
}
function tabs() {
  const t = $("tabs"); t.innerHTML = "";
  DATA.forEach((ep, k) => {
    const b = el("div", "tab" + (k === cur ? " on" : ""), (state.done[ep.tag] ? "✓ " : "") + ep.title);
    b.appendChild(el("span", "c", `${ep.n}개 · 고침 ${Object.keys(chg(ep)).length}`));
    b.onclick = () => { cur = k; sel.clear(); render(); window.scrollTo(0, 0); };
    t.appendChild(b);
  });
}
function idLabel(ep, id) {
  const p = ep.people.find(x => x.id === id);
  if (p) return `${id}${p.name ? " " + p.name : ""}${p.desc ? " — " + p.desc : ""}`;
  const n = (state.newIds[ep.tag] || {})[id];
  return n != null ? `${id} (새 인물) — ${n}` : id;
}
function render() {
  tabs(); stat();
  const ep = DATA[cur], c = chg(ep), v = $("view"); v.innerHTML = "";
  const d = el("label", "done"); const cb = el("input"); cb.type = "checkbox"; cb.checked = !!state.done[ep.tag];
  cb.onchange = () => { state.done[ep.tag] = cb.checked; save(); tabs(); stat(); };
  d.append(cb, document.createTextNode(" 이 회차 다 봤음"));
  v.appendChild(d);
  ep.people.forEach(p => {
    const r = el("div", "row"), h = el("div", "rh");
    h.append(el("span", "rid", p.id));
    if (p.name) h.append(el("span", "rname", p.name));
    if (p.desc) h.append(el("span", "rdesc", p.desc));
    h.append(el("span", "rdesc", `${p.items.length}개`));
    const all = el("button", null, "이 줄 전체 선택");
    all.onclick = () => { p.items.forEach(it => sel.add(it.crop)); render(); };
    h.append(all);
    let rep = null;
    if (p.rep) {
      const rb = el("button", null, `처음 나온 조각 보기 (p${String(p.rep_piece).padStart(3, "0")})`);
      rb.onclick = () => { if (rep) { rep.remove(); rep = null; } else { rep = el("div", "rep"); const im = el("img"); im.src = p.rep; rep.append(im); r.insertBefore(rep, g); } };
      h.append(rb);
    }
    r.append(h);
    const g = el("div", "grid");
    p.items.forEach(it => {
      const box = el("div", "it" + (it.note ? " note" : "") + (c[it.crop] ? " chg" : "") + (sel.has(it.crop) ? " sel" : ""));
      const im = el("img"); im.src = it.img; im.loading = "lazy"; box.append(im, el("div", "n", it.crop));
      if (c[it.crop]) box.append(el("span", "to", "→ " + c[it.crop]));
      box.onclick = () => { sel.has(it.crop) ? sel.delete(it.crop) : sel.add(it.crop); render(); };
      if (it.note) {
        box.onmousemove = e => { const t = $("tip"); t.textContent = it.note; t.style.display = "block"; t.style.left = Math.min(e.clientX + 12, innerWidth - 330) + "px"; t.style.top = (e.clientY + 12) + "px"; };
        box.onmouseleave = () => { $("tip").style.display = "none"; };
      }
      g.append(box);
    });
    r.append(g); v.append(r);
  });
  bar();
}
function bar() {
  const ep = DATA[cur], b = $("bar");
  b.classList.toggle("on", sel.size > 0);
  $("nsel").textContent = `선택 ${sel.size}개 →`;
  const s = $("target"), keep = s.value; s.innerHTML = "";
  const ids = ep.people.map(p => p.id).filter(i => !["UNSURE", "MULTI", "NOT_PERSON"].includes(i)).concat(Object.keys(state.newIds[ep.tag] || {}));
  ids.forEach(i => { const o = el("option", null, idLabel(ep, i)); o.value = i; s.append(o); });
  [["__new__", "새 인물 만들기…"], ["UNSURE", "UNSURE — 누구인지 판단 불가"], ["MULTI", "MULTI — 두 명 이상이 비슷한 비중"], ["NOT_PERSON", "NOT_PERSON — 인물 아님"]]
    .forEach(([v, t]) => { const o = el("option", null, t); o.value = v; s.append(o); });
  if ([...s.options].some(o => o.value === keep)) s.value = keep;
}
$("apply").onclick = () => {
  const ep = DATA[cur], c = chg(ep); let to = $("target").value;
  if (to === "__new__") {
    const nid = state.newIds[ep.tag] || (state.newIds[ep.tag] = {});
    const memo = prompt("새 인물의 외모를 짧게 적어 주세요 (예: 갈색 곱슬머리 남학생, 빨간 트레이닝복)");
    if (memo === null) return;
    to = "N" + (Object.keys(nid).length + 1); nid[to] = memo.trim();
  }
  sel.forEach(cr => { if (ORIG[cur][cr] === to) delete c[cr]; else c[cr] = to; });
  sel.clear(); save(); render();
};
$("undo").onclick = () => { const c = chg(DATA[cur]); sel.forEach(cr => delete c[cr]); sel.clear(); save(); render(); };
$("clear").onclick = () => { sel.clear(); render(); };
$("reset").onclick = () => { if (confirm("이 브라우저에 저장된 검수 기록을 지웁니다. 내려받은 CSV는 지워지지 않습니다.")) { state = {who: state.who, changes:{}, done:{}, newIds:{}}; save(); render(); } };
$("dl").onclick = () => {
  if (!state.who) { alert("검수자 이름을 먼저 적어 주세요."); $("who").focus(); return; }
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = [["reviewer", "episode", "crop", "old_id", "new_id", "new_id_memo"].join(",")];
  DATA.forEach((ep, k) => {
    Object.entries(chg(ep)).sort().forEach(([cr, to]) => lines.push([state.who, ep.tag, cr, ORIG[k][cr], to, (state.newIds[ep.tag] || {})[to] || ""].map(q).join(",")));
    lines.push([state.who, ep.tag, "(회차 검수 완료)", "", state.done[ep.tag] ? "예" : "아니오", ""].map(q).join(","));
  });
  const blob = new Blob(["﻿" + lines.join("\n")], {type: "text/csv"});
  const a = el("a"); a.href = URL.createObjectURL(blob);
  const d = new Date(); a.download = `검수_${state.who}_${d.getMonth() + 1}${String(d.getDate()).padStart(2, "0")}_${String(d.getHours()).padStart(2, "0")}${String(d.getMinutes()).padStart(2, "0")}.csv`;
  document.body.append(a); a.click(); a.remove();
};
render();
</script></body></html>
"""


def main(out, html_path):
    data = [episode(tag, title, out) for tag, title in EPISODES]
    os.makedirs(os.path.dirname(html_path), exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", payload))
    for ep in data:
        print(ep["tag"], "그림", ep["n"], "| 줄", len(ep["people"]))
    print("저장", html_path, f"{os.path.getsize(html_path) / 1e6:.1f}MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
