# 팀이 함께 쓰는 라벨 검수 페이지(claude.ai 아티팩트용)를 만든다. 그림은 썸네일로 파일 안에 넣는다.
# 쓰는 법: python make_review_team.py <그림 출력 폴더(레포 밖)> <만들 html 경로(레포 밖)>
# 저장 방식 (아티팩트 db capability):
#   data/users/<id>/review   검수자 본인만 읽고 쓰는 작업 중 기록 (다른 사람과 소유자도 못 읽음)
#   progress/<id>            진행 상황(고친 수, 다 본 회차). 모두가 읽음
#   reviews/<id>             「제출」을 누르면 복사되는 최종 검수 결과. 모두가 읽음. Claude가 여기서 모은다
# 남의 답은 제출된 뒤에만 보이고, 그것도 본인이 제출한 뒤에만 화면에 비교로 띄운다.
# MULTI(두 명 이상이 함께 든 그림)는 들어 있는 인물을 고르게 한다. 라벨 CSV의 multi_ids를 초벌로 보여 주고,
#   검수자가 고른 것은 multi 필드(태그 → 그림 → 인물 ID 목록)로 저장·제출한다. (2026-11-19 추가)
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_review import EPISODES, episode  # noqa: E402

PAGE = r"""<title>웹툰 인물 라벨 검수</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* 레이아웃: 위에 고정된 머리(진행 상황, 탭), 아래로 인물 줄, 선택하면 아래에 고정 막대 */
:root{--bg:#f4f5f3;--card:#ffffff;--ink:#1d201c;--sub:#626a60;--line:#d9ddd6;--accent:#2f6f4f;--warn:#b98900;--bad:#c23b2f;--cmp:#6a4bb5;--onaccent:#ffffff;
--f-ui:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;--f-mono:ui-monospace,"SF Mono",Menlo,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--warn:#e0b33c;--bad:#ff7a6b;--cmp:#b49cf5;--onaccent:#0f140f;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--warn:#e0b33c;--bad:#ff7a6b;--cmp:#b49cf5;--onaccent:#0f140f;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:14px/1.55 var(--f-ui)}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--card)}
.wrap{padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding-block:10px}
.top{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center}
h1{font-size:17px;margin:0;text-wrap:balance}
.me{color:var(--sub)}
.status{font-size:13px;color:var(--sub)}
.status.err{color:var(--bad)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
button:focus-visible,.tab:focus-visible,.it:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button.primary{background:var(--accent);color:var(--onaccent);border-color:var(--accent)}
button:disabled{opacity:.5;cursor:default}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.tab{padding:5px 12px;border-radius:999px;border:1px solid var(--line);cursor:pointer;background:var(--bg);font-variant-numeric:tabular-nums}
.tab.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tab small{opacity:.75;margin-left:6px}
main{padding-block:12px 140px}
.help{color:var(--sub);margin:0 0 12px;max-width:72ch}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;border:3px solid;margin:0 4px -1px 10px}
.people{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:0 0 14px}
.people h2{font-size:13px;margin:0 0 6px;color:var(--sub);font-weight:600;letter-spacing:.02em}
.ptable{overflow-x:auto}
.ptable table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;min-width:100%}
.ptable th,.ptable td{text-align:left;padding:4px 10px 4px 0;border-bottom:1px solid var(--line);white-space:nowrap}
.done{display:inline-flex;align-items:center;gap:6px;margin:0 0 10px;font-weight:600}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:0 0 12px;padding:10px}
.rh{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:baseline;margin-bottom:8px}
.rid{font-weight:700;font-family:var(--f-mono)}.rname{color:var(--accent);font-weight:600}.rdesc{color:var(--sub);min-width:0}
.rh button{font-size:12px;padding:3px 8px}
.grid{display:flex;flex-wrap:wrap;gap:8px}
.it{position:relative;width:128px;max-width:calc(50% - 4px);border:3px solid transparent;border-radius:8px;background:var(--bg);cursor:pointer;padding:2px}
.it img{display:block;width:100%;height:146px;object-fit:contain}
.it .n{font-size:11px;color:var(--sub);text-align:center;font-family:var(--f-mono)}
.it.note{border-color:var(--warn)}
.it.chg{border-color:var(--bad)}
.it.sel{outline:3px solid var(--accent);outline-offset:1px}
.it .to{position:absolute;top:4px;left:4px;background:var(--bad);color:#fff;font-size:11px;font-weight:700;padding:1px 5px;border-radius:4px}
.it .cmp{position:absolute;bottom:22px;left:4px;right:4px;background:var(--cmp);color:#fff;font-size:10px;padding:1px 4px;border-radius:4px;line-height:1.3}
.rep img{max-height:520px;border-radius:6px;margin-top:8px}
.bar{position:fixed;left:0;right:0;bottom:0;z-index:6;background:var(--card);border-top:1px solid var(--line);padding-block:10px calc(10px + env(safe-area-inset-bottom,0px));display:flex;gap:8px;align-items:center;flex-wrap:wrap}
select{font:inherit;padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--ink);max-width:100%}
.memo{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.memo input{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-width:0;width:min(320px,70vw)}
.it .inc{font-size:11px;line-height:1.35;text-align:center;color:var(--ink);background:var(--card);border-radius:4px;padding:1px 3px;margin-top:2px}
.it .inc.draft{color:var(--sub)}
.it .inc.missing{color:var(--bad);font-weight:600}
.multi{display:flex;gap:4px 10px;align-items:center;flex-wrap:wrap;flex-basis:100%}
.multi label{display:inline-flex;gap:4px;align-items:center;font-size:13px;white-space:nowrap}
#multiHint{font-size:12px;color:var(--sub);flex-basis:100%}
#multiHint.err{color:var(--bad);font-weight:600}
.notebox{font-size:12px;color:var(--sub);margin-top:6px}
.empty{color:var(--sub);padding:20px 0}
@media (prefers-reduced-motion: reduce){*{transition:none!important}}
</style>
<header class="wrap"><div class="top">
<h1>웹툰 인물 라벨 검수</h1>
<span class="me" id="me">불러오는 중…</span>
<span class="status" id="status"></span>
<button class="primary" id="submit" disabled>검수 결과 제출</button>
</div><div class="tabs" id="tabs" role="tablist"></div></header>
<main class="wrap">
<p class="help">같은 줄에 <b>다른 사람</b>이 섞인 그림을 누르세요. 여러 개를 골라 아래 막대에서 맞는 ID로 바꿉니다. 기록은 자동으로 저장되고 <b>본인만 볼 수 있습니다</b>. 다른 팀원에게는 진행 상황(고친 수, 다 본 회차)만 보입니다. 다 보면 「검수 결과 제출」을 누르세요. 제출한 사람끼리는 서로의 답을 그림 위 보라색 표시로 비교할 수 있습니다. 두 명 이상이 함께 든 그림은 <b>MULTI</b>로 두고, 아래 막대에서 <b>들어 있는 인물</b>을 골라 주세요. 얼굴이나 몸통이 절반 이상 보이는 인물만 고릅니다. 회색 글씨는 AI가 먼저 적은 초벌입니다.
<span class="legend"><i style="border-color:var(--warn)"></i>라벨 붙인 AI가 애매하다고 적은 그림 <i style="border-color:var(--bad)"></i>내가 고친 그림 <i style="border-color:var(--cmp)"></i>제출한 다른 팀원과 답이 다른 그림</span></p>
<section class="people" aria-labelledby="ph"><h2 id="ph">팀 진행 상황</h2><div class="ptable" id="people"><p class="empty">아직 아무도 시작하지 않았습니다. 첫 그림을 고치면 여기에 이름이 나옵니다.</p></div></section>
<div id="view"></div></main>
<div class="bar wrap" id="bar" hidden><b id="nsel"></b><select id="target" aria-label="바꿀 ID"></select>
<span class="memo" id="memoBox" hidden><input type="text" id="memo" placeholder="새 인물 외모 (예: 빨간 트레이닝복 남학생)"></span>
<span class="multi" id="multiBox" hidden><span id="multiHint">들어 있는 인물을 고르세요 (얼굴이나 몸통이 절반 이상 보이는 인물만)</span><span id="multiList" class="multi"></span></span>
<button class="primary" id="apply">적용</button><button id="undo">원래 ID로</button><button id="clear">선택 해제</button></div>
<script>
const DATA = __DATA__;
const SPECIAL = ["UNSURE", "MULTI", "NOT_PERSON"];
const ORIG = DATA.map(ep => { const m = {}; ep.people.forEach(p => p.items.forEach(it => m[it.crop] = p.id)); return m; });
const NOTE = DATA.map(ep => { const m = {}; ep.people.forEach(p => p.items.forEach(it => { if (it.note) m[it.crop] = it.note; })); return m; });
let st = {changes:{}, newIds:{}, done:{}, multi:{}};          // 내 작업 기록
let cur = 0, sel = new Set(), uid = null, db = null, user = null, canWrite = false;
let progress = {}, reviews = {}, mySubmittedAt = null, saveTimer = null, saving = false, dirty = false;
const $ = id => document.getElementById(id);
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e; };
const chg = tag => st.changes[tag] || (st.changes[tag] = {});
const mul = tag => st.multi[tag] || (st.multi[tag] = {});
const INC = DATA.map(ep => { const m = {}; ep.people.forEach(p => p.items.forEach(it => { if (it.inc) m[it.crop] = it.inc; })); return m; });
const incOf = (k, tag, crop) => (st.multi[tag] || {})[crop] || null;
const nChanged = () => DATA.reduce((a, ep) => a + Object.keys(st.changes[ep.tag] || {}).length, 0);
function status(t, err) { const s = $("status"); s.textContent = t; s.className = "status" + (err ? " err" : ""); }

function scheduleSave() {
  dirty = true; status("저장 대기…");
  clearTimeout(saveTimer); saveTimer = setTimeout(flush, 800);
}
async function flush() {
  if (!db || !uid || !canWrite || saving || !dirty) return;
  saving = true; dirty = false;
  try {
    await db.doc(`data/users/${uid}/review`).set({changes: st.changes, newIds: st.newIds, done: st.done, multi: st.multi, updatedAt: Date.now()});
    const changed = {}; DATA.forEach(ep => changed[ep.tag] = Object.keys(st.changes[ep.tag] || {}).length);
    await db.doc(`progress/${uid}`).set({changed, done: st.done, updatedAt: Date.now(), submittedAt: mySubmittedAt});
    status(dirty ? "저장 대기…" : "저장됨");
  } catch (e) { dirty = true; status("저장 실패: " + (e && e.code || "알 수 없음") + ". 잠시 뒤 다시 시도합니다.", true); setTimeout(flush, 5000); }
  saving = false; if (dirty) scheduleSave();
}

function tabs() {
  const t = $("tabs"); t.innerHTML = "";
  DATA.forEach((ep, k) => {
    const b = el("div", "tab" + (k === cur ? " on" : ""), (st.done[ep.tag] ? "✓ " : "") + ep.title);
    b.tabIndex = 0; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", k === cur);
    b.append(el("small", null, `${ep.n}개 · 고침 ${Object.keys(st.changes[ep.tag] || {}).length}`));
    const go = () => { cur = k; sel.clear(); render(); window.scrollTo(0, 0); };
    b.onclick = go; b.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } };
    t.append(b);
  });
}
function idLabel(ep, id) {
  const p = ep.people.find(x => x.id === id);
  if (p) return `${id}${p.name ? " " + p.name : ""}${p.desc ? " — " + p.desc : ""}`;
  const n = (st.newIds[ep.tag] || {})[id]; return n != null ? `${id} (새 인물) — ${n}` : id;
}
function others(tag, crop) {   // 제출한 다른 사람들의 최종 ID (내가 제출한 뒤에만)
  if (!mySubmittedAt) return [];
  const out = [];
  for (const [rid, r] of Object.entries(reviews)) {
    if (rid === uid) continue;
    const to = ((r.changes || {})[tag] || {})[crop];
    out.push(to || ORIG[cur][crop]);
  }
  return out;
}
function render() {
  tabs();
  const ep = DATA[cur], c = chg(ep.tag), v = $("view"); v.innerHTML = "";
  const d = el("label", "done"), cb = el("input"); cb.type = "checkbox"; cb.id = "done-" + ep.tag; cb.checked = !!st.done[ep.tag]; cb.disabled = !canWrite;
  cb.onchange = () => { st.done[ep.tag] = cb.checked; scheduleSave(); tabs(); renderPeople(); };
  d.append(cb, document.createTextNode(" 이 회차 다 봤음")); v.append(d);
  ep.people.forEach(p => {
    const r = el("div", "row"), h = el("div", "rh");
    h.append(el("span", "rid", p.id));
    if (p.name) h.append(el("span", "rname", p.name));
    if (p.desc) h.append(el("span", "rdesc", p.desc));
    h.append(el("span", "rdesc", `${p.items.length}개`));
    if (p.id === "MULTI") { const done = p.items.filter(it => incOf(cur, ep.tag, it.crop)).length; h.append(el("span", "rdesc", `포함 인물 확인 ${done}/${p.items.length}`)); }
    if (canWrite) { const all = el("button", null, "이 줄 전체 선택"); all.onclick = () => { p.items.forEach(it => sel.add(it.crop)); render(); }; h.append(all); }
    const g = el("div", "grid");
    if (p.rep) {
      let rep = null; const rb = el("button", null, `처음 나온 장면 보기 (p${String(p.rep_piece).padStart(3, "0")})`);
      rb.onclick = () => { if (rep) { rep.remove(); rep = null; } else { rep = el("div", "rep"); const im = el("img"); im.src = p.rep; im.alt = p.id + "가 처음 나온 장면"; rep.append(im); r.insertBefore(rep, g); } };
      h.append(rb);
    }
    r.append(h);
    p.items.forEach(it => {
      const mine = c[it.crop] || ORIG[cur][it.crop];
      const oth = others(ep.tag, it.crop).filter(x => x !== mine);
      const box = el("div", "it" + (it.note ? " note" : "") + (c[it.crop] ? " chg" : "") + (sel.has(it.crop) ? " sel" : ""));
      box.tabIndex = 0; box.title = it.note || "";
      const im = el("img"); im.src = it.img; im.alt = it.crop; im.loading = "lazy";
      box.append(im, el("div", "n", it.crop));
      if (c[it.crop]) box.append(el("span", "to", "→ " + c[it.crop]));
      if ((c[it.crop] || ORIG[cur][it.crop]) === "MULTI") {
        const mine2 = incOf(cur, ep.tag, it.crop), dr = INC[cur][it.crop];
        if (mine2) box.append(el("div", "inc", "포함: " + mine2.join("+")));
        else if (dr && dr.length) box.append(el("div", "inc draft", "초벌 포함: " + dr.join("+")));
        else box.append(el("div", "inc missing", "포함 인물 미입력"));
      }
      if (oth.length) { box.style.borderColor = "var(--cmp)"; box.append(el("span", "cmp", "다른 답: " + [...new Set(oth)].join(", "))); }
      const toggle = () => { if (!canWrite) return; sel.has(it.crop) ? sel.delete(it.crop) : sel.add(it.crop); render(); };
      box.onclick = toggle; box.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
      g.append(box);
    });
    r.append(g); v.append(r);
  });
  bar();
}
function bar() {
  const ep = DATA[cur];
  $("bar").hidden = sel.size === 0;
  $("nsel").textContent = `선택 ${sel.size}개 →`;
  const s = $("target"), keep = s.value; s.innerHTML = "";
  ep.people.map(p => p.id).filter(i => !SPECIAL.includes(i)).concat(Object.keys(st.newIds[ep.tag] || {}))
    .forEach(i => { const o = el("option", null, idLabel(ep, i)); o.value = i; s.append(o); });
  [["__new__", "새 인물 만들기"], ["UNSURE", "UNSURE — 누구인지 판단 불가"], ["MULTI", "MULTI — 두 명 이상이 비슷한 비중"], ["NOT_PERSON", "NOT_PERSON — 인물 아님"]]
    .forEach(([v, t]) => { const o = el("option", null, t); o.value = v; s.append(o); });
  if ([...s.options].some(o => o.value === keep)) s.value = keep;
  $("memoBox").hidden = s.value !== "__new__";
  multiBox();
}
function multiBox() {
  const ep = DATA[cur], on = $("target").value === "MULTI";
  $("multiBox").hidden = !on; if (!on) return;
  $("multiHint").className = ""; $("multiHint").textContent = "들어 있는 인물을 고르세요 (얼굴이나 몸통이 절반 이상 보이는 인물만)";
  const ids = ep.people.map(p => p.id).filter(i => !SPECIAL.includes(i)).concat(Object.keys(st.newIds[ep.tag] || {}));
  const now = [...sel].map(cr => (incOf(cur, ep.tag, cr) || INC[cur][cr] || []).join("+"));
  const pre = now.length && now.every(x => x === now[0]) ? new Set(now[0].split("+").filter(Boolean)) : new Set();
  const box = $("multiList"); box.innerHTML = "";
  ids.forEach(i => {
    const p = ep.people.find(x => x.id === i), lab = el("label"), cb = el("input");
    cb.type = "checkbox"; cb.value = i; cb.id = "mb-" + i; cb.checked = pre.has(i);
    const short = p ? (p.name || (p.desc || "").slice(0, 14)) : ((st.newIds[ep.tag] || {})[i] || "새 인물").slice(0, 14);
    lab.htmlFor = cb.id; lab.append(cb, document.createTextNode(` ${i} ${short}`)); box.append(lab);
  });
}
$("target").onchange = () => { $("memoBox").hidden = $("target").value !== "__new__"; multiBox(); };
$("apply").onclick = () => {
  const ep = DATA[cur], c = chg(ep.tag); let to = $("target").value;
  if (to === "__new__") {
    const memo = $("memo").value.trim();
    if (!memo) { $("memo").focus(); $("memo").placeholder = "새 인물의 외모를 한 줄 적어 주세요"; return; }
    const nid = st.newIds[ep.tag] || (st.newIds[ep.tag] = {});
    to = "N" + (Object.keys(nid).length + 1); nid[to] = memo; $("memo").value = "";
  }
  let inc = null;
  if (to === "MULTI") {
    inc = [...document.querySelectorAll("#multiList input:checked")].map(x => x.value).sort();
    if (!inc.length) { $("multiHint").className = "err"; $("multiHint").textContent = "들어 있는 인물을 하나 이상 고르세요. 아무도 알아볼 수 없으면 UNSURE를 고릅니다."; return; }
  }
  const m = mul(ep.tag);
  sel.forEach(cr => { if (ORIG[cur][cr] === to) delete c[cr]; else c[cr] = to; if (inc) m[cr] = inc; else delete m[cr]; });
  sel.clear(); scheduleSave(); render(); renderPeople();
};
$("undo").onclick = () => { const c = chg(DATA[cur].tag), m = mul(DATA[cur].tag); sel.forEach(cr => { delete c[cr]; delete m[cr]; }); sel.clear(); scheduleSave(); render(); renderPeople(); };
$("clear").onclick = () => { sel.clear(); render(); };

async function renderPeople() {
  const ids = Object.keys(progress);
  if (uid && canWrite && !ids.includes(uid) && nChanged() === 0) { /* 아직 시작 전 */ }
  const box = $("people");
  if (!ids.length) { box.innerHTML = '<p class="empty">아직 아무도 시작하지 않았습니다. 첫 그림을 고치면 여기에 이름이 나옵니다.</p>'; return; }
  let names = {}; try { names = user ? await user.profiles(ids) : {}; } catch (e) {}
  const t = el("table"), hr = el("tr"); ["검수자"].concat(DATA.map(ep => ep.title), ["제출"]).forEach(x => hr.append(el("th", null, x))); t.append(hr);
  ids.sort().forEach(id => {
    const p = progress[id], tr = el("tr");
    tr.append(el("td", null, ((names[id] && names[id].name) || "팀원") + (id === uid ? " (나)" : "")));
    DATA.forEach(ep => tr.append(el("td", null, `${(p.changed || {})[ep.tag] || 0}개 고침${(p.done || {})[ep.tag] ? " · 다 봄" : ""}`)));
    tr.append(el("td", null, reviews[id] ? "제출함" : "—"));
    t.append(tr);
  });
  box.innerHTML = ""; box.append(t);
}
$("submit").onclick = async () => {
  if (!db || !uid) return;
  const b = $("submit"); b.disabled = true; status("제출 중…");
  try {
    clearTimeout(saveTimer); dirty = true; await flush();
    mySubmittedAt = Date.now();
    await db.doc(`reviews/${uid}`).set({changes: st.changes, newIds: st.newIds, done: st.done, multi: st.multi, submittedAt: mySubmittedAt});
    await db.doc(`progress/${uid}`).update({submittedAt: mySubmittedAt});
    status("제출했습니다. 고친 뒤 다시 누르면 덮어씁니다.");
    render();
  } catch (e) { status("제출 실패: " + (e && e.code || "알 수 없음"), true); }
  b.disabled = false;
};

render();
(async () => {
  const timer = setTimeout(() => status("저장소에 연결하지 못했습니다. 그림은 볼 수 있지만 기록은 남지 않습니다.", true), 10000);
  const claude = window.claude;
  [db, user] = await Promise.all([claude?.use?.("db") ?? null, claude?.use?.("user") ?? null]);
  if (!db || !user) { clearTimeout(timer); $("me").textContent = "로그인한 팀원만 기록할 수 있습니다."; return; }
  uid = await user.id();
  canWrite = !!uid && (await user.can("data.write")) !== false;
  try { const me = await user.me(); $("me").textContent = (me.name || "나") + (canWrite ? "" : " · 보기 전용"); } catch (e) {}
  if (uid) {
    try {
      const snap = await db.doc(`data/users/${uid}/review`).get();
      if (snap.exists) { const d = snap.data(); st = {changes: d.changes || {}, newIds: d.newIds || {}, done: d.done || {}, multi: d.multi || {}}; }
    } catch (e) {}
  }
  clearTimeout(timer);
  $("submit").disabled = !canWrite;
  status(canWrite ? "기록은 자동 저장됩니다." : "이 계정은 보기만 할 수 있습니다.");
  db.collection("progress").onSnapshot(s => { progress = {}; s.docs.forEach(d => progress[d.id] = d.data()); renderPeople(); }, () => {});
  db.collection("reviews").onSnapshot(s => {
    reviews = {}; s.docs.forEach(d => reviews[d.id] = d.data());
    if (uid && reviews[uid]) mySubmittedAt = reviews[uid].submittedAt || mySubmittedAt;
    render(); renderPeople();
  }, () => {});
  render();
})();
</script>
"""


def main(out, html_path):
    data = [episode(tag, title, out) for tag, title in EPISODES]
    here = os.path.dirname(os.path.abspath(__file__))
    for ep in data:
        draft = {r["crop"]: r.get("multi_ids") or "" for r in csv.DictReader(open(os.path.join(here, f"labels_{ep['tag']}.csv"), encoding="utf-8"))}
        for p in ep["people"]:
            for it in p["items"]:
                if p["id"] == "MULTI":
                    it["inc"] = [x for x in draft.get(it["crop"], "").split("+") if x]
    os.makedirs(os.path.dirname(html_path), exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", payload))
    print("저장", html_path, f"{os.path.getsize(html_path) / 1e6:.1f}MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
