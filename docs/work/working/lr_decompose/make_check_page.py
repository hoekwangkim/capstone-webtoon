# 좌우 정답을 사람이 확인하는 페이지(claude.ai 아티팩트용)를 만든다. 그림은 HTML에 넣지 않고 옆 파일(img/)로 둔다.
# 쓰는 법: python make_check_page.py <오린 그림 폴더(레포 밖)> <만들 폴더(레포 밖)>
# 만드는 것: <폴더>/index.html, <폴더>/img/r{줄}_{n|e}.jpg
# 저장 방식 (아티팩트 db capability):
#   checks/<id>     검수자 한 사람의 답 {ans: {컷: ok|flip|other|unsure}, memo: {컷: 글}}. 본인과 편집 권한자만 읽는다
#   progress/<id>   본 컷 수. 모두가 읽는다
# 두 사람의 답이 서로 보이지 않게 한다. model이 낸 답도 넣지 않는다.
# 「다시 볼 컷」 탭 (2026-11-20 추가): oracle_check.csv에서 그림만 본 판단이 오류 목록과 어긋났거나 판단불가였던 컷만 모아,
#   정답 없이 "왼손/오른손/알 수 없음/없음"을 다시 묻는다. 답은 같은 문서의 re, rememo 칸에 저장한다.
import csv
import hashlib
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
HAND = {"L": "왼손", "R": "오른손"}

PAGE = r"""<title>좌우 정답 확인</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* 레이아웃: 위에 고정된 머리(진행, 묶음 탭) · 줄마다 카드 1장 · 카드 안에 정상 컷과 오류 컷을 나란히 두고 컷마다 답 버튼 4개 */
:root{--bg:#f4f5f3;--card:#ffffff;--ink:#1d201c;--sub:#626a60;--line:#d9ddd6;--accent:#2f6f4f;--soft:#e3efe7;--warn:#b98900;--bad:#c23b2f;--onaccent:#ffffff;
--f-ui:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;--f-mono:ui-monospace,"SF Mono",Menlo,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--soft:#22382c;--warn:#e0b33c;--bad:#ff7a6b;--onaccent:#0f140f;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--soft:#22382c;--warn:#e0b33c;--bad:#ff7a6b;--onaccent:#0f140f;color-scheme:dark}
*,*::before,*::after{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:14px/1.55 var(--f-ui)}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--card)}
.wrap{padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding-block:10px}
.top{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
h1{font-size:17px;margin:0}
.me,.status{color:var(--sub);font-size:13px}
.status.err{color:var(--bad)}
.grow{flex:1}
.meter{display:flex;align-items:center;gap:8px;font-size:13px;font-variant-numeric:tabular-nums}
.track{width:120px;height:6px;border-radius:3px;background:var(--line);overflow:hidden}
.fill{display:block;height:100%;background:var(--accent)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
button:hover:not(:disabled){border-color:var(--sub)}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.tab{display:grid;text-align:left;line-height:1.3;padding:5px 12px;border-radius:8px}
.tab small{color:var(--sub);font-variant-numeric:tabular-nums}
.tab.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tab.on small{color:inherit;opacity:.75}
.chip{padding:4px 10px;border-radius:999px;font-size:13px;background:var(--card);font-variant-numeric:tabular-nums}
.chip.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
main{padding-block:12px 60px;max-width:1100px}
details.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;margin:0 0 10px}
details.box summary{cursor:pointer;font-weight:600}
details.box summary small{font-weight:400;color:var(--sub);margin-left:8px}
.help ol,.help ul{margin:8px 0 6px;padding-left:20px;max-width:72ch;display:grid;gap:4px}
.help p{margin:0 0 4px;color:var(--sub);max-width:72ch;font-size:13px}
.ptable{overflow-x:auto;margin-top:6px}
.ptable table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
.ptable th,.ptable td{text-align:left;padding:4px 16px 4px 0;border-bottom:1px solid var(--line);white-space:nowrap}
.tools{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:0 0 14px;padding:12px}
.row.done{border-color:var(--accent)}
.rh{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline;margin-bottom:10px}
.rid{font-weight:700;font-family:var(--f-mono)}
.rwork{color:var(--sub);font-size:13px}
.who{flex-basis:100%;min-width:0}
.who b{color:var(--accent)}
.cuts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px}
.cut{min-width:0;display:grid;gap:8px;align-content:start}
.cut h3{margin:0;font-size:13px;color:var(--sub);font-weight:600;letter-spacing:.02em}
.pic{background:var(--bg);border-radius:8px;padding:4px;text-align:center}
.pic img{display:block;margin:0 auto;max-width:100%;max-height:560px;width:auto;height:auto;cursor:zoom-in}
.pic.big img{max-height:none;cursor:zoom-out}
.gold{font-size:16px;font-weight:700}
.gold small{font-size:12px;font-weight:400;color:var(--sub);margin-left:6px}
.note{font-size:12px;color:var(--warn)}
.ans{display:flex;flex-wrap:wrap;gap:6px}
.ans button{flex:1 1 auto;padding:7px 10px}
.ans button.on{background:var(--accent);color:var(--onaccent);border-color:var(--accent);font-weight:600}
.ans button.on.no{background:var(--bad);border-color:var(--bad)}
.ans button.on.hm{background:var(--warn);border-color:var(--warn)}
.memo{font:inherit;width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
.empty{color:var(--sub);padding:16px 0}
.hint{margin:8px 0 0;color:var(--sub);font-size:13px;max-width:72ch}
.exrow{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.exrow .memo{flex:1 1 180px;width:auto}
textarea.memo{font-family:var(--f-mono);font-size:12px;resize:vertical}
@media (prefers-reduced-motion: reduce){*{transition:none!important}}
</style>
<header class="wrap"><div class="top">
<h1>좌우 정답 확인</h1>
<span class="me" id="me">불러오는 중…</span>
<span class="status" id="status"></span>
<span class="grow"></span>
<span class="meter"><span id="meterText"></span><span class="track"><span class="fill" id="meterFill"></span></span></span>
</div><div class="tabs" id="tabs" role="tablist" aria-label="묶음"></div></header>
<main class="wrap">
<details class="box help" id="help" open><summary>확인 방법</summary>
<ol>
<li>카드 한 장이 오류 목록의 한 줄입니다. 왼쪽은 정상 컷, 오른쪽은 오류 컷입니다.</li>
<li>컷마다 적힌 인물이 적힌 동작을 <b>어느 손</b>으로 하는지 보고, 「정답」에 적힌 손과 같은지 고릅니다. 손은 <b>인물 자신의 왼손·오른손</b>입니다. 그림의 왼쪽·오른쪽이 아닙니다.</li>
<li>그림을 누르면 크게 보입니다.</li>
</ol>
<ul>
<li><b>맞음</b>: 그 인물이 정답에 적힌 손으로 하고 있습니다.</li>
<li><b>반대 손</b>: 그 인물이 반대쪽 손으로 하고 있습니다.</li>
<li><b>다른 컷</b>: 그 인물이나 그 동작이 이 그림에 없습니다. 잘못 오린 그림입니다.</li>
<li><b>애매함</b>: 손이 가려졌거나 너무 작아서 어느 손인지 말하기 어렵습니다.</li>
</ul>
<p><b>「다시 볼 컷」 탭</b>은 그림만으로 손을 정하기 어려웠던 컷을 모은 것입니다. 정답을 보여 주지 않으니 그림만 보고 답해 주세요.</p>
<p>답은 자동으로 저장됩니다. 다른 검수자의 답은 보이지 않고, 진행 상황(본 컷 수)만 서로 보입니다. 「개발용」 24컷을 먼저 봐 주세요.</p>
</details>
<details class="box" id="team"><summary>팀 진행 상황<small id="teamSum">아직 아무도 시작하지 않았습니다</small></summary>
<div class="ptable" id="people"><p class="empty">첫 답을 고르면 여기에 이름이 나옵니다.</p></div></details>
<details class="box" id="export"><summary>답 보내기<small id="exportSum"></small></summary>
<p class="hint" id="exportHint">답이 자동으로 저장되지 않는 계정에서 씁니다. 다 본 뒤 「답 복사」를 누르고, 복사된 글을 담당자에게 메신저로 보내 주세요.</p>
<div class="exrow"><input type="text" class="memo" id="who" placeholder="이름" aria-label="이름"><button type="button" id="copy">답 복사</button></div>
<textarea class="memo" id="exportText" rows="4" readonly aria-label="보낼 답"></textarea>
<p class="status" id="copyMsg"></p></details>
<div class="tools" id="chips" role="group" aria-label="걸러 보기"></div>
<div id="view"></div>
</main>
<script>
const DATA = __DATA__;
const SPLITS = [["dev", "개발용"], ["test", "시험용"]];
const ANS = [["ok", "맞음", ""], ["flip", "반대 손", "no"], ["other", "다른 컷", "no"], ["unsure", "애매함", "hm"]];
const CUTS = DATA.flatMap(r => [r.n.id, r.e.id]);
const RE = __RE__;       // 그림만 보고 다시 판단할 컷. 정답과 정상·오류 구분은 넣지 않는다
const RE_ANS = [["L", "왼손", ""], ["R", "오른손", ""], ["unknown", "알 수 없음", "hm"], ["absent", "인물이나 손이 그림에 없음", "no"]];
let st = {ans: {}, memo: {}, re: {}, rememo: {}};
const fill = d => ({ans: d.ans || {}, memo: d.memo || {}, re: d.re || {}, rememo: d.rememo || {}});
const nRe = () => RE.filter(c => st.re[c.id]).length;
let split = RE.length ? "re" : "dev", filter = "all", uid = null, db = null, user = null, canWrite = false;
let progress = {}, saveTimer = null, saving = false, dirty = false;
const $ = id => document.getElementById(id);
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e; };
const nDone = rows => rows.reduce((a, r) => a + (st.ans[r.n.id] ? 1 : 0) + (st.ans[r.e.id] ? 1 : 0), 0);
const rowDone = r => !!(st.ans[r.n.id] && st.ans[r.e.id]);
const rowOdd = r => [r.n.id, r.e.id].some(c => st.ans[c] && st.ans[c] !== "ok");
function status(t, err) { const s = $("status"); s.textContent = t; s.className = "status" + (err ? " err" : ""); }

// 답은 언제나 이 브라우저에도 남긴다. 저장소에 쓸 수 없는 계정(링크로만 들어온 사람 등)은 「답 보내기」로 복사해 보낸다.
const LS = "lrcheck-answers";
function saveLocal() { try { localStorage.setItem(LS, JSON.stringify({ans: st.ans, memo: st.memo, re: st.re, rememo: st.rememo, who: $("who").value})); } catch (e) {} updateExport(); }
function updateExport() {
  const n = CUTS.filter(c => st.ans[c]).length;      // 지금 있는 컷만 센다(그림이 바뀌어 이름이 달라진 옛 답은 빼고)
  $("exportText").value = JSON.stringify({v: 2, who: $("who").value.trim(), n, ans: st.ans, memo: st.memo, re: st.re, rememo: st.rememo});
  $("exportSum").textContent = `답 ${n}/${CUTS.length}컷` + (RE.length ? ` · 다시 볼 컷 ${nRe()}/${RE.length}` : "");
}
function scheduleSave() {
  saveLocal();
  if (!canWrite) { status("답은 이 기기에만 저장됩니다. 다 보면 「답 보내기」로 보내 주세요."); return; }
  dirty = true; status("저장 대기…"); clearTimeout(saveTimer); saveTimer = setTimeout(flush, 800);
}
async function flush() {
  if (!db || !uid || !canWrite || saving || !dirty) return;
  saving = true; dirty = false;
  try {
    await db.doc(`checks/${uid}`).set({ans: st.ans, memo: st.memo, re: st.re, rememo: st.rememo, updatedAt: Date.now()});
    const done = {re: nRe()}; SPLITS.forEach(([k]) => done[k] = nDone(DATA.filter(r => r.split === k)));
    await db.doc(`progress/${uid}`).set({done, updatedAt: Date.now()});
    status(dirty ? "저장 대기…" : "저장됨");
  } catch (e) { dirty = true; status("저장 실패: " + (e && e.code || "알 수 없음") + ". 잠시 뒤 다시 시도합니다.", true); setTimeout(flush, 5000); }
  saving = false; if (dirty) scheduleSave();
}

function head() {
  const t = $("tabs"); t.innerHTML = "";
  SPLITS.forEach(([k, name]) => {
    const rows = DATA.filter(r => r.split === k), b = el("button", "tab" + (k === split ? " on" : "")); b.type = "button";
    b.setAttribute("role", "tab"); b.setAttribute("aria-selected", k === split);
    b.append(el("b", null, name), el("small", null, `${nDone(rows)}/${rows.length * 2}컷 확인`));
    b.onclick = () => { split = k; filter = "all"; render(); window.scrollTo(0, 0); };
    t.append(b);
  });
  if (RE.length) {
    const b = el("button", "tab" + (split === "re" ? " on" : "")); b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", split === "re");
    b.append(el("b", null, "다시 볼 15컷".replace("15", RE.length)), el("small", null, `${nRe()}/${RE.length}컷 확인`));
    b.onclick = () => { split = "re"; render(); window.scrollTo(0, 0); };
    t.prepend(b);
  }
  const done = nDone(DATA);
  $("meterText").textContent = `내가 본 컷 ${done}/${CUTS.length}`;
  $("meterFill").style.width = Math.round(done / CUTS.length * 100) + "%";
  const rows = DATA.filter(r => r.split === split), c = $("chips"); c.innerHTML = "";
  if (split === "re") return;
  [["all", "전체", rows.length], ["todo", "아직 안 본 줄", rows.filter(r => !rowDone(r)).length], ["odd", "맞음이 아닌 답이 있는 줄", rows.filter(rowOdd).length]].forEach(([k, name, n]) => {
    const b = el("button", "chip" + (filter === k ? " on" : ""), `${name} ${n}`); b.type = "button"; b.setAttribute("aria-pressed", filter === k);
    b.disabled = n === 0 && filter !== k; b.onclick = () => { filter = k; render(); }; c.append(b);
  });
}
function cutBox(r, c, title) {
  const box = el("div", "cut"); box.append(el("h3", null, title));
  const pic = el("div", "pic"), im = el("img"); im.src = c.img; im.alt = `${title}, ${r.desc}`; im.loading = "lazy";
  im.onclick = () => pic.classList.toggle("big"); pic.append(im); box.append(pic);
  const g = el("div", "gold", "정답: " + c.gold); g.append(el("small", null, "인물 자신의 손 기준")); box.append(g);
  if (c.small) box.append(el("div", "note", "조각이 작습니다. 맞는 컷인지 함께 봐 주세요."));
  if (c.redo) box.append(el("div", "note", "그림을 바꿨습니다. 전에는 손이 안 보이는 조각이었습니다. 이 컷을 다시 확인해 주세요."));
  const ans = el("div", "ans"); ans.setAttribute("role", "group"); ans.setAttribute("aria-label", title + " 답");
  const memo = el("input", "memo"); memo.type = "text"; memo.id = "memo-" + c.id; memo.placeholder = "메모 (선택): 무엇이 다른지 한 줄"; memo.value = st.memo[c.id] || "";
  memo.setAttribute("aria-label", title + " 메모");
  const sync = () => { [...ans.children].forEach(b => { const on = st.ans[c.id] === b.dataset.v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }); memo.hidden = !st.ans[c.id] || st.ans[c.id] === "ok"; };
  ANS.forEach(([v, name, cls]) => {
    const b = el("button", cls, name); b.type = "button"; b.dataset.v = v;
    b.onclick = () => { if (st.ans[c.id] === v) delete st.ans[c.id]; else st.ans[c.id] = v; sync(); scheduleSave(); head(); box.closest(".row").classList.toggle("done", rowDone(r)); };
    ans.append(b);
  });
  memo.oninput = () => { const v = memo.value.trim(); if (v) st.memo[c.id] = v; else delete st.memo[c.id]; scheduleSave(); };
  box.append(ans, memo); sync();
  return box;
}
function renderRe(v) {
  const p = el("p", "hint", "정답은 보여 주지 않습니다. 이 그림만 보고 판단해 주세요. 인물 자신의 왼손·오른손입니다(그림의 왼쪽·오른쪽이 아닙니다). 그림만으로 알 수 없으면 「알 수 없음」이 올바른 답입니다. 앞뒤 장면을 떠올려서 채우지 마세요.");
  p.style.margin = "0 0 12px"; v.append(p);
  RE.forEach((c, i) => {
    const card = el("section", "row" + (st.re[c.id] ? " done" : "")), h = el("div", "rh");
    h.append(el("span", "rid", `다시 볼 컷 ${i + 1}`));
    const who = el("div", "who"); who.append(document.createTextNode("인물: "), el("b", null, c.desc), document.createTextNode(c.person ? ` (${c.person})` : ""), document.createTextNode(" · 동작: "), el("b", null, c.action));
    h.append(who);
    const box = el("div", "cut"), pic = el("div", "pic"), im = el("img"); im.src = c.img; im.alt = `${c.desc}, ${c.action}`; im.loading = "lazy";
    im.onclick = () => pic.classList.toggle("big"); pic.append(im);
    const ans = el("div", "ans"); ans.setAttribute("role", "group"); ans.setAttribute("aria-label", `다시 볼 컷 ${i + 1} 답`);
    const sync = () => [...ans.children].forEach(b => { const on = st.re[c.id] === b.dataset.v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    RE_ANS.forEach(([val, name, cls]) => {
      const b = el("button", cls, name); b.type = "button"; b.dataset.v = val;
      b.onclick = () => { if (st.re[c.id] === val) delete st.re[c.id]; else st.re[c.id] = val; sync(); scheduleSave(); head(); card.classList.toggle("done", !!st.re[c.id]); };
      ans.append(b);
    });
    const memo = el("input", "memo"); memo.type = "text"; memo.id = "rememo-" + c.id; memo.placeholder = "메모 (선택): 무엇을 보고 판단했는지 한 줄"; memo.value = st.rememo[c.id] || "";
    memo.setAttribute("aria-label", `다시 볼 컷 ${i + 1} 메모`);
    memo.oninput = () => { const t = memo.value.trim(); if (t) st.rememo[c.id] = t; else delete st.rememo[c.id]; scheduleSave(); };
    box.append(pic, el("div", "gold", "이 인물이 이 동작을 하는 손은?"), ans, memo); sync();
    card.append(h, box); v.append(card);
  });
}
function render() {
  head();
  const v = $("view"); v.innerHTML = "";
  if (split === "re") { renderRe(v); return; }
  const rows = DATA.filter(r => r.split === split).filter(r => filter === "all" || (filter === "todo" ? !rowDone(r) : rowOdd(r)));
  if (!rows.length) { const p = el("p", "empty", "이 조건에 맞는 줄이 없습니다. "), b = el("button", null, "전체 보기"); b.onclick = () => { filter = "all"; render(); }; p.append(b); v.append(p); return; }
  rows.forEach(r => {
    const card = el("section", "row" + (rowDone(r) ? " done" : "")), h = el("div", "rh");
    h.append(el("span", "rid", r.id), el("span", "rwork", `${r.work} ${r.ep}화 · 오류 목록 ${r.row}번 줄`));
    const who = el("div", "who"); who.append(document.createTextNode("인물: "), el("b", null, r.desc), document.createTextNode(r.person ? ` (${r.person})` : ""), document.createTextNode(" · 동작: "), el("b", null, r.action));
    h.append(who);
    const cuts = el("div", "cuts"); cuts.append(cutBox(r, r.n, "정상 컷"), cutBox(r, r.e, "오류 컷"));
    card.append(h, cuts); v.append(card);
  });
}
async function renderPeople() {
  const ids = Object.keys(progress), box = $("people");
  if (!ids.length) { $("teamSum").textContent = "아직 아무도 시작하지 않았습니다"; box.innerHTML = '<p class="empty">첫 답을 고르면 여기에 이름이 나옵니다.</p>'; return; }
  $("teamSum").textContent = `${ids.length}명 시작`;
  let names = {}; try { names = user ? await user.profiles(ids) : {}; } catch (e) {}
  const t = el("table"), hr = el("tr"); ["검수자"].concat(SPLITS.map(([k, name]) => name)).forEach(x => hr.append(el("th", null, x))); t.append(hr);
  ids.sort().forEach(id => {
    const tr = el("tr"); tr.append(el("td", null, ((names[id] && names[id].name) || "팀원") + (id === uid ? " (나)" : "")));
    SPLITS.forEach(([k]) => tr.append(el("td", null, `${(progress[id].done || {})[k] || 0}/${DATA.filter(r => r.split === k).length * 2}컷`)));
    t.append(tr);
  });
  box.innerHTML = ""; box.append(t);
}
try { if (localStorage.getItem("lrcheck-help") === "closed") $("help").open = false; } catch (e) {}
$("help").addEventListener("toggle", () => { try { localStorage.setItem("lrcheck-help", $("help").open ? "open" : "closed"); } catch (e) {} });

const LOCAL_MSG = "답은 이 기기에만 저장됩니다. 다 보면 「답 보내기」로 보내 주세요.";
try { const s = JSON.parse(localStorage.getItem(LS) || "null"); if (s) { st = fill(s); $("who").value = s.who || ""; } } catch (e) {}
$("who").oninput = saveLocal;
$("copy").onclick = () => {
  updateExport(); const t = $("exportText"), msg = $("copyMsg");
  const manual = () => { t.focus(); t.select(); msg.textContent = "자동 복사가 막혔습니다. 위 글이 선택돼 있으니 직접 복사해 주세요."; };
  try { navigator.clipboard.writeText(t.value).then(() => { msg.textContent = "복사했습니다. 담당자에게 메신저로 붙여 넣어 보내 주세요."; }, manual); } catch (e) { manual(); }
};
updateExport();
render();
(async () => {
  const localMode = () => { status(LOCAL_MSG); $("export").open = true; };
  const timer = setTimeout(localMode, 10000);
  const claude = window.claude;
  [db, user] = await Promise.all([claude?.use?.("db") ?? null, claude?.use?.("user") ?? null]);
  if (!db || !user) { clearTimeout(timer); $("me").textContent = "저장소에 연결되지 않은 계정"; localMode(); return; }
  uid = await user.id();
  canWrite = !!uid && (await user.can("data.write")) !== false;
  try { const me = await user.me(); $("me").textContent = (me.name || "나") + (canWrite ? "" : " · 저장소에 쓸 수 없는 계정"); if (!$("who").value && me.name) $("who").value = me.name; } catch (e) {}
  let pushLocal = false;
  if (uid) {
    try {
      const snap = await db.doc(`checks/${uid}`).get(), d = snap.exists ? snap.data() : null;
      const cnt = x => Object.keys(x.ans || {}).length + Object.keys(x.re || {}).length;
      if (d && cnt(d) >= cnt(st)) st = fill(d);
      else pushLocal = Object.keys(st.ans).length > 0;       // 이 기기에만 있던 답을 저장소로 올린다
    } catch (e) {}
  }
  clearTimeout(timer);
  if (canWrite) { status("답은 자동 저장됩니다."); $("exportHint").textContent = "이 계정은 답이 자동으로 저장되므로 보낼 필요가 없습니다. 저장이 안 될 때만 쓰세요."; }
  else localMode();
  db.collection("progress").onSnapshot(s => { progress = {}; s.docs.forEach(d => progress[d.id] = d.data()); renderPeople(); }, () => {});
  updateExport(); render();
  if (pushLocal && canWrite) scheduleSave();
})();
</script>
"""


def main(crops, out):
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")) if r["use"] == "yes"]
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    data, files = [], set()
    for r in rows:
        rec = {"id": f"r{int(r['row']):03d}", "row": int(r["row"]), "split": r["split"], "work": r["work"], "ep": int(r["ep"]),
               "person": r["person"], "desc": r["desc"], "action": r["action"]}
        for kind, gold in (("n", r["normal_side"]), ("e", r["error_side"])):
            # 확인을 받은 뒤 오류 컷을 다시 오린 줄은 컷 이름과 파일 이름에 2를 붙인다. 옛 그림에 한 답이 새 그림에 붙지 않게 한다.
            redo = kind == "e" and "다름" in r.get("e_pick", "")
            name = r[f"{kind}_file"].replace(".png", "2.jpg" if redo else ".jpg")
            im = Image.open(os.path.join(crops, r[f"{kind}_file"])).convert("RGB")
            if name not in files:
                im.save(os.path.join(out, "img", name), "JPEG", quality=85); files.add(name)
            rec[kind] = {"id": f"{rec['id']}_{kind}" + ("2" if redo else ""), "img": "img/" + name, "gold": HAND[gold], "small": min(im.size) < 400, "redo": redo}
        data.append(rec)
    re_cuts = []
    oc = os.path.join(HERE, "oracle_check.csv")
    if os.path.exists(oc):       # 그림만 본 판단이 오류 목록과 어긋났거나, 그림만으로는 판단하지 못한 컷
        byid = {}
        for rec in data:
            for kind in ("n", "e"):
                cid = rec[kind]["id"]; byid[cid[:-1] if cid.endswith("_e2") else cid] = (rec, rec[kind])
        for r in csv.DictReader(open(oc, encoding="utf-8")):
            if r["own_ok"] in ("False", ""):
                rec, c = byid[r["cut"]]
                re_cuts.append({"id": r["cut"], "img": c["img"], "desc": rec["desc"], "person": rec["person"], "action": rec["action"]})
        re_cuts.sort(key=lambda x: hashlib.md5(x["id"].encode()).hexdigest())      # 같은 줄의 두 컷이 붙어 나오지 않게 섞는다
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", payload).replace("__RE__", json.dumps(re_cuts, ensure_ascii=False).replace("</", "<\\/")))
    size = sum(os.path.getsize(os.path.join(out, "img", n)) for n in files)
    print("다시 볼 컷", len(re_cuts))
    print("줄", len(data), "그림", len(files), f"{size / 1e6:.1f}MB", "→", out)
    json.dump(sorted("img/" + n for n in files), open(os.path.join(out, "files.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
