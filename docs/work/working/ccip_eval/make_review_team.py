# 팀이 함께 쓰는 라벨 검수 페이지(claude.ai 아티팩트용)를 만든다. 그림은 썸네일로 파일 안에 넣는다.
# 쓰는 법: python make_review_team.py <그림 출력 폴더(레포 밖)> <만들 html 경로(레포 밖)>
# 저장 방식 (아티팩트 db capability):
#   data/users/<id>/review   검수자 본인만 읽고 쓰는 작업 중 기록 (다른 사람과 소유자도 못 읽음)
#   progress/<id>            진행 상황(고친 수, 다 본 회차). 모두가 읽음
#   reviews/<id>             「제출」을 누르면 복사되는 최종 검수 결과. 모두가 읽음. Claude가 여기서 모은다
# 남의 답은 제출된 뒤에만 보이고, 그것도 본인이 제출한 뒤에만 화면에 비교로 띄운다.
# MULTI(두 명 이상이 함께 든 그림)는 들어 있는 인물을 고르게 한다. 라벨 CSV의 multi_ids를 초벌로 보여 주고,
#   검수자가 고른 것은 multi 필드(태그 → 그림 → 인물 ID 목록)로 저장·제출한다. (2026-11-19 추가)
# 저장소에 쓸 수 없는 계정(링크로만 들어온 사람)도 고를 수 있다. 기록은 localStorage에 남고 「답 보내기」로 JSON을 복사해 보낸다.
#   받은 JSON은 파일로 저장해 merge_reviews.py의 입력 폴더에 넣으면 된다(키가 reviews 문서와 같다). (2026-11-19 추가)
# 화면 (2026-11-19 고침): 인물 목차, 걸러 보기, 그림 크기, 줄마다 「확인함」과 접기, 얼굴을 보고 고르는 아래 막대.
#   확인한 줄은 seen 필드(태그 → 인물 ID)로 본인 기록에만 저장하고, progress에는 줄 수만 올린다. 제출(reviews)에는 넣지 않는다.
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_review import EPISODES, episode  # noqa: E402

PAGE = r"""<title>웹툰 인물 라벨 검수</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* 레이아웃: 위에 고정된 머리(제출, 회차 탭) · 넓은 화면은 왼쪽 인물 목차 + 오른쪽 인물 줄 · 그림을 고르면 아래에 인물 고르기 막대 */
:root{--bg:#f4f5f3;--card:#ffffff;--ink:#1d201c;--sub:#626a60;--line:#d9ddd6;--accent:#2f6f4f;--soft:#e3efe7;--warn:#b98900;--bad:#c23b2f;--cmp:#6a4bb5;--onaccent:#ffffff;--onmark:#ffffff;--shadow:rgb(20 30 20 / .10);
--f-ui:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;--f-mono:ui-monospace,"SF Mono",Menlo,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--soft:#22382c;--warn:#e0b33c;--bad:#ff7a6b;--cmp:#b49cf5;--onaccent:#0f140f;--onmark:#14110f;--shadow:rgb(0 0 0 / .45);color-scheme:dark}}
:root[data-theme="dark"]{--bg:#161816;--card:#202320;--ink:#e8ebe6;--sub:#9aa396;--line:#353a33;--accent:#6cc092;--soft:#22382c;--warn:#e0b33c;--bad:#ff7a6b;--cmp:#b49cf5;--onaccent:#0f140f;--onmark:#14110f;--shadow:rgb(0 0 0 / .45);color-scheme:dark}
*,*::before,*::after{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:14px/1.55 var(--f-ui)}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--card)}
.wrap{padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding-block:10px}
.top{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
h1{font-size:17px;margin:0;text-wrap:balance}
.me,.status{color:var(--sub);font-size:13px}
.status.err{color:var(--bad)}
.grow{flex:1}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
button:hover:not(:disabled){border-color:var(--sub)}
button.primary{background:var(--accent);color:var(--onaccent);border-color:var(--accent);font-weight:600}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tabs{display:flex;gap:6px;margin-top:10px;overflow-x:auto;padding:2px}
.tab{flex:none;display:grid;text-align:left;line-height:1.3;padding:5px 12px;border-radius:8px}
.tab b{font-weight:600}
.tab small{color:var(--sub);font-variant-numeric:tabular-nums}
.tab.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tab.on small{color:inherit;opacity:.75}
main{padding-block:12px calc(var(--bh,0px) + 48px)}
details.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;margin:0 0 10px}
details.box summary{cursor:pointer;font-weight:600}
details.box summary small{font-weight:400;color:var(--sub);margin-left:8px}
.help ol{margin:8px 0 6px;padding-left:20px;max-width:72ch;display:grid;gap:4px}
.help p{margin:0 0 4px;color:var(--sub);max-width:72ch;font-size:13px}
.ptable{overflow-x:auto;margin-top:6px}
.ptable table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;min-width:100%}
.ptable th,.ptable td{text-align:left;padding:4px 14px 4px 0;border-bottom:1px solid var(--line);white-space:nowrap}
.tools{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:0 0 12px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:13px;font-variant-numeric:tabular-nums;background:var(--card)}
.chip i{width:11px;height:11px;border-radius:3px;border:3px solid var(--c)}
.chip.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.opts{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-left:auto;font-size:13px;color:var(--sub)}
.opts label{display:inline-flex;gap:5px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{border:0;border-radius:0;padding:3px 10px;font-size:13px;background:var(--card)}
.seg button.on{background:var(--ink);color:var(--bg)}
.meter{display:flex;align-items:center;gap:8px;font-variant-numeric:tabular-nums}
.track{width:110px;height:6px;border-radius:3px;background:var(--line);overflow:hidden}
.fill{display:block;height:100%;background:var(--accent)}
.layout{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
.index{display:flex;gap:6px;overflow-x:auto;padding:2px 2px 6px;min-width:0}
.ix,.pk{flex:none;display:flex;align-items:center;gap:8px;padding:4px 10px 4px 4px;border-radius:8px;background:var(--card);text-align:left;max-width:200px}
.ix img,.pk img,.ph{width:30px;height:30px;border-radius:6px;object-fit:cover;object-position:top;flex:none;background:var(--bg)}
.ph{display:grid;place-items:center;font-size:11px;font-weight:700;color:var(--sub);border:1px dashed var(--line)}
.t{min-width:0;display:grid;line-height:1.25}
.t b{font-family:var(--f-mono);font-size:12px}
.t span{font-size:11px;color:var(--sub);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ix .m{margin-left:auto;padding-left:6px;display:flex;gap:5px;align-items:center;font-size:11px;color:var(--sub);font-variant-numeric:tabular-nums}
.ix .dot{width:7px;height:7px;border-radius:50%;background:var(--bad)}
.ix .ok{color:var(--accent);font-weight:700}
.ix.seen{background:var(--soft)}
@media (min-width:900px){
  .layout{grid-template-columns:220px minmax(0,1fr);align-items:start}
  .index{flex-direction:column;overflow-x:visible;overflow-y:auto;position:sticky;top:calc(env(safe-area-inset-top,0px) + var(--hh,100px) + 10px);max-height:calc(100vh - var(--hh,100px) - var(--bh,0px) - 30px);padding:2px 6px 2px 2px}
  .ix{max-width:none;width:100%}
}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:0 0 12px;padding:10px;scroll-margin-top:calc(var(--hh,100px) + 12px)}
.row.seen{border-color:var(--accent)}
.rh{display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center}
.rh .av{width:42px;height:42px;border-radius:8px}
.who{min-width:0;flex:1 1 240px;display:grid;line-height:1.4}
.rid{font-weight:700;font-family:var(--f-mono)}
.rname{color:var(--accent);font-weight:600;margin-left:6px}
.rcount{color:var(--sub);font-size:13px;margin-left:8px;font-variant-numeric:tabular-nums}
.rdesc{color:var(--sub);font-size:13px}
.acts{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.acts button{font-size:12px;padding:3px 8px}
.seenbox{display:inline-flex;gap:6px;align-items:center;font-size:13px;font-weight:600;padding:3px 9px;border:1px solid var(--line);border-radius:6px;cursor:pointer;background:var(--bg)}
.row.seen .seenbox{background:var(--soft);border-color:var(--accent)}
.row.folded .grid,.row.folded .rep,.row.folded .nofold{display:none}
.grid{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
#view{--tw:128px}
#view[data-size="l"]{--tw:188px}
.it{position:relative;width:var(--tw);max-width:calc(50% - 4px);border:3px solid transparent;border-radius:8px;background:var(--bg);cursor:pointer;padding:2px}
.it img{display:block;width:100%;height:calc(var(--tw) * 1.14);object-fit:contain}
.it .n{font-size:11px;color:var(--sub);text-align:center;font-family:var(--f-mono)}
.it.note{border-color:var(--warn)}
.it.chg{border-color:var(--bad)}
.it.diff{border-color:var(--cmp)}
.it.sel{outline:3px solid var(--accent);outline-offset:1px;background:var(--soft)}
.it.sel::after{content:"✓";position:absolute;top:4px;right:4px;width:20px;height:20px;border-radius:50%;background:var(--accent);color:var(--onaccent);font-size:13px;font-weight:700;line-height:20px;text-align:center}
.it .to{position:absolute;top:4px;left:4px;background:var(--bad);color:var(--onmark);font-size:11px;font-weight:700;padding:1px 5px;border-radius:4px}
.it .cmp{background:var(--cmp);color:var(--onmark);font-size:10px;padding:1px 4px;border-radius:4px;line-height:1.3;margin-top:2px}
.it .inc{font-size:11px;line-height:1.35;text-align:center;background:var(--card);border-radius:4px;padding:1px 3px;margin-top:2px}
.it .inc.draft{color:var(--sub)}
.it .inc.missing{color:var(--bad);font-weight:600}
.it .cap{font-size:11px;line-height:1.3;color:var(--sub);padding:2px 3px 0;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.rep img{max-height:520px;border-radius:6px;margin-top:10px}
.finish{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;background:var(--card);border:1px dashed var(--line);border-radius:10px;padding:12px}
.finish label{font-weight:600;display:inline-flex;gap:6px;align-items:center}
.empty{color:var(--sub);padding:16px 0}
.bar{position:fixed;left:0;right:0;bottom:0;z-index:6;background:var(--card);border-top:1px solid var(--line);box-shadow:0 -6px 18px var(--shadow);padding-block:10px calc(10px + env(safe-area-inset-bottom,0px));display:grid;gap:8px;max-height:62vh;overflow-y:auto}
.barhead,.baract{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}
.selnote{color:var(--sub);font-size:13px;min-width:0;flex:1 1 200px}
.picker{display:flex;gap:6px;overflow-x:auto;padding:2px 2px 6px;min-width:0}
.pk{background:var(--bg)}
.pk img,.pk .ph{width:38px;height:38px}
.pk.on{border-color:var(--accent);background:var(--soft);box-shadow:inset 0 0 0 1px var(--accent)}
@media (min-width:900px){.picker{flex-wrap:wrap;overflow-x:visible;overflow-y:auto;max-height:100px}}
.memo input{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-width:0;width:min(360px,100%)}
.multi{display:flex;gap:4px 12px;align-items:center;flex-wrap:wrap}
.multi label{display:inline-flex;gap:4px;align-items:center;font-size:13px;white-space:nowrap}
#multiHint{font-size:12px;color:var(--sub);flex-basis:100%}
#multiHint.err{color:var(--bad);font-weight:600}
.hint{margin:8px 0 0;color:var(--sub);font-size:13px;max-width:72ch}
.exrow{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.ex{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-width:0;width:100%}
.exrow .ex{flex:1 1 180px;width:auto}
textarea.ex{font-family:var(--f-mono);font-size:12px;resize:vertical}
@media (prefers-reduced-motion: reduce){*{transition:none!important;scroll-behavior:auto!important}}
</style>
<header class="wrap" id="head"><div class="top">
<h1>웹툰 인물 라벨 검수</h1>
<span class="me" id="me">불러오는 중…</span>
<span class="status" id="status"></span>
<span class="grow"></span>
<button class="primary" id="submit" disabled>검수 결과 제출</button>
</div><div class="tabs" id="tabs" role="tablist" aria-label="회차"></div></header>
<main class="wrap">
<details class="box help" id="help"><summary>검수 방법</summary>
<ol>
<li>한 줄은 같은 인물로 묶인 그림입니다. <b>다른 사람</b>이 섞여 있으면 그 그림을 누릅니다. 여러 개를 함께 고를 수 있습니다.</li>
<li>아래에 뜨는 막대에서 맞는 인물을 고르고 「적용」을 누릅니다. 두 명 이상이 함께 든 그림은 <b>MULTI</b>를 고르고, 얼굴이나 몸통이 절반 이상 보이는 인물만 체크합니다.</li>
<li>줄을 다 봤으면 「이 줄 확인함」을 체크합니다. 회차를 다 보면 맨 아래 「이 회차 다 봤음」을 체크합니다.</li>
<li>회차 네 개를 다 보면 위의 「검수 결과 제출」을 누릅니다. 고친 뒤 다시 누르면 덮어씁니다.</li>
</ol>
<p>링크로만 들어온 계정은 기록이 이 기기에만 남습니다. 그때는 다 본 뒤 아래 「답 보내기」로 보내 주세요.</p>
<p>기록은 자동으로 저장되고 본인만 볼 수 있습니다. 다른 팀원에게는 진행 상황만 보입니다. 제출한 사람끼리는 답이 다른 그림이 보라색 테두리로 표시됩니다.</p>
<p>그림 아래 회색 글은 라벨을 먼저 붙인 AI가 남긴 메모이고, 「초벌 포함」은 AI가 먼저 적은 포함 인물입니다.</p>
</details>
<details class="box" id="team"><summary>팀 진행 상황<small id="teamSum">아직 아무도 시작하지 않았습니다</small></summary>
<div class="ptable" id="people"><p class="empty">첫 그림을 고치면 여기에 이름이 나옵니다.</p></div></details>
<details class="box" id="export"><summary>답 보내기<small id="exportSum"></small></summary>
<p class="hint" id="exportHint">기록이 자동으로 저장되지 않는 계정에서 씁니다. 다 본 뒤 「답 복사」를 누르고, 복사된 글을 담당자에게 메신저로 보내 주세요.</p>
<div class="exrow"><input type="text" class="ex" id="who" placeholder="이름" aria-label="이름"><button type="button" id="copy">답 복사</button></div>
<textarea class="ex" id="exportText" rows="4" readonly aria-label="보낼 답"></textarea>
<p class="status" id="copyMsg"></p></details>
<div class="tools">
<div class="chips" id="chips" role="group" aria-label="그림 걸러 보기"></div>
<div class="opts">
<span class="meter"><span id="meterText"></span><span class="track"><span class="fill" id="meterFill"></span></span></span>
<span>그림 크기 <span class="seg" role="group" aria-label="그림 크기"><button type="button" id="sizeM">작게</button><button type="button" id="sizeL">크게</button></span></span>
<label><input type="checkbox" id="fold"> 확인한 줄 접기</label>
</div></div>
<div class="layout"><nav class="index" id="index" aria-label="인물 목차"></nav><div id="view"></div></div>
</main>
<div class="bar wrap" id="bar" hidden>
<div class="barhead"><b id="nsel"></b><span class="selnote" id="selnote"></span><button type="button" id="clear">선택 해제</button></div>
<div class="picker" id="picker" role="listbox" aria-label="바꿀 인물"></div>
<div class="memo" id="memoBox" hidden><input type="text" id="memo" placeholder="새 인물 외모 (예: 빨간 트레이닝복 남학생)" aria-label="새 인물 외모"></div>
<div class="multi" id="multiBox" hidden><span id="multiHint"></span><span id="multiList" class="multi"></span></div>
<div class="baract"><button type="button" class="primary" id="apply">적용</button><button type="button" id="undo">원래 ID로 되돌리기</button></div>
</div>
<script>
const DATA = __DATA__;
const SPECIAL = ["UNSURE", "MULTI", "NOT_PERSON"];
const SPECIAL_TEXT = {__new__: ["새 인물", "목록에 없는 사람"], UNSURE: ["UNSURE", "누구인지 판단 불가"], MULTI: ["MULTI", "두 명 이상이 비슷한 비중"], NOT_PERSON: ["NOT_PERSON", "인물 아님"]};
const SPECIAL_MARK = {__new__: "+", UNSURE: "?", MULTI: "2+", NOT_PERSON: "✕"};
const MULTI_HINT = "들어 있는 인물을 고르세요 (얼굴이나 몸통이 절반 이상 보이는 인물만)";
const ORIG = DATA.map(ep => { const m = {}; ep.people.forEach(p => p.items.forEach(it => m[it.crop] = p.id)); return m; });
const INC = DATA.map(ep => { const m = {}; ep.people.forEach(p => p.items.forEach(it => { if (it.inc) m[it.crop] = it.inc; })); return m; });
let st = {changes:{}, newIds:{}, done:{}, multi:{}, seen:{}};          // 내 작업 기록 (seen: 확인한 줄, 본인 기록에만 둔다)
let cur = 0, sel = new Set(), filter = "all", target = "", unfolded = new Set(), repOpen = new Set();
let uid = null, db = null, user = null, canWrite = false;
let progress = {}, reviews = {}, mySubmittedAt = null, saveTimer = null, saving = false, dirty = false;
let prefs = {size: "m", fold: true, help: true};                       // 이 브라우저에만 남는 보기 설정
try { Object.assign(prefs, JSON.parse(localStorage.getItem("review-prefs") || "{}")); } catch (e) {}
const savePrefs = () => { try { localStorage.setItem("review-prefs", JSON.stringify(prefs)); } catch (e) {} };
const $ = id => document.getElementById(id);
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e; };
const chg = tag => st.changes[tag] || (st.changes[tag] = {});
const mul = tag => st.multi[tag] || (st.multi[tag] = {});
const seenIn = tag => st.seen[tag] || {};
const incOf = (tag, crop) => (st.multi[tag] || {})[crop] || null;
const finalId = (k, crop) => (st.changes[DATA[k].tag] || {})[crop] || ORIG[k][crop];
const nChanged = () => DATA.reduce((a, ep) => a + Object.keys(st.changes[ep.tag] || {}).length, 0);
const nSeen = ep => ep.people.filter(p => seenIn(ep.tag)[p.id]).length;
const rowId = id => "row-" + id;
function status(t, err) { const s = $("status"); s.textContent = t; s.className = "status" + (err ? " err" : ""); }

// 기록은 언제나 이 브라우저에도 남긴다. 저장소에 쓸 수 없는 계정(링크로만 들어온 사람 등)은 「답 보내기」로 복사해 보낸다.
const LS = "review-answers";
const LOCAL_MSG = "기록은 이 기기에만 저장됩니다. 다 보면 「답 보내기」로 보내 주세요.";
let localAt = 0;
function saveLocal() { localAt = Date.now(); try { localStorage.setItem(LS, JSON.stringify({st, who: $("who").value, updatedAt: localAt})); } catch (e) {} updateExport(); }
function updateExport() {
  $("exportText").value = JSON.stringify({v: 1, who: $("who").value.trim(), changes: st.changes, newIds: st.newIds, done: st.done, multi: st.multi});
  $("exportSum").textContent = `고침 ${nChanged()}개 · 다 본 회차 ${DATA.filter(ep => st.done[ep.tag]).length}/${DATA.length}`;
}
function scheduleSave() {
  saveLocal();
  if (!canWrite) { status(LOCAL_MSG); return; }
  dirty = true; status("저장 대기…");
  clearTimeout(saveTimer); saveTimer = setTimeout(flush, 800);
}
async function flush() {
  if (!db || !uid || !canWrite || saving || !dirty) return;
  saving = true; dirty = false;
  try {
    await db.doc(`data/users/${uid}/review`).set({changes: st.changes, newIds: st.newIds, done: st.done, multi: st.multi, seen: st.seen, updatedAt: Date.now()});
    const changed = {}, seen = {}; DATA.forEach(ep => { changed[ep.tag] = Object.keys(st.changes[ep.tag] || {}).length; seen[ep.tag] = nSeen(ep); });
    await db.doc(`progress/${uid}`).set({changed, seen, done: st.done, updatedAt: Date.now(), submittedAt: mySubmittedAt});
    status(dirty ? "저장 대기…" : "저장됨");
  } catch (e) { dirty = true; status("저장 실패: " + (e && e.code || "알 수 없음") + ". 잠시 뒤 다시 시도합니다.", true); setTimeout(flush, 5000); }
  saving = false; if (dirty) scheduleSave();
}

function others(k, crop) {   // 제출한 다른 사람들의 최종 ID (내가 제출한 뒤에만)
  if (!mySubmittedAt) return [];
  const tag = DATA[k].tag, out = [];
  for (const [rid, r] of Object.entries(reviews)) {
    if (rid === uid) continue;
    out.push(((r.changes || {})[tag] || {})[crop] || ORIG[k][crop]);
  }
  return out;
}
function flags(k, it) {      // 그림 하나의 상태. 걸러 보기와 테두리 색에 함께 쓴다
  const tag = DATA[k].tag, mine = finalId(k, it.crop);
  const oth = [...new Set(others(k, it.crop).filter(x => x !== mine))];
  return {mine, oth, note: !!it.note, chg: !!(st.changes[tag] || {})[it.crop], multi: mine === "MULTI" && !incOf(tag, it.crop), diff: oth.length > 0};
}
const match = f => filter === "all" || f[filter];
function avatar(p) {
  if (!p.items.length) return el("span", "ph", (SPECIAL_MARK[p.id] || p.id).slice(0, 2));
  const im = el("img"); im.src = p.items[0].img; im.alt = ""; im.loading = "lazy"; return im;
}
function go(k) { cur = k; sel.clear(); target = ""; filter = "all"; unfolded.clear(); repOpen.clear(); render(); window.scrollTo(0, 0); }

function tabs() {
  const t = $("tabs"); t.innerHTML = "";
  DATA.forEach((ep, k) => {
    const b = el("button", "tab" + (k === cur ? " on" : "")); b.type = "button";
    b.setAttribute("role", "tab"); b.setAttribute("aria-selected", k === cur);
    b.append(el("b", null, (st.done[ep.tag] ? "✓ " : "") + ep.title),
      el("small", null, `그림 ${ep.n}개 · 줄 ${nSeen(ep)}/${ep.people.length} 확인 · 고침 ${Object.keys(st.changes[ep.tag] || {}).length}`));
    b.onclick = () => go(k); t.append(b);
  });
}
function toolbar() {
  const ep = DATA[cur], n = {all: 0, note: 0, chg: 0, multi: 0, diff: 0};
  ep.people.forEach(p => p.items.forEach(it => { const f = flags(cur, it); n.all++; ["note", "chg", "multi", "diff"].forEach(key => { if (f[key]) n[key]++; }); }));
  const defs = [["all", "전체", null], ["note", "AI가 애매하다고 적은 그림", "--warn"], ["chg", "내가 고친 그림", "--bad"], ["multi", "포함 인물 확인 전", null]];
  if (mySubmittedAt) defs.push(["diff", "다른 팀원과 답이 다른 그림", "--cmp"]);
  const c = $("chips"); c.innerHTML = "";
  defs.forEach(([key, text, color]) => {
    const b = el("button", "chip" + (filter === key ? " on" : "")); b.type = "button"; b.setAttribute("aria-pressed", filter === key);
    if (color) { const i = el("i"); i.style.setProperty("--c", `var(${color})`); b.append(i); }
    b.append(document.createTextNode(`${text} ${n[key]}`));
    b.disabled = n[key] === 0 && filter !== key;
    b.onclick = () => { filter = key; sel.clear(); render(); };
    c.append(b);
  });
  const seen = nSeen(ep), rows = ep.people.length;
  $("meterText").textContent = `줄 ${seen}/${rows} 확인`;
  $("meterFill").style.width = (rows ? Math.round(seen / rows * 100) : 0) + "%";
  $("sizeM").className = prefs.size === "m" ? "on" : ""; $("sizeL").className = prefs.size === "l" ? "on" : "";
  $("sizeM").setAttribute("aria-pressed", prefs.size === "m"); $("sizeL").setAttribute("aria-pressed", prefs.size === "l");
  $("fold").checked = !!prefs.fold;
}
function index() {
  const ep = DATA[cur], box = $("index"); box.innerHTML = "";
  ep.people.forEach(p => {
    const shown = p.items.filter(it => match(flags(cur, it))).length;
    const b = el("button", "ix" + (seenIn(ep.tag)[p.id] ? " seen" : "")); b.type = "button"; b.disabled = shown === 0;
    const t = el("span", "t"); t.append(el("b", null, p.id), el("span", null, p.name || p.desc || (SPECIAL_TEXT[p.id] || ["", ""])[1]));
    const m = el("span", "m");
    if (p.items.some(it => (st.changes[ep.tag] || {})[it.crop])) { const d = el("span", "dot"); d.title = "내가 고친 그림이 있는 줄"; m.append(d); }
    m.append(document.createTextNode(filter === "all" ? p.items.length : `${shown}/${p.items.length}`));
    if (seenIn(ep.tag)[p.id]) m.append(el("span", "ok", "✓"));
    b.append(avatar(p), t, m);
    b.onclick = () => { const r = $(rowId(p.id)); if (r) r.scrollIntoView({behavior: "smooth", block: "start"}); };
    box.append(b);
  });
}
function syncSel(root) {
  (root || document).querySelectorAll(".it").forEach(b => { const on = sel.has(b.dataset.crop); b.classList.toggle("sel", on); b.setAttribute("aria-pressed", on); });
}
function list() {
  const ep = DATA[cur], c = chg(ep.tag), v = $("view"); v.innerHTML = ""; v.dataset.size = prefs.size;
  let rowsShown = 0;
  ep.people.forEach(p => {
    const items = p.items.map(it => [it, flags(cur, it)]).filter(([, f]) => match(f));
    if (!items.length) return;
    rowsShown++;
    const seen = !!seenIn(ep.tag)[p.id], canFold = seen && prefs.fold && filter === "all";
    const r = el("section", "row" + (seen ? " seen" : "") + (canFold && !unfolded.has(p.id) ? " folded" : "")); r.id = rowId(p.id);
    const h = el("div", "rh"), av = avatar(p); av.classList.add("av");
    const who = el("div", "who"), l1 = el("div");
    l1.append(el("span", "rid", p.id)); if (p.name) l1.append(el("span", "rname", p.name));
    l1.append(el("span", "rcount", filter === "all" ? `그림 ${p.items.length}개` : `${items.length}개 (이 줄 전체 ${p.items.length}개)`));
    who.append(l1);
    const desc = p.desc || (SPECIAL_TEXT[p.id] || ["", ""])[1]; if (desc) who.append(el("div", "rdesc", desc));
    if (p.id === "MULTI") { const done = p.items.filter(it => incOf(ep.tag, it.crop)).length; who.append(el("div", "rdesc", `포함 인물 확인 ${done}/${p.items.length}`)); }
    const acts = el("div", "acts"), g = el("div", "grid");
    if (canFold) {
      const fb = el("button", null, r.classList.contains("folded") ? "펼치기" : "접기");
      fb.onclick = () => { const f = r.classList.toggle("folded"); f ? unfolded.delete(p.id) : unfolded.add(p.id); fb.textContent = f ? "펼치기" : "접기"; };
      acts.append(fb);
    }
    {
      const ab = el("button", "nofold", "이 줄 전체 선택");
      ab.onclick = () => { const crops = items.map(([it]) => it.crop), allOn = crops.every(x => sel.has(x)); crops.forEach(x => allOn ? sel.delete(x) : sel.add(x)); syncSel(r); bar(); };
      acts.append(ab);
    }
    let rep = null;
    const showRep = () => { rep = el("div", "rep"); const im = el("img"); im.src = p.rep; im.alt = p.id + "가 처음 나온 장면"; rep.append(im); r.insertBefore(rep, g); };
    if (p.rep) {
      const rb = el("button", "nofold", `처음 나온 장면 보기 (p${String(p.rep_piece).padStart(3, "0")})`);
      rb.onclick = () => { if (rep) { rep.remove(); rep = null; repOpen.delete(p.id); } else { showRep(); repOpen.add(p.id); } };
      acts.append(rb);
    }
    {
      const sb = el("label", "seenbox"), cb = el("input"); cb.type = "checkbox"; cb.id = "seen-" + p.id; cb.checked = seen;
      cb.onchange = () => { const s = st.seen[ep.tag] || (st.seen[ep.tag] = {}); if (cb.checked) s[p.id] = true; else delete s[p.id]; unfolded.delete(p.id); scheduleSave(); render(); renderPeople(); };
      sb.append(cb, document.createTextNode("이 줄 확인함")); acts.append(sb);
    }
    h.append(av, who, acts); r.append(h);
    items.forEach(([it, f]) => {
      const box = el("div", "it" + (f.note ? " note" : "") + (f.chg ? " chg" : "") + (f.diff ? " diff" : "") + (sel.has(it.crop) ? " sel" : ""));
      box.tabIndex = 0; box.dataset.crop = it.crop; box.title = it.note || "";
      box.setAttribute("role", "button"); box.setAttribute("aria-pressed", sel.has(it.crop));
      const im = el("img"); im.src = it.img; im.alt = `${p.id} ${it.crop}`; im.loading = "lazy";
      box.append(im, el("div", "n", it.crop));
      if (f.chg) box.append(el("span", "to", "→ " + c[it.crop]));
      if (f.mine === "MULTI") {
        const mine = incOf(ep.tag, it.crop), dr = INC[cur][it.crop];
        if (mine) box.append(el("div", "inc", "포함: " + mine.join("+")));
        else if (dr && dr.length) box.append(el("div", "inc draft", "초벌 포함: " + dr.join("+")));
        else box.append(el("div", "inc missing", "포함 인물 미입력"));
      }
      if (f.diff) box.append(el("div", "cmp", "다른 답: " + f.oth.join(", ")));
      if (it.note) box.append(el("div", "cap", it.note));
      const toggle = () => { sel.has(it.crop) ? sel.delete(it.crop) : sel.add(it.crop); syncSel(box.parentNode); bar(); };
      box.onclick = toggle; box.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
      g.append(box);
    });
    r.append(g); if (p.rep && repOpen.has(p.id)) showRep(); v.append(r);
  });
  if (!rowsShown) {
    const e = el("p", "empty", "이 조건에 맞는 그림이 없습니다. "), b = el("button", null, "전체 보기");
    b.onclick = () => { filter = "all"; render(); }; e.append(b); v.append(e); return;
  }
  if (filter !== "all") return;
  const fin = el("div", "finish"), lab = el("label"), cb = el("input"); cb.type = "checkbox"; cb.id = "done-" + ep.tag; cb.checked = !!st.done[ep.tag];
  cb.onchange = () => { st.done[ep.tag] = cb.checked; scheduleSave(); render(); renderPeople(); };
  lab.append(cb, document.createTextNode("이 회차 다 봤음")); fin.append(lab, el("span", "rdesc", `줄 ${nSeen(ep)}/${ep.people.length} 확인`));
  const order = DATA.map((_, k) => (cur + 1 + k) % DATA.length), nx = order.find(k => k !== cur && !st.done[DATA[k].tag]);
  if (nx != null) { const nb = el("button", null, "다음 회차: " + DATA[nx].title); nb.onclick = () => go(nx); fin.append(nb); }
  else if (DATA.every(e => st.done[e.tag])) fin.append(el("span", "rdesc", "네 회차를 모두 봤습니다. 위의 「검수 결과 제출」을 누르세요."));
  v.append(fin);
}
function render() { tabs(); toolbar(); index(); list(); bar(); }

function pickOptions(ep) {
  return ep.people.filter(p => !SPECIAL.includes(p.id)).map(p => ({v: p.id, label: p.id, text: p.name || p.desc, p}))
    .concat(Object.entries(st.newIds[ep.tag] || {}).map(([v, memo]) => ({v, label: v, text: "새 인물 · " + memo, mark: "N"})))
    .concat(["__new__", "UNSURE", "MULTI", "NOT_PERSON"].map(v => ({v, label: SPECIAL_TEXT[v][0], text: SPECIAL_TEXT[v][1], mark: SPECIAL_MARK[v]})));
}
function bar() {
  const ep = DATA[cur];
  $("bar").hidden = sel.size === 0;
  if (!sel.size) return;
  $("nsel").textContent = `그림 ${sel.size}개 선택`;
  let note = "";
  if (sel.size === 1) { const cr = [...sel][0]; ep.people.forEach(p => p.items.forEach(it => { if (it.crop === cr) note = it.note; })); }
  $("selnote").textContent = note ? "AI 메모: " + note : "맞는 인물을 고르고 적용을 누르세요.";
  const opts = pickOptions(ep); if (!opts.some(o => o.v === target)) target = "";
  const pk = $("picker"), keepX = pk.scrollLeft, keepY = pk.scrollTop; pk.innerHTML = "";
  opts.forEach(o => {
    const b = el("button", "pk" + (o.v === target ? " on" : "")); b.type = "button"; b.setAttribute("role", "option"); b.setAttribute("aria-selected", o.v === target);
    const t = el("span", "t"); t.append(el("b", null, o.label), el("span", null, o.text));
    b.append(o.p ? avatar(o.p) : el("span", "ph", o.mark), t); b.title = `${o.label} ${o.text}`;
    b.onclick = () => { target = o.v; bar(); if (target === "__new__") $("memo").focus(); };
    pk.append(b);
  });
  pk.scrollLeft = keepX; pk.scrollTop = keepY;
  $("memoBox").hidden = target !== "__new__";
  multiBox();
  const ap = $("apply"); ap.disabled = !target;
  ap.textContent = target ? `${sel.size}개 → ${target === "__new__" ? "새 인물" : target} 적용` : "인물을 고르세요";
}
function multiBox() {
  const ep = DATA[cur], on = target === "MULTI";
  $("multiBox").hidden = !on; if (!on) return;
  $("multiHint").className = ""; $("multiHint").textContent = MULTI_HINT;
  const ids = ep.people.map(p => p.id).filter(i => !SPECIAL.includes(i)).concat(Object.keys(st.newIds[ep.tag] || {}));
  const now = [...sel].map(cr => (incOf(ep.tag, cr) || INC[cur][cr] || []).join("+"));
  const pre = now.length && now.every(x => x === now[0]) ? new Set(now[0].split("+").filter(Boolean)) : new Set();
  const box = $("multiList"); box.innerHTML = "";
  ids.forEach(i => {
    const p = ep.people.find(x => x.id === i), lab = el("label"), cb = el("input");
    cb.type = "checkbox"; cb.value = i; cb.id = "mb-" + i; cb.checked = pre.has(i);
    const short = p ? (p.name || (p.desc || "").slice(0, 14)) : ((st.newIds[ep.tag] || {})[i] || "새 인물").slice(0, 14);
    lab.htmlFor = cb.id; lab.append(cb, document.createTextNode(` ${i} ${short}`)); box.append(lab);
  });
}
$("apply").onclick = () => {
  const ep = DATA[cur], c = chg(ep.tag); let to = target;
  if (!to || !sel.size) return;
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
  sel.clear(); target = ""; scheduleSave(); render(); renderPeople();
};
$("undo").onclick = () => { const c = chg(DATA[cur].tag), m = mul(DATA[cur].tag); sel.forEach(cr => { delete c[cr]; delete m[cr]; }); sel.clear(); target = ""; scheduleSave(); render(); renderPeople(); };
const clearSel = () => { sel.clear(); target = ""; syncSel(); bar(); };
$("clear").onclick = clearSel;
document.addEventListener("keydown", e => { if (e.key === "Escape" && sel.size && e.target.tagName !== "INPUT") clearSel(); });
$("sizeM").onclick = () => { prefs.size = "m"; savePrefs(); toolbar(); $("view").dataset.size = "m"; };
$("sizeL").onclick = () => { prefs.size = "l"; savePrefs(); toolbar(); $("view").dataset.size = "l"; };
$("fold").onchange = () => { prefs.fold = $("fold").checked; savePrefs(); unfolded.clear(); list(); };
$("help").open = !!prefs.help;
$("help").addEventListener("toggle", () => { prefs.help = $("help").open; savePrefs(); });
const root = document.documentElement;
if (window.ResizeObserver) {       // 머리와 아래 막대의 높이를 재서 목차 위치와 본문 아래 여백에 쓴다
  new ResizeObserver(() => root.style.setProperty("--hh", $("head").offsetHeight + "px")).observe($("head"));
  new ResizeObserver(() => root.style.setProperty("--bh", $("bar").offsetHeight + "px")).observe($("bar"));
}

async function renderPeople() {
  const ids = Object.keys(progress), box = $("people");
  if (!ids.length) { $("teamSum").textContent = "아직 아무도 시작하지 않았습니다"; box.innerHTML = '<p class="empty">첫 그림을 고치면 여기에 이름이 나옵니다.</p>'; return; }
  $("teamSum").textContent = `${ids.length}명 시작 · ${ids.filter(id => reviews[id]).length}명 제출`;
  let names = {}; try { names = user ? await user.profiles(ids) : {}; } catch (e) {}
  const t = el("table"), hr = el("tr"); ["검수자"].concat(DATA.map(ep => ep.title), ["제출"]).forEach(x => hr.append(el("th", null, x))); t.append(hr);
  ids.sort().forEach(id => {
    const p = progress[id], tr = el("tr");
    tr.append(el("td", null, ((names[id] && names[id].name) || "팀원") + (id === uid ? " (나)" : "")));
    DATA.forEach(ep => {
      const seen = (p.seen || {})[ep.tag];
      tr.append(el("td", null, `${(p.changed || {})[ep.tag] || 0}개 고침${seen != null ? ` · 줄 ${seen}/${ep.people.length}` : ""}${(p.done || {})[ep.tag] ? " · 다 봄" : ""}`));
    });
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

try { const s = JSON.parse(localStorage.getItem(LS) || "null"); if (s && s.st) { st = Object.assign({changes:{}, newIds:{}, done:{}, multi:{}, seen:{}}, s.st); $("who").value = s.who || ""; localAt = s.updatedAt || 0; } } catch (e) {}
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
      const snap = await db.doc(`data/users/${uid}/review`).get();
      const d = snap.exists ? snap.data() : null;
      if (d && (d.updatedAt || 0) >= localAt) st = {changes: d.changes || {}, newIds: d.newIds || {}, done: d.done || {}, multi: d.multi || {}, seen: d.seen || {}};
      else pushLocal = localAt > 0;       // 이 기기에만 있던 기록을 저장소로 올린다
    } catch (e) {}
  }
  clearTimeout(timer);
  $("submit").disabled = !canWrite;
  if (canWrite) { status("기록은 자동 저장됩니다."); $("exportHint").textContent = "이 계정은 기록이 자동으로 저장되므로 보낼 필요가 없습니다. 저장이 안 될 때만 쓰세요."; }
  else localMode();
  db.collection("progress").onSnapshot(s => { progress = {}; s.docs.forEach(d => progress[d.id] = d.data()); renderPeople(); }, () => {});
  db.collection("reviews").onSnapshot(s => {
    reviews = {}; s.docs.forEach(d => reviews[d.id] = d.data());
    if (uid && reviews[uid]) mySubmittedAt = reviews[uid].submittedAt || mySubmittedAt;
    render(); renderPeople();
  }, () => {});
  updateExport(); render();
  if (pushLocal && canWrite) scheduleSave();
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
