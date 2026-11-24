# 손 라벨 시험셋의 사람 확인 페이지(claude.ai 아티팩트용)를 만든다. 정답, 에이전트 A·B의 답, 회차는 넣지 않는다.
# 쓰는 법: python make_hand_review.py <review_plan.json> <가린 이름 그림 폴더> <만들 폴더(레포 밖)>
#   review_plan.json의 목록(기본 review_v2, 넷째 인자로 바꿈. 가린 이름 h001… 목록)만 넣는다. 그림은 HTML 밖 img/{가린 이름}.jpg로 둔다.
# 저장: checks/<id> {ans: {가린 이름: L|R|both|unknown|none}, memo}, progress/<id> {done}. 저장소에 못 쓰는 계정은
#   localStorage에 남기고 「답 보내기」로 JSON을 복사해 보낸다(좌우 정답 확인 페이지와 같은 방식).
import json
import os
import shutil
import sys

PAGE = r"""<title>손 라벨 확인</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* 레이아웃: 위에 고정된 머리(진행, 걸러 보기) · 그림 카드가 칸으로 늘어섬 · 카드마다 답 버튼 5개 */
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
.grow{flex:1}
.meter{display:flex;align-items:center;gap:8px;font-size:13px;font-variant-numeric:tabular-nums}
.track{width:120px;height:6px;border-radius:3px;background:var(--line);overflow:hidden}
.fill{display:block;height:100%;background:var(--accent)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--sub)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{padding:4px 10px;border-radius:999px;font-size:13px;background:var(--card);font-variant-numeric:tabular-nums}
.chip.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
main{padding-block:12px 60px}
details.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;margin:0 0 12px;max-width:900px}
details.box summary{cursor:pointer;font-weight:600}
details.box summary small{font-weight:400;color:var(--sub);margin-left:8px}
.help ul{margin:8px 0;padding-left:20px;display:grid;gap:4px;max-width:72ch}
.help p{margin:0 0 4px;color:var(--sub);font-size:13px;max-width:72ch}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;display:grid;gap:8px;align-content:start;min-width:0}
.card.done{border-color:var(--accent)}
.cid{font-family:var(--f-mono);font-size:12px;color:var(--sub)}
.pic{background:var(--bg);border-radius:8px;padding:4px;text-align:center}
.pic img{display:block;margin:0 auto;max-width:100%;max-height:420px;cursor:zoom-in}
.pic.big img{max-height:none;cursor:zoom-out}
.q{font-weight:600}
.ans{display:flex;flex-wrap:wrap;gap:6px}
.ans button{flex:1 1 auto;padding:7px 8px}
.ans button.on{background:var(--accent);color:var(--onaccent);border-color:var(--accent);font-weight:600}
.ans button.on.hm{background:var(--warn);border-color:var(--warn)}
.ans button.on.no{background:var(--bad);border-color:var(--bad)}
.ex{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);width:100%;min-width:0}
.exrow{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.exrow .ex{flex:1 1 180px;width:auto}
textarea.ex{font-family:var(--f-mono);font-size:12px;resize:vertical}
.empty{color:var(--sub);padding:16px 0}
@media (prefers-reduced-motion: reduce){*{transition:none!important}}
</style>
<header class="wrap"><div class="top">
<h1>손 라벨 확인</h1>
<span class="me" id="me">불러오는 중…</span>
<span class="status" id="status"></span>
<span class="grow"></span>
<span class="meter"><span id="meterText"></span><span class="track"><span class="fill" id="meterFill"></span></span></span>
</div><div class="chips" id="chips" role="group" aria-label="걸러 보기"></div></header>
<main class="wrap">
<details class="box help" id="help" open><summary>확인 방법</summary>
<ul>
<li>그림마다 <b>손에 물건을 쥐고 있는 인물</b>을 보고, 그 물건을 쥔 손이 <b>그 인물 자신의</b> 왼손인지 오른손인지 고릅니다. 그림의 왼쪽·오른쪽이 아닙니다.</li>
<li><b>양손</b>: 같은 물건을 두 손으로 쥐고 있습니다.</li>
<li><b>알 수 없음</b>: 손이 보이지만 왼손인지 오른손인지 이 그림만으로는 정할 수 없습니다.</li>
<li><b>쥔 사람 없음</b>: 물건을 쥔 인물이 없거나, 쥔 손이 그림에 없습니다.</li>
<li>그림을 누르면 크게 보입니다. 앞뒤 장면을 떠올려 채우지 말고, 이 그림에 보이는 것만으로 답해 주세요.</li>
</ul>
<p>답은 자동으로 저장됩니다. 저장소에 쓸 수 없는 계정이면 이 기기에만 남으니, 다 본 뒤 아래 「답 보내기」로 보내 주세요.</p>
</details>
<details class="box" id="export"><summary>답 보내기<small id="exportSum"></small></summary>
<div class="exrow"><input type="text" class="ex" id="who" placeholder="이름" aria-label="이름"><button type="button" id="copy">답 복사</button></div>
<textarea class="ex" id="exportText" rows="3" readonly aria-label="보낼 답"></textarea>
<p class="status" id="copyMsg"></p></details>
<div class="grid" id="view"></div>
</main>
<script>
const CUTS = __DATA__;
const ANS = [["L", "왼손", ""], ["R", "오른손", ""], ["both", "양손", ""], ["unknown", "알 수 없음", "hm"], ["none", "쥔 사람 없음", "no"]];
const LS = "handreview-answers";
let st = {ans: {}, memo: {}}, filter = "todo", uid = null, db = null, user = null, canWrite = false, saveTimer = null, saving = false, dirty = false;
const $ = id => document.getElementById(id);
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e; };
const nDone = () => CUTS.filter(c => st.ans[c]).length;
function status(t) { $("status").textContent = t; }
function updateExport() { $("exportText").value = JSON.stringify({v: 1, who: $("who").value.trim(), n: nDone(), ans: st.ans, memo: st.memo}); $("exportSum").textContent = `답 ${nDone()}/${CUTS.length}`; }
function saveLocal() { try { localStorage.setItem(LS, JSON.stringify({st, who: $("who").value})); } catch (e) {} updateExport(); }
function scheduleSave() { saveLocal(); if (!canWrite) { status("답은 이 기기에만 저장됩니다. 다 보면 「답 보내기」로 보내 주세요."); return; } dirty = true; status("저장 대기…"); clearTimeout(saveTimer); saveTimer = setTimeout(flush, 800); }
async function flush() {
  if (!db || !uid || !canWrite || saving || !dirty) return; saving = true; dirty = false;
  try { await db.doc(`checks/${uid}`).set({ans: st.ans, memo: st.memo, updatedAt: Date.now()}); await db.doc(`progress/${uid}`).set({done: nDone(), updatedAt: Date.now()}); const back = await db.doc(`checks/${uid}`).get(); const nb = back.exists ? Object.keys(back.data().ans || {}).length : 0; status(nb >= nDone() ? (dirty ? "저장 대기…" : `저장됨 (${nb}장)`) : `저장 확인 실패: 서버 ${nb}장`); }
  catch (e) { dirty = true; status("저장 실패: " + (e && e.message || e)); setTimeout(flush, 5000); }
  saving = false; if (dirty) scheduleSave();
}
function head() {
  const d = nDone(); $("meterText").textContent = `${d}/${CUTS.length}`; $("meterFill").style.width = Math.round(d / CUTS.length * 100) + "%";
  const c = $("chips"); c.innerHTML = "";
  [["todo", "아직 안 본 그림", CUTS.length - d], ["all", "전체", CUTS.length], ["done", "답한 그림", d]].forEach(([k, name, n]) => {
    const b = el("button", "chip" + (filter === k ? " on" : ""), `${name} ${n}`); b.type = "button"; b.setAttribute("aria-pressed", filter === k);
    b.onclick = () => { filter = k; render(); }; c.append(b);
  });
}
function render() {
  head(); const v = $("view"); v.innerHTML = "";
  const list = CUTS.filter(c => filter === "all" || (filter === "todo" ? !st.ans[c] : !!st.ans[c]));
  if (!list.length) { v.append(el("p", "empty", filter === "todo" ? "모든 그림에 답했습니다. 「답 보내기」를 확인해 주세요." : "해당하는 그림이 없습니다.")); return; }
  list.forEach(c => {
    const card = el("section", "card" + (st.ans[c] ? " done" : "")); card.append(el("div", "cid", c));
    const pic = el("div", "pic"), im = el("img"); im.src = `img/${c}.jpg`; im.alt = `확인할 그림 ${c}`; im.loading = "lazy"; im.onclick = () => pic.classList.toggle("big"); pic.append(im);
    const ans = el("div", "ans"); ans.setAttribute("role", "group"); ans.setAttribute("aria-label", `${c} 답`);
    const memo = el("input", "ex"); memo.type = "text"; memo.id = "memo-" + c; memo.placeholder = "메모 (선택)"; memo.value = st.memo[c] || ""; memo.setAttribute("aria-label", `${c} 메모`);
    const sync = () => [...ans.children].forEach(b => { const on = st.ans[c] === b.dataset.v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    ANS.forEach(([val, name, cls]) => { const b = el("button", cls, name); b.type = "button"; b.dataset.v = val;
      b.onclick = () => { st.ans[c] = val; sync(); card.classList.toggle("done", !!st.ans[c]); scheduleSave(); head(); }; ans.append(b); });
    memo.oninput = () => { const t = memo.value.trim(); if (t) st.memo[c] = t; else delete st.memo[c]; scheduleSave(); };
    card.append(pic, el("div", "q", "물건을 쥔 손은?"), ans, memo); sync(); v.append(card);
  });
}
try { const s = JSON.parse(localStorage.getItem(LS) || "null"); if (s && s.st) { st = {ans: s.st.ans || {}, memo: s.st.memo || {}}; $("who").value = s.who || ""; } } catch (e) {}
$("who").oninput = saveLocal;
$("copy").onclick = () => { updateExport(); const t = $("exportText"), m = $("copyMsg"); const manual = () => { t.focus(); t.select(); m.textContent = "자동 복사가 막혔습니다. 선택된 글을 직접 복사해 주세요."; };
  try { navigator.clipboard.writeText(t.value).then(() => { m.textContent = "복사했습니다. 담당자에게 메신저로 보내 주세요."; }, manual); } catch (e) { manual(); } };
updateExport(); render();
(async () => {
  const local = () => { status("답은 이 기기에만 저장됩니다. 다 보면 「답 보내기」로 보내 주세요."); $("export").open = true; };
  const timer = setTimeout(local, 10000); const claude = window.claude;
  [db, user] = await Promise.all([claude?.use?.("db") ?? null, claude?.use?.("user") ?? null]);
  if (!db || !user) { clearTimeout(timer); $("me").textContent = "저장소에 연결되지 않은 계정"; local(); return; }
  uid = await user.id(); canWrite = !!uid && (await user.can("data.write")) !== false;
  try { const me = await user.me(); $("me").textContent = (me.name || "나") + (canWrite ? "" : " · 저장소에 쓸 수 없는 계정"); if (!$("who").value && me.name) $("who").value = me.name; } catch (e) {}
  let push = false;
  if (uid) { try { const s = await db.doc(`checks/${uid}`).get(), d = s.exists ? s.data() : null;
    if (d && Object.keys(d.ans || {}).length >= Object.keys(st.ans).length) st = {ans: {...(d.ans || {})}, memo: {...(d.memo || {})}}; else push = Object.keys(st.ans).length > 0; } catch (e) {} }
  clearTimeout(timer); if (canWrite) status("답은 자동 저장됩니다."); else local();
  updateExport(); render(); if (push && canWrite) scheduleSave();
})();
</script>
"""


def main(plan_path, img_dir, out, key="review_v2"):
    cuts = json.load(open(plan_path))[key]
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    for c in cuts:
        shutil.copyfile(os.path.join(img_dir, c + ".jpg"), os.path.join(out, "img", c + ".jpg"))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", json.dumps(cuts)))
    json.dump([{"path": f"img/{c}.jpg"} for c in cuts], open(os.path.join(out, "files.json"), "w"))
    print("그림", len(cuts), "→", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
