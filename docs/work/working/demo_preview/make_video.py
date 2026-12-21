"""demo.html의 전체 자동 재생을 한 장씩 찍어 mp4(H.264)로 묶는다. 화면 녹화 없이 같은 영상을 다시 만들 수 있다.
쓰는 법: python make_video.py [--fps 30] [--out demo.mp4] [--start 0 --end 60] [--frames <폴더>]
         python make_video.py --sound-only                        (그림은 그대로 두고 소리만 다시 붙인다. --frames에 찍어 둔 그림이 있어야 한다)
         python make_video.py --at 1 2.5 9 --sheet <그림.png>     (확인용: 그 순간들의 정지 화면을 한 장에 모은다)
- 페이지를 headless Chrome에 한 번만 열고 autoRender(초)를 부른 뒤 찍는다. demo.html?t=초 와 같은 화면이다.
- 소리는 make_sound.py가 코드로 만들어 붙인다. 처음부터 끝까지 뽑을 때만 붙고 --start/--end로 일부만 뽑으면 소리가 없다.
- 실제 컷이 들어가므로 만들어진 영상은 git에 넣지 않는다.
- 틀(demo_template.html)의 AUTO.end가 영상 길이다.
"""
import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from websockets.sync.client import connect

import make_sound

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H = 1280, 720


class Page:
    """headless Chrome 하나와 demo.html 한 장."""
    def __init__(self, chrome, url):
        self.dir = tempfile.mkdtemp(prefix="demo_chrome_")
        self.p = subprocess.Popen([chrome, "--headless=new", "--hide-scrollbars", f"--window-size={W},{H}", "--remote-debugging-port=0",
                                   "--no-first-run", f"--user-data-dir={self.dir}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        f = Path(self.dir) / "DevToolsActivePort"
        for _ in range(200):
            if f.exists() and len(f.read_text().splitlines()) >= 2:
                break
            time.sleep(.05)
        port = f.read_text().splitlines()[0]
        tab = next(x for x in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if x["type"] == "page")
        self.ws, self.n, self.errors = connect(tab["webSocketDebuggerUrl"], max_size=None), 0, []
        self.call("Runtime.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
        self.call("Page.navigate", url=url)
        for _ in range(200):
            if self.js("document.readyState === 'complete' && typeof autoRender === 'function' && !!document.querySelector('#s-fn').innerHTML"):
                break
            time.sleep(.05)
        else:
            raise RuntimeError(f"페이지가 열리지 않았습니다: {self.errors}")
        # 처음 보이는 장면에서 그림이 비지 않게 모든 그림을 미리 푼다
        self.js("Promise.all([...document.images].map(i => i.decode().catch(() => 0))).then(() => 1)")

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv(timeout=40))
            if m.get("method") == "Runtime.exceptionThrown":
                self.errors.append(m["params"]["exceptionDetails"].get("exception", {}).get("description", "?"))
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError((method, m["error"]))
                return m["result"]

    def js(self, code):
        r = self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"]["exception"].get("description"))
        return r["result"].get("value")

    def shot(self, t):
        self.js(f"autoRender({t:.5f}); Promise.all([...document.images].filter(i => !i.complete).map(i => i.decode().catch(() => 0)))"
                ".then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1)))))")
        return base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])

    def close(self):
        self.ws.close()
        self.p.terminate()
        self.p.wait(10)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--out", type=Path, default=HERE / "demo.mp4")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--frames", type=Path, help="찍은 그림을 둘 폴더(기본: 임시 폴더). 이미 있는 그림도 다시 찍는다")
    ap.add_argument("--sound-only", action="store_true")
    ap.add_argument("--at", type=float, nargs="+")
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args()
    url = (HERE / "demo.html").resolve().as_uri() + "?t=0"
    dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if a.at:
        pg = Page(a.chrome, url)
        ims = [cv2.resize(dec(pg.shot(t)), (960, 540), interpolation=cv2.INTER_AREA) for t in a.at]
        print("오류:", pg.errors)
        pg.close()
        rows = [np.hstack([cv2.copyMakeBorder(x, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in (ims[i:i + 2] + [np.zeros_like(ims[0])])[:2]]) for i in range(0, len(ims), 2)]
        cv2.imencode(".png", np.vstack(rows))[1].tofile(str(a.sheet))
        return
    frames = a.frames or Path(tempfile.mkdtemp(prefix="demo_frames_"))
    frames.mkdir(parents=True, exist_ok=True)

    def work(k):
        pg = Page(a.chrome, url)
        end = a.end or pg.js("AUTO.end")
        n0, n1 = round(a.start * a.fps), round(end * a.fps)
        for i in [] if a.sound_only else list(range(n0, n1))[k::a.jobs]:
            (frames / f"f{i:05d}.png").write_bytes(pg.shot(i / a.fps))
        err, snd = pg.errors, pg.js("[SOUNDS, AUTO]")
        pg.close()
        assert not err, err
        return n0, n1, snd

    with ThreadPoolExecutor(a.jobs) as ex:
        n0, n1, (sounds, auto) = list(ex.map(work, range(a.jobs)))[0]
    whole = n0 == 0 and n1 == round(auto["end"] * a.fps)
    silent = Path(tempfile.mkdtemp(prefix="demo_mp4_")) / "silent.mp4" if whole else a.out
    vw = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"avc1"), a.fps, (W, H))
    assert vw.isOpened(), "H.264로 쓸 수 없습니다"
    for i in range(n0, n1):
        im = cv2.imread(str(frames / f"f{i:05d}.png"))
        assert im is not None and im.shape[:2] == (H, W), (i, None if im is None else im.shape)
        vw.write(im)
    vw.release()
    if whole:
        make_sound.build(sounds, auto, auto["end"], silent.with_suffix(".wav"))
        make_sound.mux(silent, silent.with_suffix(".wav"), a.out)
    print(a.out.name, round(a.out.stat().st_size / 1e6, 2), "MB ·", n1 - n0, "장 ·", round((n1 - n0) / a.fps, 1), "초 · 그림 폴더", frames)


if __name__ == "__main__":
    main()
