"""영상에 붙일 소리를 코드로 만든다(내려받은 음원을 쓰지 않으므로 저작권 문제가 없다). make_video.py가 부른다.
- 효과음의 시각과 종류는 demo_template.html의 SOUNDS, 장면 시각은 AUTO에서 온다.
- 소리가 없어도 내용이 전해져야 한다. 소리에만 있는 정보를 넣지 않는다.
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 48000
rng = np.random.default_rng(11)
T = lambda d: np.arange(int(d * SR)) / SR
env = lambda t, a, k: np.minimum(t / a, 1) * np.exp(-t * k)


def band(x, lo, hi):
    """주파수 lo~hi만 남긴다(가장자리는 부드럽게)."""
    f = np.fft.rfftfreq(len(x), 1 / SR) + 1e-9
    return np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (lo / f) ** 4) / np.sqrt(1 + (f / hi) ** 4), len(x))


def sweep(f0, f1, t, k):
    f = f1 + (f0 - f1) * np.exp(-t * k)
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def noise_sweep(d, f0, f1, shape):
    """소리 높이가 f0에서 f1로 옮겨 가는 바람 소리."""
    t = T(d)
    n, out = rng.standard_normal(len(t)), np.zeros(len(t))
    cs = np.geomspace(min(f0, f1), max(f0, f1), 7)
    pos = np.log(f0 * (f1 / f0) ** (t / d))
    for c in cs:
        out += band(n, c * .75, c * 1.35) * np.exp(-((pos - np.log(c)) / .32) ** 2)
    return out / np.abs(out).max() * shape(t / d)


def fx(kind):
    """효과음 하나: (소리, 시작을 앞당길 초, 좌우로 흐르는지)"""
    bell = lambda f, d, k: sum(a * np.sin(2 * np.pi * f * m * T(d)) * np.exp(-T(d) * k * m ** .7) for m, a in ((1, 1), (2.01, .4), (3.02, .18)))
    if kind == "whoosh":
        return noise_sweep(.42, 500, 2600, lambda x: np.sin(np.pi * x) ** 2) * .5, .21, True
    if kind == "swish":
        return noise_sweep(.34, 900, 3600, lambda x: np.sin(np.pi * x) ** 2) * .4, .12, False
    if kind == "tick":
        t = T(.16)
        return (np.sin(2 * np.pi * 1250 * t) + .5 * np.sin(2 * np.pi * 2500 * t)) * env(t, .001, 42) * .45, 0, False
    if kind == "blip":
        t = T(.09)
        return np.sin(2 * np.pi * 760 * t) * env(t, .002, 48) * .35, 0, False
    if kind == "pop":
        t = T(.2)
        return sweep(340, 780, t, 45) * env(t, .003, 24) * .45, 0, False
    if kind == "low":
        t = T(1.6)
        return sweep(95, 55, t, 6) * env(t, .02, 2.6) * .7, 0, False
    if kind in ("hit", "boom", "stamp"):
        d, f0, f1, k, body = {"hit": (1.3, 170, 48, 4.2, .9), "boom": (2.4, 200, 40, 2.1, 1.05), "stamp": (.6, 230, 70, 8.5, .75)}[kind]
        t = T(d)
        crack = band(rng.standard_normal(len(t)), 700, 5200) * env(t, .0008, 34) * .5
        return np.tanh(1.7 * (sweep(f0, f1, t, 26) * env(t, .002, k) + crack)) * body, 0, False
    if kind == "scan":
        t = T(2.8)
        g = (np.sin(2 * np.pi * 11 * t) > .55) * 1.0
        return sweep(700, 1500, t, .55) * band(g, 1, 300) * np.minimum(t / .2, 1) * np.minimum((2.8 - t) / .3, 1) * .12, 0, False
    if kind == "links":
        out = np.zeros(int(2.5 * SR))
        for i in range(22):
            b = bell([660, 784, 880, 1047, 1319][i % 5], .25, 16) * .16
            s = int(i * 2.15 / 22 * SR)
            out[s:s + len(b)] += b
        return out, 0, False
    if kind == "rise":
        t = T(1.85)
        tick = (np.sin(2 * np.pi * np.cumsum(6 + 16 * t / 1.85) / SR) > .7) * np.sin(2 * np.pi * 1400 * t)
        return noise_sweep(1.85, 300, 3800, lambda x: x ** 1.6) * .42 + band(tick, 200, 4000) * .1 * (t > .9), 0, False
    if kind == "riser":
        t = T(1.4)
        tone = np.sin(2 * np.pi * np.cumsum(110 * 2 ** (2 * (t / 1.4) ** 1.5)) / SR)
        return (noise_sweep(1.4, 250, 5200, lambda x: x ** 2.2) * .55 + tone * (t / 1.4) ** 2 * .22) * np.minimum((1.4 - t) / .03, 1), 0, False
    if kind == "swell":
        t = T(2.2)
        return noise_sweep(2.2, 400, 2200, lambda x: np.sin(np.pi * x) ** 2) * .25, 0, False
    if kind == "chime":
        n = [bell(f, 3.4, 1.5) for f in (523.25, 659.25, 783.99, 1046.5)]
        out = np.zeros(int(3.9 * SR))
        for i, b in enumerate(n):
            s = int(i * .09 * SR)
            out[s:s + len(b)] += b * .17
        return out, 0, False
    raise KeyError(kind)


def music(A, end):
    """배경음: 25초까지는 낮고 어두운 단조, 짝을 짓는 장면부터 밝은 장조. 배낭 직전에는 거의 멈춘다."""
    n = int(end * SR)
    L, R = np.zeros(n + SR * 4), np.zeros(n + SR * 4)
    m = lambda k: 440 * 2 ** ((k - 69) / 12)
    dark = [(45, (57, 60, 64)), (41, (57, 60, 65)), (38, (57, 62, 65)), (40, (56, 59, 64))]
    light = [(48, (60, 64, 67)), (43, (59, 62, 67)), (45, (60, 64, 69)), (41, (60, 65, 69))]
    end_ch = [(41, (60, 65, 69)), (43, (59, 62, 67)), (48, (60, 64, 67)), (48, (60, 64, 67))]
    bar = 2.5
    for i in range(int(end / bar)):
        s = i * bar
        b, ch = dark[i % 4] if s < A["ep"] or A["goal"] <= s + .01 < A["fin"] else end_ch[int((s - A["fin"]) / bar) % 4] if s >= A["fin"] else light[i % 4]
        t = T(bar + 1.2)
        e = np.minimum(t / .5, 1) * np.minimum((bar + 1.2 - t) / 1.2, 1)
        at = int(s * SR)
        for j, k in enumerate(ch):
            for det, (gl, gr) in ((-.0018, (1, .45)), (.0018, (.45, 1))):
                f = m(k) * (1 + det)
                x = sum(np.sin(2 * np.pi * f * h * t + j + h) * a for h, a in ((1, 1), (2, .35), (3, .14), (4, .05))) * e * .05
                L[at:at + len(x)] += x * gl
                R[at:at + len(x)] += x * gr
        for q in range(4):      # 낮은 박자
            t = T(.6)
            x = (np.sin(2 * np.pi * m(b - 12) * t) + .4 * np.sin(2 * np.pi * m(b) * t)) * env(t, .012, 5.5) * (.17 if q % 2 == 0 else .1)
            p = at + int(q * bar / 4 * SR)
            L[p:p + len(x)] += x
            R[p:p + len(x)] += x
        if s >= A["ep"] and not A["goal"] <= s + .01 < A["fin"]:     # 밝은 구간에는 가벼운 분산 화음
            for q in range(8):
                t = T(.7)
                x = (np.sin(2 * np.pi * m(ch[q % 3] + 12) * t) + .25 * np.sin(2 * np.pi * m(ch[q % 3] + 24) * t)) * env(t, .004, 7) * .05
                p = at + int(q * bar / 8 * SR)
                L[p:p + len(x)] += x * (.9 if q % 2 else .5)
                R[p:p + len(x)] += x * (.5 if q % 2 else .9)
    x = np.stack([L[:n], R[:n]])
    t = np.arange(n) / SR
    g = np.interp(t, [0, 1.2, A["ans"] - 1.5, A["ans"] - .2, A["ans"] + .05, A["ans"] + 1.2, end - 2.2, end], [0, 1, 1, .02, .25, 1, 1, 0])
    return x * g


def reverb(x, d=1.3, wet=.16):
    t = T(d)
    n = x.shape[1]
    N = 1 << int(np.ceil(np.log2(n + len(t))))
    out = []
    for c in x:
        ir = band(rng.standard_normal(len(t)) * np.exp(-t * 4.6), 180, 5200)
        ir /= np.sqrt((ir ** 2).sum())
        out.append(c + wet * np.fft.irfft(np.fft.rfft(c, N) * np.fft.rfft(ir, N), N)[:n])
    return np.stack(out)


def build(sounds, A, end, wav):
    n = int(end * SR)
    e, duck = np.zeros((2, n + SR * 4)), np.ones(n)
    cache = {}
    for at, kind, vol in sounds:
        if kind not in cache:
            cache[kind] = fx(kind)
        x, lead, pan = cache[kind]
        s = max(0, int((at - lead) * SR))
        p = np.linspace(.85, .15, len(x)) if pan else np.full(len(x), .5)       # 카드는 오른쪽에서 왼쪽으로 지나간다
        e[0, s:s + len(x)] += x * vol * np.sqrt(p) * 1.2
        e[1, s:s + len(x)] += x * vol * np.sqrt(1 - p) * 1.2
        if kind in ("hit", "boom", "stamp"):
            k = np.arange(n - s) / SR
            duck[s:] = np.minimum(duck[s:], 1 - .65 * np.exp(-k * 3))
    y = reverb(e[:, :n] * .62 + music(A, end) * duck * .8)
    y = np.tanh(y * 1.15) * np.minimum((end - np.arange(n) / SR) / .25, 1)
    y *= .89 / np.abs(y).max()
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((y.T * 32767).astype("<i2").tobytes())
    return y


SWIFT = """
import AVFoundation
let a = CommandLine.arguments, v = AVURLAsset(url: URL(fileURLWithPath: a[1])), s = AVURLAsset(url: URL(fileURLWithPath: a[2]))
let c = AVMutableComposition(), sem = DispatchSemaphore(value: 0)
Task {
  do {
    let vt = try await v.loadTracks(withMediaType: .video)[0], at = try await s.loadTracks(withMediaType: .audio)[0]
    let d = try await v.load(.duration), ad = try await s.load(.duration)
    try c.addMutableTrack(withMediaType: .video, preferredTrackID: 1)!.insertTimeRange(CMTimeRange(start: .zero, duration: d), of: vt, at: .zero)
    try c.addMutableTrack(withMediaType: .audio, preferredTrackID: 2)!.insertTimeRange(CMTimeRange(start: .zero, duration: CMTimeMinimum(d, ad)), of: at, at: .zero)
    let e = AVAssetExportSession(asset: c, presetName: AVAssetExportPresetPassthrough)!
    e.outputURL = URL(fileURLWithPath: a[3]); e.outputFileType = .mp4; e.shouldOptimizeForNetworkUse = true
    await e.export()
    if e.status != .completed { print("실패", e.error as Any); exit(1) }
  } catch { print("실패", error); exit(1) }
  sem.signal()
}
sem.wait()
"""


def mux(video, wav, out):
    """소리를 AAC로 바꿔 영상에 붙인다(그림은 다시 압축하지 않는다). macOS에 들어 있는 도구만 쓴다."""
    d = Path(tempfile.mkdtemp(prefix="demo_mux_"))
    (d / "mux.swift").write_text(SWIFT, encoding="utf-8")
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "192000", str(wav), str(d / "a.m4a")], check=True)
    Path(out).unlink(missing_ok=True)
    r = subprocess.run(["swift", "-suppress-warnings", str(d / "mux.swift"), str(video), str(d / "a.m4a"), str(out)], capture_output=True, text=True)
    if r.returncode or not Path(out).exists():
        raise RuntimeError(r.stdout + r.stderr)
