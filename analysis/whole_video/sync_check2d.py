"""对 sync.json 的偏移做一次与三维无关的复核:支撑脚在地面上不动,所以在任何一台固定相机里它的像素位置也不动。
每个视角取两踝的像素速度(按人框高度归一化),通道 = 左脚、右脚、左 − 右,去掉 1 秒滑动平均,
在 sync.json 的 τ ± WIN 秒内找互相关峰。与 sync_views.py 的区别:不用 SAM 3D Body 的深度、不用行走方向、不用骨盆位置,
只共用二维关键点和左右标签。

用法:python analysis/whole_video/sync_check2d.py --out /work/1/HP260146/chenkaixu/asd_whole_video
输出 <out>/sync_check2d.json:每对 tau2d、相关值、与 sync.json 的 tau 之差(ms)、有音频时与音频之差。
"""
import argparse
import json
from pathlib import Path

import numpy as np

ANK = (13, 14)
HZ, WIN, MAX_GAP = 60.0, 0.3, 0.2


def smooth(x, k):
    if k <= 1:
        return x
    m = ~np.isnan(x); w = np.ones(k)
    num = np.convolve(np.where(m, x, 0.0), w, "same"); den = np.convolve(m.astype(float), w, "same")
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def foot_speed(path):
    """返回 (t, (n, 2) 两踝像素速度 / 框高,单位 1/秒)。只在相邻有效帧间隔 ≤ MAX_GAP 处求速度。"""
    z = np.load(path); ok = z["ok"]
    t = z["frame_idx"][ok] / float(z["fps"])
    p = z["kp2d"][ok][:, ANK, :].astype(float)                       # (n, 2, 2)
    h = (z["box"][ok][:, 3] - z["box"][ok][:, 1]).astype(float)
    dt = np.diff(t)
    v = np.linalg.norm(np.diff(p, axis=0), axis=2) / dt[:, None] / (0.5 * (h[1:] + h[:-1]))[:, None]
    v[dt > MAX_GAP] = np.nan
    return 0.5 * (t[1:] + t[:-1]), v


def grid(t, x, t0, n):
    g = t0 + np.arange(n) / HZ
    idx = np.searchsorted(t, g); i1 = np.clip(idx, 1, len(t) - 1); i0 = i1 - 1
    w = np.clip((g - t[i0]) / np.maximum(t[i1] - t[i0], 1e-9), 0, 1)
    y = x[i0] * (1 - w)[:, None] + x[i1] * w[:, None]
    bad = (idx == 0) | (idx == len(t)) | (t[i1] - t[i0] > MAX_GAP)
    y[bad] = np.nan
    return y


def channels(t, v, t0, n):
    V = grid(t, v, t0, n)
    V = np.stack([smooth(V[:, j], 3) for j in range(2)], 1)
    hp = lambda x: x - smooth(x, int(HZ))  # noqa: E731
    return [hp(V[:, 0]), hp(V[:, 1]), hp(V[:, 0] - V[:, 1])]


def check(fa, fl, tau):
    ta, va = foot_speed(fa); tl, vl = foot_speed(fl)
    lo, hi = max(ta[0], tl[0] - tau), min(ta[-1], tl[-1] - tau)
    if hi - lo < 10:
        return None
    pad = WIN + 0.1; n = int((hi - lo + 2 * pad) * HZ) + 1
    A = channels(ta, va, lo - pad, n); B = channels(tl - tau, vl, lo - pad, n)
    K = int(WIN * HZ); ks = np.arange(-K, K + 1); score = np.full(len(ks), np.nan)
    core = slice(int(pad * HZ), n - int(pad * HZ))
    for j, k in enumerate(ks):
        acc = []
        for a, b in zip(A, B):
            ac, bc = a[core], b[core.start + k: core.stop + k]
            m = ~np.isnan(ac) & ~np.isnan(bc)
            if m.sum() < 5 * HZ:
                break
            x, y = ac[m] - ac[m].mean(), bc[m] - bc[m].mean()
            acc.append(float(x @ y / np.sqrt((x @ x) * (y @ y) + 1e-12)))
        if len(acc) == len(A):
            score[j] = np.mean(acc)
    if np.all(np.isnan(score)):
        return None
    j = int(np.nanargmax(score)); off = 0.0
    if 0 < j < len(ks) - 1 and not np.isnan(score[j - 1]) and not np.isnan(score[j + 1]):
        y0, y1, y2 = score[j - 1], score[j], score[j + 1]; den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    return {"tau2d": float(tau + (ks[j] + off) / HZ), "corr2d": float(score[j]), "edge2d": bool(j in (0, len(ks) - 1))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    out = Path(args.out); S = json.load(open(out / "sync.json")); res = {}
    for aid, r in sorted(S.items()):
        if "tau" not in r:
            continue
        c = check(out / "sam3d" / f"{aid}.npz", out / "sam3d" / f"{r['lat']}.npz", r["tau"])
        if c is None:
            continue
        c.update({"tau": r["tau"], "status": r["status"], "group": r["group"], "minus_3d_ms": round((c["tau2d"] - r["tau"]) * 1000, 1)})
        if "audio" in r:
            c["minus_audio_ms"] = round((c["tau2d"] - r["audio"]) * 1000, 1)
        res[aid] = c
        print(aid, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    json.dump(res, open(out / "sync_check2d.json", "w"), indent=1)


if __name__ == "__main__":
    main()
