#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: sync_views.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
用受试者的动作对齐同一次录像的正面与侧面两台相机(两台相机没有时间码,时钟也不可靠)。

偏移约定与之前的音频分析一致:τ = 同一事件在侧面录像里的时间 − 在正面录像里的时间,即 t_lat = t_ap + τ。
时间一律用 帧号 / fps 换算成秒(两视角帧率常不同:29.97 vs 24、29.97 vs 59.94)。

走道方向在正面是相机 z 轴(深度),在侧面是相机 x 轴;SAM 3D Body 的相机坐标 = kp3d + cam_t(已核对投影误差为 0),
所以两个视角都能得到以米为单位的前进速度。

1. 粗对齐:位置一致性。侧面骨盆横向位置 x_lat(t+τ) 与正面骨盆前进位置 p_ap(t) 应满足同一条直线,对 τ 全范围扫描线性回归残差。
   (最初用速度互相关:侧面只拍到每趟中间三四秒、近似匀速,速度是平顶,互相关峰顶宽 ±2 秒,24 对验证里有 6 对错了 1.7–3.2 秒,弃用。)
2. 细对齐(60 Hz):在粗结果 ±FINE_WIN 秒内,用两踝相对骨盆的前进速度(去掉 1 秒滑动平均)的三个通道
   (两踝之和、两踝之差的绝对值、带符号的左 − 右)相关的平均值取最大,抛物线插值到亚帧。只用前两个通道时周期是半个步幅,
   错开一步也几乎同样相关;带符号的左右通道错开一步就变负(两视角的左右标签实测可靠:真峰 +0.83–0.93,谷 −0.72 至 −0.93),
   把容差放宽到半个步幅。正常人步态规律,相隔整个步幅的峰几乎一样高,用 FINE_LOOK 内的对手峰(alt_ratio)标出这种模糊;
   模糊时再算一个不依赖深度的 2D 版粗对齐(coarse_2d),两种粗对齐都更靠近同一个峰才裁决,意见相反则保留"步幅模糊"。
3. 漂移:把重叠时段分成 N_SEG 段分别做细对齐,对段中心时间做直线拟合,τ(t_ap) = τ0 + drift · t_ap。

正常人两次试验的编号在两个视角间可能对调(N02 实测如此),两种配对都试,取对比度达标且重叠最长的。

输出 <out>/sync.json:每对的 status(ok / low / failed)与原因 why、推荐映射 map = {tau0, drift}(t_lat = t_ap + tau0 + drift·t_ap)、
tau(整段细对齐)、粗对齐质量(位置残差、对比度、次谷比、重叠时长、侧面方向符号)、细对齐相关与对手峰、有音频参照时的 audio 与差值。

    python analysis/whole_video/sync_views.py --out /work/1/HP260146/chenkaixu/asd_whole_video [--audio audio_vs_meta.json] [--pairs a,b]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HIP, ANK = (9, 10), (13, 14)
COARSE_HZ, FINE_HZ = 10.0, 60.0
MIN_OVERLAP, N_SEG, MAX_GAP = 20.0, 4, 0.2
FINE_WIN, FINE_LOOK, SEG_WIN = 0.5, 0.8, 0.15     # 细对齐窗口 < 半个步幅(~0.55 s);LOOK 内找相差一个步幅的对手峰;分段估漂移时只在 ±SEG_WIN 内微调
OK_RULES = {"contrast": 6.5, "second_ratio": 1.25, "pos_resid_m": 0.30, "fine_corr": 0.35, "overlap_s": 40.0, "alt_ratio": 0.92}


def load_view(path: Path, view: str):
    z = np.load(path)
    ok = z["ok"]
    t = z["frame_idx"][ok] / float(z["fps"])
    P = z["kp3d"][ok] + z["cam_t"][ok][:, None, :]                 # 相机坐标(米)
    ax = 2 if view == "ap" else 0
    pel = P[:, HIP, :].mean(1)[:, ax]
    rel = z["kp3d"][ok][:, ANK, ax] - z["kp3d"][ok][:, HIP, :].mean(1)[:, None, ax]     # 两踝相对骨盆(体模型坐标,不受深度尺度影响)
    if view == "ap":                                               # 正面:走近相机 = z 减小,取负号使"前进"为正
        pel, rel = -pel, -rel
    return t, pel, rel


def to_grid(t, y, hz, t0, n):
    """把不等间隔样本插到等间隔网格上;相邻样本间隔 > MAX_GAP 的区间视为缺失。"""
    g = t0 + np.arange(n) / hz
    out = np.full((n,) + y.shape[1:], np.nan)
    if len(t) < 2:
        return out
    idx = np.searchsorted(t, g)
    valid = (idx > 0) & (idx < len(t))
    i1 = np.clip(idx, 1, len(t) - 1); i0 = i1 - 1
    gap = t[i1] - t[i0]
    valid &= gap <= MAX_GAP
    w = np.where(gap > 0, (g - t[i0]) / np.maximum(gap, 1e-9), 0)
    yi = y[i0] + (y[i1] - y[i0]) * (w[:, None] if y.ndim > 1 else w)
    out[valid] = yi[valid]
    return out


def smooth(x, k):
    """忽略 NaN 的滑动平均(窗口 k 个样本);窗口内有效样本不足一半时置 NaN。"""
    m = ~np.isnan(x)
    v = np.where(m, x, 0.0)
    ker = np.ones(k)
    s = np.convolve(v, ker, "same"); c = np.convolve(m.astype(float), ker, "same")
    out = s / np.maximum(c, 1)
    out[c < k / 2] = np.nan
    return out


def pos_resid(ap, lat, taus, min_n):
    """对每个候选 τ:把侧面骨盆横向位置 x_lat(t+τ) 对正面骨盆前进位置 p_ap(t) 做一元线性回归,返回残差 RMS(米)、斜率与样本数。
    同一次录像只有一组 (斜率, 截距);偏移错了 δ 秒时,走近与走远两个方向会各偏 ±v·δ,残差随之变大。只有一趟时任何 τ 都能拟合好,
    所以要求样本覆盖多趟(min_n)。"""
    ta, pa = ap[0], ap[1]
    tl, xl = lat[0], lat[1]
    out = np.full((len(taus), 3), np.nan)
    for j, tau in enumerate(taus):
        tq = tl - tau
        idx = np.searchsorted(ta, tq); i1 = np.clip(idx, 1, len(ta) - 1); i0 = i1 - 1
        ok = (idx > 0) & (idx < len(ta)) & (ta[i1] - ta[i0] <= MAX_GAP)
        n = int(ok.sum())
        if n < min_n:
            continue
        w = (tq[ok] - ta[i0[ok]]) / np.maximum(ta[i1[ok]] - ta[i0[ok]], 1e-9)
        d = pa[i0[ok]] + (pa[i1[ok]] - pa[i0[ok]]) * w
        x = xl[ok]
        dm, xm = d.mean(), x.mean()
        vd, vx, cv = ((d - dm) ** 2).mean(), ((x - xm) ** 2).mean(), ((d - dm) * (x - xm)).mean()
        out[j] = (np.sqrt(max(vx - cv * cv / max(vd, 1e-9), 0.0)), cv / max(vd, 1e-9), n)
    return out


def coarse(ap, lat):
    """位置残差全范围扫描(0.25 秒步长,侧面降到 ~10 Hz)→ 在最低点 ±0.5 秒内以 0.01 秒步长细扫。
    对比度 = 全部 τ 的残差中位数 / 最小残差;次低谷 = 距最低点 > 1 秒处的最小残差。"""
    step = max(1, int(round(1 / np.median(np.diff(lat[0])) / COARSE_HZ)))
    lat10 = (lat[0][::step], lat[1][::step], lat[2][::step])
    min_n = int(MIN_OVERLAP * COARSE_HZ)
    lo, hi = ap[0][0] - lat[0][-1], ap[0][-1] - lat[0][0]          # τ = t_lat − t_ap 的可能范围,取负号方向
    taus = np.arange(-hi, -lo, 0.25)
    R = pos_resid(ap, lat10, taus, min_n)
    if np.all(np.isnan(R[:, 0])):
        return None
    k = int(np.nanargmin(R[:, 0]))
    far = np.abs(taus - taus[k]) > 1.0
    second = np.nanmin(R[far, 0]) if np.any(far & ~np.isnan(R[:, 0])) else np.nan
    t2 = np.arange(taus[k] - 0.5, taus[k] + 0.5001, 0.01)
    R2 = pos_resid(ap, lat10, t2, min_n)
    k2 = int(np.nanargmin(R2[:, 0]))
    return {"tau": float(t2[k2]), "resid": float(R2[k2, 0]), "contrast": float(np.nanmedian(R[:, 0]) / R2[k2, 0]),
            "second_ratio": float(second / R2[k2, 0]) if second == second else np.inf,
            "sign": int(np.sign(R2[k2, 1])), "slope": float(R2[k2, 1]), "overlap_s": float(R2[k2, 2] / COARSE_HZ)}


def load_2d(path: Path, view: str, w: float, h: float):
    """不依赖 SAM 3D Body 深度的位置量:正面 = 框底边(脚)的纵坐标 / 画面高(地面上同一点不论朝向都一样),侧面 = 骨盆像素横坐标 / 画面宽。"""
    z = np.load(path); ok = z["ok"]
    t = z["frame_idx"][ok] / float(z["fps"])
    return (t, z["box"][ok][:, 3] / h) if view == "ap" else (t, z["kp2d"][ok][:, HIP, 0].mean(1) / w)


def coarse_2d(ap2, lat2, tau_c, half=1.5, deg=3):
    """2D 版粗对齐:u_lat(t+τ) ~ 三次多项式(y_ap(t)),在 tau_c ± half 内扫描。验证集上误差与深度版相当(中位 0.06 s)且互不相关,
    只在细对齐出现步幅模糊时作第二意见。"""
    ta, ya = ap2; tl, ul = lat2[0][::3], lat2[1][::3]
    taus = np.arange(tau_c - half, tau_c + half + 1e-6, 0.01); best, bt = np.inf, None
    for tau in taus:
        tq = tl - tau; idx = np.searchsorted(ta, tq); i1 = np.clip(idx, 1, len(ta) - 1); i0 = i1 - 1
        ok = (idx > 0) & (idx < len(ta)) & (ta[i1] - ta[i0] <= MAX_GAP)
        if ok.sum() < int(MIN_OVERLAP * COARSE_HZ):
            continue
        w = (tq[ok] - ta[i0[ok]]) / np.maximum(ta[i1[ok]] - ta[i0[ok]], 1e-9)
        y = ya[i0[ok]] + (ya[i1[ok]] - ya[i0[ok]]) * w
        X = np.vander(y - y.mean(), deg + 1); c, *_ = np.linalg.lstsq(X, ul[ok], rcond=None)
        e = float(np.mean((ul[ok] - X @ c) ** 2))
        if e < best:
            best, bt = e, float(tau)
    return bt


def fine_channels(view, hz, t0, n):
    """两踝相对骨盆的前进速度(去掉 1 秒滑动平均)→ 三个通道:两踝之和、两踝之差的绝对值、带符号的左 − 右。
    前两个与左右标签无关但以半个步幅为周期;第三个错开一步时左右对调、相关变负,周期是整个步幅。"""
    t, pel, rel = view
    R = to_grid(t, rel, hz, t0, n)                                 # (n, 2):左踝、右踝
    v = np.stack([np.gradient(smooth(R[:, j], 3)) * hz for j in range(2)], 1)
    v[np.abs(v) > 8.0] = np.nan
    hp = lambda x: x - smooth(x, int(hz))  # noqa: E731
    return [hp(v[:, 0] + v[:, 1]), hp(np.abs(v[:, 0] - v[:, 1])), hp(v[:, 0] - v[:, 1])]


def fine(ap, lat, tau_c, sign, t_lo=None, t_hi=None, win=FINE_WIN, look=FINE_LOOK):
    """在 tau_c ± win 内细对齐(得分 = 三个通道相关的平均),并在 ± look 内找其他局部峰判断是否相差整步幅而难以区分。
    可只用正面时间 [t_lo, t_hi) 的一段。侧面时间整体平移 tau_c 后与正面放在同一网格。"""
    lo = max(ap[0][0], lat[0][0] - tau_c) if t_lo is None else t_lo
    hi = min(ap[0][-1], lat[0][-1] - tau_c) if t_hi is None else t_hi
    if hi - lo < 10:
        return None
    look = max(look, win)
    pad = look + 0.1
    n = int((hi - lo + 2 * pad) * FINE_HZ) + 1
    A = fine_channels(ap, FINE_HZ, lo - pad, n)
    B = fine_channels((lat[0] - tau_c, lat[1], lat[2] * sign), FINE_HZ, lo - pad, n)     # 侧面换到正面时间轴,方向统一
    K = int(look * FINE_HZ); W = int(win * FINE_HZ)
    ks = np.arange(-K, K + 1); score = np.full(len(ks), np.nan)
    core = slice(int(pad * FINE_HZ), n - int(pad * FINE_HZ))
    for j, k in enumerate(ks):
        acc = []
        for a, b in zip(A, B):
            ac, bc = a[core], b[core.start + k: core.stop + k]
            m = ~np.isnan(ac) & ~np.isnan(bc)
            if m.sum() < 5 * FINE_HZ:
                break
            x, y = ac[m] - ac[m].mean(), bc[m] - bc[m].mean()
            acc.append(float(x @ y / np.sqrt((x @ x) * (y @ y) + 1e-12)))
        if len(acc) == len(A):
            score[j] = np.mean(acc)
    inwin = np.abs(ks) <= W
    if np.all(np.isnan(score[inwin])):
        return None
    j = int(np.nanargmax(np.where(inwin, score, np.nan))); off = 0.0
    if 0 < j < len(ks) - 1 and not np.isnan(score[j - 1]) and not np.isnan(score[j + 1]):     # 抛物线插值到亚帧
        y0, y1, y2 = score[j - 1], score[j], score[j + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    peaks = [i for i in range(1, len(ks) - 1) if not np.isnan(score[i]) and score[i] >= np.nan_to_num(score[i - 1], nan=-9)
             and score[i] >= np.nan_to_num(score[i + 1], nan=-9) and abs(i - j) > 0.3 * FINE_HZ]
    alt = max(peaks, key=lambda i: score[i]) if peaks else None
    # 正面 t 时刻对应 B 网格上 t + k/hz,B 的时间 = 侧面时间 − tau_c,故 τ = tau_c + k/hz
    return {"tau": float(tau_c + (ks[j] + off) / FINE_HZ), "corr": float(score[j]), "edge": bool(abs(ks[j]) == W),
            "alt_tau": float(tau_c + ks[alt] / FINE_HZ) if alt is not None else None,
            "alt_ratio": float(score[alt] / score[j]) if alt is not None and score[j] > 0 else 0.0}


def _selftest():
    rng = np.random.default_rng(0)
    t = np.arange(0, 300, 1 / 30)
    pos = np.cumsum(np.sign(np.sin(t / 7 + rng.normal(0, .3, len(t)).cumsum() * .01)) * 1.2 / 30)
    rel = np.stack([np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 1.0 * t + np.pi)], 1) * .3
    true = 12.34
    ap = (t, pos, rel)
    tl = np.arange(0, 300, 1 / 24)
    lat = (tl, -np.interp(tl - true, t, pos), -np.stack([np.interp(tl - true, t, rel[:, j]) for j in range(2)], 1))
    c = coarse(ap, lat); f = fine(ap, lat, c["tau"], c["sign"])
    assert abs(c["tau"] - true) < 0.15 and c["sign"] == -1 and abs(f["tau"] - true) < 0.02, (c, f)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--audio", default=None, help="audio_vs_meta.json(键为 '<cls>/<date>',值含 audio 偏移)")
    ap_.add_argument("--pairs", default=None, help="只处理这些(正面编号,逗号分隔)")
    args = ap_.parse_args()
    _selftest()
    out = Path(args.out)
    m = {x["id"]: x for x in json.load(open(out / "manifest.json"))}
    audio = json.load(open(args.audio)) if args.audio else {}
    res_f = out / "sync.json"
    res = json.load(open(res_f)) if res_f.exists() else {}
    want = set(args.pairs.split(",")) if args.pairs else None
    for aid, x in sorted(m.items()):
        if x["view"] != "ap" or (want and aid not in want):
            continue
        lid = aid[:-3] + "_lat" if aid.endswith("_ap") else aid.replace("_ap_", "_lat_")
        cands = [lid]
        if x["group"].startswith("normal"):                       # 正常人两次试验的编号在两个视角间可能对调(N02 实测如此)
            cands += [c for c in (aid.rsplit("_", 2)[0] + f"_lat_{k}" for k in (1, 2)) if c != lid]
        fa = out / "sam3d" / f"{aid}.npz"
        cands = [c for c in cands if c in m and (out / "sam3d" / f"{c}.npz").exists()]
        if not fa.exists() or not cands:
            continue
        A = load_view(fa, "ap")
        tried = []
        for cl in cands:
            L_ = load_view(out / "sam3d" / f"{cl}.npz", "lat")
            c_ = coarse(A, L_)
            if c_ is not None:
                tried.append((cl, L_, c_))
        r = {"lat": lid, "group": x["group"]}
        if not tried:
            res[aid] = {**r, "status": "failed", "why": ["无足够重叠"]}; print(aid, res[aid], flush=True); continue
        good = [t_ for t_ in tried if t_[2]["contrast"] >= OK_RULES["contrast"]]
        lid, L, c = max(good, key=lambda t_: t_[2]["overlap_s"]) if good else min(tried, key=lambda t_: t_[2]["resid"])
        r["lat"] = lid
        if lid != cands[0]:
            r["lat_swapped"] = True
        f = fine(A, L, c["tau"], c["sign"])
        r.update({"coarse_tau": round(c["tau"], 3), "pos_resid_m": round(c["resid"], 3), "contrast": round(c["contrast"], 1),
                  "second_ratio": round(c["second_ratio"], 2), "sign": c["sign"], "slope": round(c["slope"], 3), "overlap_s": round(c["overlap_s"], 1)})
        if f:
            r.update({"tau": round(f["tau"], 4), "fine_corr": round(f["corr"], 3), "fine_edge": f["edge"],
                      "alt_tau": None if f["alt_tau"] is None else round(f["alt_tau"], 3), "alt_ratio": round(f["alt_ratio"], 3)})
            if f["alt_ratio"] >= OK_RULES["alt_ratio"]:                # 步幅模糊:两种互相独立的粗对齐都更靠近同一个峰才裁决
                c2 = coarse_2d(load_2d(fa, "ap", x["w"], x["h"]), load_2d(out / "sam3d" / f"{lid}.npz", "lat", m[lid]["w"], m[lid]["h"]), c["tau"])
                r["coarse2d_tau"] = None if c2 is None else round(c2, 3)
                if c2 is not None:
                    near = [abs(cc - f["tau"]) < abs(cc - f["alt_tau"]) for cc in (c["tau"], c2)]
                    if all(near):
                        r["stride_resolved"] = "两种粗对齐都指向选中的峰"
                    elif not any(near):                               # 两者都指向对手峰:改选对手峰
                        g = fine(A, L, f["alt_tau"], c["sign"], win=0.2, look=0.2)
                        if g:
                            r.update({"tau": round(g["tau"], 4), "fine_corr": round(g["corr"], 3), "stride_resolved": "两种粗对齐都指向对手峰,已改选"})
            lo = max(A[0][0], L[0][0] - r["tau"]); hi = min(A[0][-1], L[0][-1] - r["tau"])
            segs = []
            for s_ in range(N_SEG):
                a0, a1 = lo + (hi - lo) * s_ / N_SEG, lo + (hi - lo) * (s_ + 1) / N_SEG
                g = fine(A, L, r["tau"], c["sign"], a0, a1, win=SEG_WIN, look=SEG_WIN)
                if g and not g["edge"] and g["corr"] > 0.2:
                    segs.append(((a0 + a1) / 2, g["tau"], g["corr"]))
            if len(segs) >= 2:
                ts, taus = np.array([s_[0] for s_ in segs]), np.array([s_[1] for s_ in segs])
                dr, t0 = np.polyfit(ts, taus, 1)
                r.update({"tau0": round(float(t0), 4), "drift": float(dr), "n_seg": len(segs), "seg_tau": [round(float(v), 4) for v in taus],
                          "seg_resid_ms": round(float(np.std(taus - (t0 + dr * ts)) * 1000), 1)})
        # 分档:failed = 位置关系不成立;low = 某项低于验证集(24 对)的取值范围;ok = 全部达标
        why_fail = [k for k, bad in (("对比度", r["contrast"] < 4), ("位置残差", r["pos_resid_m"] > 0.5), ("无细对齐", "tau" not in r),
                                     ("细对齐相关", r.get("fine_corr", 0) < 0.2)) if bad]
        why_low = [k for k, bad in (("对比度", r["contrast"] < OK_RULES["contrast"]), ("次谷", r["second_ratio"] < OK_RULES["second_ratio"]),
                                    ("位置残差", r["pos_resid_m"] > OK_RULES["pos_resid_m"]), ("细对齐相关", r.get("fine_corr", 1) < OK_RULES["fine_corr"]),
                                    ("重叠", r["overlap_s"] < OK_RULES["overlap_s"]), ("步幅模糊", r.get("alt_ratio", 0) >= OK_RULES["alt_ratio"] and "stride_resolved" not in r),
                                    ("细对齐到边界", r.get("fine_edge", False)), ("侧面方向与多数相反", r["sign"] == 1)) if bad]
        r["status"] = "failed" if why_fail else ("low" if why_low else "ok")
        r["why"] = why_fail or why_low
        # 推荐的时间映射:分段拟合可靠时用 τ0 + drift·t_ap,否则用整段的常数 τ
        if "tau" in r:
            use_drift = r.get("n_seg", 0) >= 3 and r.get("seg_resid_ms", 99) <= 20 and r["overlap_s"] >= 120 and abs(r.get("drift", 0)) <= 2e-3
            r["map"] = {"tau0": r["tau0"], "drift": r["drift"]} if use_drift else {"tau0": r["tau"], "drift": 0.0}
        tag = f"{x['cls']}/{x['date']}" if x["group"].startswith("patient") else None      # 正常人没有音频参照
        if tag in audio and audio[tag].get("audio") is not None:
            r["audio"] = audio[tag]["audio"]
            if "tau" in r:
                r["minus_audio"] = round(r["tau"] - r["audio"], 3)
        res[aid] = r
        print(aid, r, flush=True)
    json.dump(res, open(res_f, "w"), indent=1)


if __name__ == "__main__":
    main()
