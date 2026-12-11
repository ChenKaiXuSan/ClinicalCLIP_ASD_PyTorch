#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: select_subject.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
从多人跟踪结果里认出受试者(患者 / 正常人),输出每个处理帧上受试者的框,供 run_sam3d_whole.py 使用。

1. 同一录像内按外观(CLIP 特征,背景抠掉)把轨迹片段聚成"人":平均链接,相似度 ≥ LINK_THR 才合并,
   时间上重叠过多(见 overlaps)的片段不能属于同一个人。阈值按视角分开,依据见 LINK_THR 旁的实测值。
   同一人来回走时外观可能按方向被拆成两类(侧面露出左 / 右侧,正面露出前胸 / 后背),方向相反且行走片段在时间上
   交替的两类合并(merge_back_and_forth)。
2. 受试者 = 累计"沿走道行走量"最大的那个人:正面 = 长度 × 框高对数的 5–95% 分位差 × 靠近画面中线的权重,
   侧面 = 长度 × 框中心横坐标的分位差。
患者外观参照(侧面分割片段,patient_reference.npz)对正面录像区分度很低(各轨迹都在 0.82–0.85),只作诊断量;
对侧面录像(同一机位)有一定区分度,选中的人若不是前几名里与参照最像的,标记 review。
最佳与次佳人选得分相差不到 3 倍也标记 review,需看抽查图。

输出 <out>/subject/<id>.npz(frame_idx, box, conf, tid)与 <out>/subject_summary.json(每段视频的轨迹数、
选中轨迹、覆盖率、种子相似度),以及可选的抽查图 <out>/qa/<id>.jpg(绿框 = 选中,红框 = 其他人)。

    python analysis/whole_video/select_subject.py --out /work/1/HP260146/chenkaixu/asd_whole_video [--qa]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MIN_LEN = 15
LINK_THR = {"ap": 0.95, "lat": 0.935}      # 同一人:正面前后背 0.96–0.97,侧面不同趟 0.94–0.97;不同人:正面 ≤ 0.943,侧面 0.90–0.93
ALT_MIN, ALT_SIM, DIR_PURITY, ALT_N, ALT_SCORE = 0.85, 0.90, 0.8, 2, 0.3    # 来回走被按方向拆成两类时:交替比例 0.93–1.00,真两个人 0.16–0.70 且有时间重叠
OVERLAP_MAX, OVERLAP_FRAC = 60, 0.2               # 跟踪器换编号时新旧轨迹会重叠几帧到几十帧(实测 7–38)


def track_table(z, view: str, W: float):
    f, tid, box = z["det_f"], z["det_tid"], z["det_box"]
    ef, etid, emb = z["emb_f"], z["emb_tid"], z["emb"].astype(np.float32)
    T = {}
    for t in np.unique(tid):
        m = tid == t
        b = box[m]; h = np.maximum(b[:, 3] - b[:, 1], 1); cx = (b[:, 0] + b[:, 2]) / 2 / W
        sig = np.log(h) if view == "ap" else cx
        motion = float(np.percentile(sig, 95) - np.percentile(sig, 5)) if len(sig) > 5 else 0.0
        T[int(t)] = {"frames": f[m], "box": b, "conf": z["det_conf"][m].astype(np.float32), "n": int(m.sum()),
                     "motion": motion, "emb": emb[etid == t]}
    return T


def sim_to(E: np.ndarray, R: np.ndarray, k: int = 5) -> float:
    if len(E) == 0 or len(R) == 0:
        return np.nan
    s = E @ R.T
    k = min(k, R.shape[0])
    return float(np.median(np.sort(s, axis=1)[:, -k:].mean(1)))


def overlaps(fr: np.ndarray, taken: list[np.ndarray]) -> bool:
    """两条轨迹同时出现的帧数超过容许值(≤ OVERLAP_MAX 处理帧,且不超过较短轨迹的 OVERLAP_FRAC)即视为两个人。"""
    for g in taken:
        lo, hi = max(fr[0], g[0]), min(fr[-1], g[-1])
        if hi > lo and len(np.intersect1d(fr, g)) > min(OVERLAP_MAX, OVERLAP_FRAC * min(len(fr), len(g))):
            return True
    return False


def walk_score(v: dict, view: str, W: float) -> float:
    """沿走道行走的量:正面 = 长度 × 框高对数的变化幅度 × 靠近画面中线的权重;侧面 = 长度 × 横向移动幅度。"""
    if view == "ap":
        cx = (v["box"][:, 0] + v["box"][:, 2]) / 2 / W
        w = float(np.exp(-(np.median(np.abs(cx - 0.5)) / 0.15) ** 2))
        return v["n"] * v["motion"] * w
    return v["n"] * v["motion"]


def direction(v: dict, view: str, W: float) -> float:
    """行走方向:侧面 = 框中心横坐标的斜率符号,正面 = 框高对数的斜率符号(走近为正)。"""
    b = v["box"]
    sig = (b[:, 0] + b[:, 2]) / 2 / W if view == "lat" else np.log(np.maximum(b[:, 3] - b[:, 1], 1))
    return float(np.sign(np.polyfit(np.arange(len(sig)), sig, 1)[0])) if len(sig) >= 5 else 0.0


def merge_back_and_forth(clusters, ids, T, view, W, S, CL0, scores):
    """同一人来回走时,侧面露出不同的一侧、正面露出前胸或后背,外观可能被拆成方向相反的两类。
    若最高分的类与另一类:方向各自一致且相反、各有 ≥ ALT_N 个行走片段且在时间上交替、对方得分 ≥ 主类的 ALT_SCORE、
    无时间重叠冲突、外观相似度 ≥ ALT_SIM,则合并。一个人只有两个方向,最多合并一次
    (允许多次时,主类只有两三个片段的录像会把零散的小类一个个并进来)。"""
    def walking(c):
        ws = [walk_score(T[ids[i]], view, W) for i in c]
        return [i for i, w in zip(c, ws) if w > 0.1 * max(ws)]

    def dir_of(c):
        d = [direction(T[ids[i]], view, W) for i in walking(c)]
        pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
        return (1 if pos > neg else -1), max(pos, neg) / max(pos + neg, 1)

    k = int(np.argmax(scores)); dk, pk = dir_of(clusters[k])
    if pk < DIR_PURITY or len(walking(clusters[k])) < ALT_N:
        return []
    for c in np.argsort(scores)[::-1]:
        c = int(c)
        if c == k or not clusters[c]:
            continue
        if scores[c] < ALT_SCORE * scores[k]:
            break                                           # 按得分从高到低,之后的都更小
        if len(walking(clusters[c])) < ALT_N or CL0[np.ix_(clusters[k], clusters[c])].any():
            continue
        dc, pc = dir_of(clusters[c])
        if pc < DIR_PURITY or dc == dk:
            continue
        if np.mean([S[i, j] for i in clusters[k] for j in clusters[c]]) < ALT_SIM:
            continue
        ev = sorted([(int(T[ids[i]]["frames"][0]), 0) for i in walking(clusters[k])] + [(int(T[ids[i]]["frames"][0]), 1) for i in walking(clusters[c])])
        alt = float(np.mean([ev[q][1] != ev[q + 1][1] for q in range(len(ev) - 1)]))
        if alt >= ALT_MIN:
            clusters[k] = clusters[k] + clusters[c]; clusters[c] = []
            scores[k] += scores[c]; scores[c] = 0.0
            return [c]
    return []


def select(T: dict, ref, view: str, W: float):
    """1) 同一录像内按外观把轨迹片段聚成"人"(平均链接,相似度 ≥ LINK_THR,时间上重叠的片段不能聚在一起);
    2) 选累计沿走道行走量最大的那个人。跨视角的外观参照只作为诊断量输出(实测区分度很低)。"""
    ids = [t for t, v in T.items() if v["n"] >= MIN_LEN and len(v["emb"])]
    if not ids:
        return [], {}
    n = len(ids)
    S = np.zeros((n, n)); CL = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = 0.5 * (sim_to(T[ids[i]]["emb"], T[ids[j]]["emb"]) + sim_to(T[ids[j]]["emb"], T[ids[i]]["emb"]))
            CL[i, j] = CL[j, i] = overlaps(T[ids[i]]["frames"], [T[ids[j]]["frames"]])
    CL0 = CL.copy()
    clusters = [[i] for i in range(n)]
    A = S.copy(); np.fill_diagonal(A, -1)
    alive = np.ones(n, bool)
    while True:
        M = np.where(CL | ~alive[None, :] | ~alive[:, None], -1, A)
        i, j = np.unravel_index(np.argmax(M), M.shape)
        if M[i, j] < LINK_THR[view]:
            break
        ni, nj = len(clusters[i]), len(clusters[j])
        A[i, :] = A[:, i] = (ni * A[i, :] + nj * A[j, :]) / (ni + nj)        # 平均链接的增量更新
        A[i, i] = -1
        CL[i, :] = CL[:, i] = CL[i, :] | CL[j, :]
        clusters[i] = clusters[i] + clusters[j]; clusters[j] = []; alive[j] = False
    clusters = [c for c in clusters if c]
    scores = [sum(walk_score(T[ids[i]], view, W) for i in c) for c in clusters]
    n_bf = len(merge_back_and_forth(clusters, ids, T, view, W, S, CL0, scores))
    keep = [q for q, c in enumerate(clusters) if c]
    clusters = [clusters[q] for q in keep]; scores = [scores[q] for q in keep]
    order = [int(k) for k in np.argsort(scores)[::-1]]
    k = order[0]
    chosen = [ids[i] for i in clusters[k]]
    info = {"n_people": len(clusters), "merged_back_forth": n_bf, "score": round(float(scores[k]), 1),
            "runner_up": round(float(scores[order[1]]), 1) if len(order) > 1 else 0.0}
    review = len(order) > 1 and scores[k] < 3 * scores[order[1]]
    if ref is not None:
        top = [c for c in order[:3] if scores[c] >= 0.2 * scores[k]]
        rs = [sim_to(np.concatenate([T[ids[i]]["emb"] for i in clusters[c]]), ref) for c in top]
        info["ref_sim"] = round(rs[0], 3)
        info["ref_sim_others"] = [round(r, 3) for r in rs[1:]]
        review = review or (view == "lat" and len(rs) > 1 and max(rs[1:]) > rs[0])    # 侧面参照与录像同机位,可作旁证
    info["review"] = bool(review)
    return chosen, info


def qa_sheet(item: dict, z, T: dict, chosen: list, dst: Path, n: int = 12):
    import av
    from PIL import Image, ImageDraw
    f = z["det_f"]
    allf = np.unique(f)
    pick = set(allf[np.linspace(0, len(allf) - 1, n).round().astype(int)].tolist()) if len(allf) else set()
    tiles = {}
    with av.open(item["path"]) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        fps = float(st.average_rate)
        for i in sorted(pick):
            c.seek(int(max(i / fps - 1.0, 0) / st.time_base), stream=st, backward=True)
            for fr in c.decode(st):
                if fr.time is None or round(fr.time * fps) < i:
                    continue
                im = fr.to_image(); s = 320 / im.width; im = im.resize((320, int(im.height * s)))
                d = ImageDraw.Draw(im)
                for t, v in T.items():
                    k = np.where(v["frames"] == i)[0]
                    if len(k):
                        b = v["box"][k[0]] * s
                        d.rectangle(list(b), outline=(0, 255, 0) if t in chosen else (255, 0, 0), width=3 if t in chosen else 1)
                d.text((3, 3), f"{i}", fill=(255, 255, 0))
                tiles[i] = im
                break
    if not tiles:
        return
    ims = [tiles[k] for k in sorted(tiles)]
    w, h = ims[0].size; cols = 6; rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), "white")
    for j, im in enumerate(ims):
        sheet.paste(im, ((j % cols) * w, (j // cols) * h))
    sheet.save(dst, quality=70)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--ids", default=None, help="只处理这些编号(逗号分隔)")
    args = ap.parse_args()
    out = Path(args.out)
    items = {x["id"]: x for x in json.load(open(out / "manifest.json"))}
    refs = dict(np.load(out / "patient_reference.npz"))
    refs = {k: v.astype(np.float32) for k, v in refs.items()}
    (out / "subject").mkdir(exist_ok=True); (out / "qa").mkdir(exist_ok=True)
    summ_f = out / "subject_summary.json"
    summary = json.load(open(summ_f)) if summ_f.exists() else {}
    want = set(args.ids.split(",")) if args.ids else None
    for tf in sorted((out / "tracks").glob("*.npz")):
        vid = tf.stem
        if vid.endswith(".bench") or (want and vid not in want) or vid not in items:
            continue
        x = items[vid]
        z = np.load(tf)
        W = float(z["size"][1])
        T = track_table(z, x["view"], W)
        ref = refs.get(f"{x['cls']}_{x['date']}") if x["cls"] != "normal" else None
        chosen, info = select(T, ref, x["view"], W)
        fr = np.concatenate([T[t]["frames"] for t in chosen]) if chosen else np.zeros(0, int)
        bx = np.concatenate([T[t]["box"] for t in chosen]) if chosen else np.zeros((0, 4), np.float32)
        cf = np.concatenate([T[t]["conf"] for t in chosen]) if chosen else np.zeros(0, np.float32)
        tid = np.concatenate([np.full(T[t]["n"], t) for t in chosen]) if chosen else np.zeros(0, int)
        o = np.lexsort((-cf.astype(np.float32), fr)); fr, bx, cf, tid = fr[o], bx[o], cf[o], tid[o]      # 重叠帧取置信度高的框
        keep = np.r_[True, np.diff(fr) > 0] if len(fr) else np.zeros(0, bool)      # 同一帧只留一个框
        np.savez_compressed(out / "subject" / f"{vid}.npz", frame_idx=fr[keep], box=bx[keep], conf=cf[keep], tid=tid[keep])
        processed = int(z["processed"])
        summary[vid] = {"group": x["group"], "tracks": len(T), "chosen": [int(t) for t in chosen], "frames": int(keep.sum()),
                        "coverage": round(float(keep.sum()) / max(processed, 1), 3), "has_ref": ref is not None, **info}
        if args.qa:
            qa_sheet(x, z, T, chosen, out / "qa" / f"{vid}.jpg")
        print(vid, summary[vid], flush=True)
    json.dump(summary, open(summ_f, "w"), indent=1)


if __name__ == "__main__":
    main()
