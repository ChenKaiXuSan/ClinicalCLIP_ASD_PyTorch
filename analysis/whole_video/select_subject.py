#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: select_subject.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
从多人跟踪结果里认出受试者(患者 / 正常人),输出每个处理帧上受试者的框,供 run_sam3d_whole.py 使用。

1. 种子轨迹
   患者:与该患者侧面分割片段的外观参照(patient_reference.npz)最像的轨迹 —— 每条外观特征取与参照最相近的 5 条的
         平均余弦相似度,轨迹取中位数;只考虑长度 ≥ MIN_LEN 的轨迹。
   正常人:画面里通常只有受试者,取"长度 × 走动幅度"最大的轨迹。
2. 接续:轨迹会因遮挡、出画而断开。按与已选轨迹外观的相似度从高到低,把时间上不重叠(≤ OVERLAP 帧)、
   相似度 ≥ LINK_THR 的轨迹并入(患者另要求与参照的相似度不低于种子减 REF_MARGIN)。
走动幅度:正面看框高对数的 5–95% 分位差,侧面看框中心横坐标(按画面宽归一化)的分位差。

输出 <out>/subject/<id>.npz(frame_idx, box, conf, tid)与 <out>/subject_summary.json(每段视频的轨迹数、
选中轨迹、覆盖率、种子相似度),以及可选的抽查图 <out>/qa/<id>.jpg(绿框 = 选中,红框 = 其他人)。

    python analysis/whole_video/select_subject.py --out /work/1/HP260146/chenkaixu/asd_whole_video [--qa]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MIN_LEN, OVERLAP, LINK_THR, REF_MARGIN = 30, 5, 0.80, 0.05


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
    for g in taken:
        lo, hi = max(fr[0], g[0]), min(fr[-1], g[-1])
        if hi > lo and len(np.intersect1d(fr, g)) > OVERLAP:
            return True
    return False


def select(T: dict, ref: np.ndarray | None):
    cand = {t: v for t, v in T.items() if v["n"] >= MIN_LEN}
    if not cand:
        return [], {}
    if ref is not None:
        for v in T.values():
            v["ref"] = sim_to(v["emb"], ref)
        scored = [t for t in cand if not np.isnan(T[t]["ref"])]
        seed = max(scored, key=lambda t: (T[t]["ref"], T[t]["motion"])) if scored else max(cand, key=lambda t: T[t]["n"] * (0.05 + T[t]["motion"]))
    else:
        seed = max(cand, key=lambda t: T[t]["n"] * (0.05 + T[t]["motion"]))
    chosen = [seed]; S = T[seed]["emb"]; taken = [T[seed]["frames"]]
    rest = [t for t in T if t != seed and len(T[t]["emb"])]
    while True:
        best, bs = None, -1
        for t in rest:
            if t in chosen or overlaps(T[t]["frames"], taken):
                continue
            s = sim_to(T[t]["emb"], S)
            ok = s >= LINK_THR
            if ref is not None and not np.isnan(T[seed].get("ref", np.nan)):
                ok = ok and T[t].get("ref", -1) >= T[seed]["ref"] - REF_MARGIN
            if ok and s > bs:
                best, bs = t, s
        if best is None:
            break
        chosen.append(best); taken.append(T[best]["frames"]); S = np.concatenate([S, T[best]["emb"]])
    info = {"seed": int(seed), "seed_ref": None if ref is None else round(float(T[seed]["ref"]), 3),
            "seed_motion": round(T[seed]["motion"], 3)}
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
        last = max(pick) if pick else -1
        for i, fr in enumerate(c.decode(st)):
            if i > last:
                break
            if i in pick:
                im = fr.to_image(); s = 320 / im.width; im = im.resize((320, int(im.height * s)))
                d = ImageDraw.Draw(im)
                for t, v in T.items():
                    k = np.where(v["frames"] == i)[0]
                    if len(k):
                        b = v["box"][k[0]] * s
                        d.rectangle(list(b), outline=(0, 255, 0) if t in chosen else (255, 0, 0), width=3 if t in chosen else 1)
                d.text((3, 3), f"{i}", fill=(255, 255, 0))
                tiles[i] = im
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
        chosen, info = select(T, ref)
        fr = np.concatenate([T[t]["frames"] for t in chosen]) if chosen else np.zeros(0, int)
        bx = np.concatenate([T[t]["box"] for t in chosen]) if chosen else np.zeros((0, 4), np.float32)
        cf = np.concatenate([T[t]["conf"] for t in chosen]) if chosen else np.zeros(0, np.float32)
        tid = np.concatenate([np.full(T[t]["n"], t) for t in chosen]) if chosen else np.zeros(0, int)
        o = np.argsort(fr, kind="stable"); fr, bx, cf, tid = fr[o], bx[o], cf[o], tid[o]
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
