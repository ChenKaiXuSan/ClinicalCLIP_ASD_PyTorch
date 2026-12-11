#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: patient_reference.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
每名患者(= 一个录像日期目录)的外观参照:从 segmentation_dataset_512 里该患者的侧面分割片段(只有患者本人、背景全黑,
与长录像同一天拍)均匀抽帧,裁到非黑区域、补成正方形缩到 224,过 CLIP ViT-B/32 图像塔。
输出 <out>/patient_reference.npz:keys = "<类>_<日期>",值 = (n, 512) float16 的特征(每名患者最多 8 个片段 × 5 帧)。

    python analysis/whole_video/patient_reference.py --out /work/1/HP260146/chenkaixu/asd_whole_video
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_people import Embedder  # noqa: E402

SEG = Path("/work/1/SKIING/chenkaixu/data/asd_dataset/segmentation_dataset_512/fold0")


def crops_from_clip(path: Path, n: int = 5) -> list[np.ndarray]:
    out = []
    with av.open(str(path)) as c:
        frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(c.streams.video[0])]
    for i in np.linspace(0, len(frames) - 1, n).round().astype(int):
        img = frames[i]
        ys, xs = np.where(img.max(-1) > 10)
        if len(ys) < 100:
            continue
        crop = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        h, w = crop.shape[:2]; s = max(h, w)
        sq = np.zeros((s, s, 3), np.uint8); sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
        out.append(cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clips", type=int, default=8)
    args = ap.parse_args()
    by = defaultdict(list)
    for f in sorted(SEG.rglob("*.mp4")):
        m = re.match(r"(\d{8}(?:_\d+)?)_(ASD|DHS|LCS|HipOA)", f.stem)
        if m:
            by[f"{m.group(2)}_{m.group(1)}"].append(f)
    emb = Embedder(args.device)
    res = {}
    for key, fs in sorted(by.items()):
        pick = [fs[i] for i in np.linspace(0, len(fs) - 1, min(args.clips, len(fs))).round().astype(int)]
        crops = [c for f in pick for c in crops_from_clip(f)]
        if crops:
            res[key] = emb(crops)
    np.savez_compressed(Path(args.out) / "patient_reference.npz", **res)
    print(f"患者 {len(res)} 名,参照特征 {sum(len(v) for v in res.values())} 条 -> {args.out}/patient_reference.npz")


if __name__ == "__main__":
    main()
