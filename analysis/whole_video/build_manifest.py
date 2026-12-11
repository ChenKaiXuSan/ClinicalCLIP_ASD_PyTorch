#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: build_manifest.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
未处理原始长录像的清单:患者正面 / 侧面(raw_data/<类>/whole_video_unprocessed/<日期>/full_ap|full_lat)与
正常人正面 / 侧面(raw_data/normal/<编号>/...)。正常人的文件名含姓名,对外一律用匿名编号 N<编号>_<视角>_<次序>;
原始路径只写进数据目录里的 manifest.json,不进仓库。剪辑过的副本(*_edited*)与其它机位(oblique 等)不收。

    python analysis/whole_video/build_manifest.py --out /work/1/HP260146/chenkaixu/asd_whole_video/manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import av

RAW = Path("/work/1/SKIING/chenkaixu/data/asd_dataset/raw_data")
EXT = {".mp4", ".mov"}


def probe(p: Path) -> dict:
    with av.open(str(p)) as c:
        v = c.streams.video[0]
        return {"fps": float(v.average_rate), "w": v.width, "h": v.height,
                "dur": float(c.duration / 1e6) if c.duration else None, "audio": len(c.streams.audio) > 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = []
    for cls in ("ASD", "DHS", "LCS", "HipOA"):
        for d in sorted(p for p in (RAW / cls / "whole_video_unprocessed").iterdir() if p.is_dir()):
            for f in sorted(d.rglob("*")):
                if not f.is_file() or f.suffix.lower() not in EXT or "edited" in f.name.lower():
                    continue
                m = re.search(r"_(ap|lat)\b|_(ap|lat)\.", f.name.lower())
                if not m:
                    continue
                view = m.group(1) or m.group(2)
                items.append({"id": f"{cls}_{d.name}_{view}", "group": f"patient_{view}", "cls": cls, "date": d.name,
                              "view": view, "path": str(f), **probe(f)})
    for sd in sorted((p for p in (RAW / "normal").iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)):
        for view in ("ap", "lat"):
            fs = sorted(f for f in sd.rglob("*") if f.is_file() and f.suffix.lower() in EXT and f"_{view}" in f.name.lower())
            for k, f in enumerate(fs, 1):
                items.append({"id": f"N{int(sd.name):02d}_{view}_{k}", "group": f"normal_{view}", "cls": "normal",
                              "subject": int(sd.name), "view": view, "path": str(f), **probe(f)})
    ids = [x["id"] for x in items]
    assert len(ids) == len(set(ids)), "编号重复"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(args.out, "w"), indent=1, ensure_ascii=False)
    from collections import Counter
    print("视频数", len(items), Counter(x["group"] for x in items))
    print("总时长(分钟)", {g: round(sum(x["dur"] or 0 for x in items if x["group"] == g) / 60) for g in sorted({x['group'] for x in items})})


if __name__ == "__main__":
    main()
