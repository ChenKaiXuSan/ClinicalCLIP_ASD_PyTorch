#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: track_people.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
长录像的多人检测 + 跟踪 + 外观特征,供下一步认出患者(select_subject.py)。

逐帧(降到约 30 fps:step = round(fps / 30))跑 YOLOv8-seg + ByteTrack;每隔 EMB_EVERY 个处理帧,把每个已跟踪的人
按实例分割掩码抠出(背景置黑,与 segmentation_dataset_512 里患者侧面片段的形式一致),补成正方形缩到 224,
过 CLIP ViT-B/32 的图像塔得到 512 维外观特征。

输出 <out>/tracks/<id>.npz:
  fps, step, size(H, W), n_src(原始帧数)
  det_f, det_tid, det_box(xyxy), det_conf,             每一行 = 某一处理帧上的一个已跟踪的人
  emb_f, emb_tid, emb(float16, 512)                                     外观特征的采样
GPU 利用率:同一张卡上并行跑多个本进程(--worker k --nworkers n 静态分配视频),解码在 CPU 上多线程。

    python analysis/whole_video/track_people.py --manifest $M --out $OUT --worker 0 --nworkers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EMB_EVERY = 10
WORK_W = 1280          # 解码时直接缩到这个宽度再转 RGB(省 CPU);框坐标存回原始分辨率
DECODE_THREADS = int(os.environ.get("DECODE_THREADS", "0"))      # 0 = 交给 FFmpeg 自动决定
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class Embedder:
    def __init__(self, device: str):
        import torch
        from transformers import CLIPVisionModelWithProjection
        self.torch = torch
        self.dtype = torch.float32 if str(device).startswith("cpu") else torch.float16
        self.model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=self.dtype).to(device).eval()
        self.device = device

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        x = np.stack(crops).astype(np.float32) / 255.0
        x = (x - CLIP_MEAN) / CLIP_STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device, dtype=self.dtype)
        with torch.no_grad():
            e = self.model(pixel_values=x).image_embeds
        e = torch.nn.functional.normalize(e.float(), dim=-1)
        return e.cpu().numpy().astype(np.float16)


def masked_crop(img: np.ndarray, poly: np.ndarray, box: np.ndarray, size: int = 224) -> np.ndarray:
    import cv2
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = img[y1:y2, x1:x2].copy()
    m = np.zeros(crop.shape[:2], np.uint8)
    if poly is not None and len(poly) >= 3:
        cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 1)
        crop[m == 0] = 0
    h, w = crop.shape[:2]
    s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def make_tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    return BYTETracker(args=IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))), frame_rate=30)


def run_video(item: dict, model, emb: Embedder, out: Path, imgsz: int, device: str, max_seconds: float | None, batch: int = 32) -> dict:
    """批量检测(一次 batch 帧送 GPU),跟踪器在 CPU 上按帧顺序更新 —— 与 model.track 逐帧调用的结果相同,但 GPU 不再空等。"""
    import av
    t0 = time.time()
    rows, erows, embs, pend = [], [], [], []
    tracker = make_tracker()
    state = {"k": 0}

    def flush(imgs, idxs):
        nonlocal pend
        if not imgs:
            return
        res = model.predict(imgs, imgsz=imgsz, conf=0.1, classes=[0], verbose=False, device=device, half=True, retina_masks=False)
        for r, img, i in zip(res, imgs, idxs):
            tr = tracker.update(r.boxes.cpu().numpy(), img)
            k = state["k"]; state["k"] += 1
            if len(tr) == 0:
                continue
            idx = tr[:, -1].astype(int)
            for row in tr:
                rows.append((i, int(row[4]), *(row[:4] * sc), float(row[5]), 0.0))
            if k % EMB_EVERY == 0:
                polys = r.masks.xy if r.masks is not None else None      # 多边形只在取外观特征的帧上算
                for row, j in zip(tr, idx):
                    cr = masked_crop(img, polys[j] if polys is not None else None, row[:4])
                    if cr is not None:
                        pend.append(cr); erows.append((i, int(row[4])))
                if len(pend) >= 64:
                    embs.append(emb(pend)); pend = []

    with av.open(item["path"]) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        if DECODE_THREADS > 0:
            st.codec_context.thread_count = DECODE_THREADS
        fps = float(st.average_rate)
        step = max(1, int(round(fps / 30)))
        H, W = st.codec_context.height, st.codec_context.width
        sc = W / WORK_W if W > WORK_W else 1.0
        ww, hh = int(round(W / sc)), int(round(H / sc / 2)) * 2
        n = 0
        imgs, idxs = [], []
        for i, fr in enumerate(c.decode(st)):
            n = i + 1
            if i % step:
                continue
            imgs.append(fr.to_ndarray(format="bgr24", width=ww, height=hh)); idxs.append(i)
            if len(imgs) == batch:
                flush(imgs, idxs); imgs, idxs = [], []
                if max_seconds and time.time() - t0 > max_seconds:
                    break
        flush(imgs, idxs)
        if pend:
            embs.append(emb(pend))
    k = state["k"]
    R = np.array(rows, dtype=np.float64).reshape(-1, 8)
    E = np.array(erows, dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(out, fps=fps, step=step, size=np.array([H, W]), n_src=n, processed=k,
                        det_f=R[:, 0].astype(np.int32), det_tid=R[:, 1].astype(np.int32), det_box=R[:, 2:6].astype(np.float32),
                        det_conf=R[:, 6].astype(np.float16),
                        emb_f=E[:, 0].astype(np.int32), emb_tid=E[:, 1].astype(np.int32),
                        emb=np.concatenate(embs) if embs else np.zeros((0, 512), np.float16))
    dt = time.time() - t0
    return {"frames": k, "sec": dt, "fps": k / max(dt, 1e-6), "tracks": int(len(np.unique(R[:, 1]))) if len(R) else 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--groups", default="patient_ap,patient_lat,normal_ap,normal_lat")
    ap.add_argument("--weights", default="/work/1/SKIING/chenkaixu/pydeps/yolo/yolov8m-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-seconds", type=float, default=None, help="测速用:每段视频最多跑这么多秒")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    import cv2
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1); torch.set_num_threads(2)
    items = [x for x in json.load(open(args.manifest)) if x["group"] in args.groups.split(",")]
    items.sort(key=lambda x: -(x["dur"] or 0))                      # 长的先跑,各 worker 负载更均衡
    mine = [x for i, x in enumerate(items) if i % args.nworkers == args.worker]
    if args.limit:
        mine = mine[: args.limit]
    out = Path(args.out) / "tracks"; out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    emb = Embedder(args.device)
    print(f"[worker {args.worker}/{args.nworkers}] pid {os.getpid()} 视频 {len(mine)}", flush=True)
    for x in mine:
        dst = out / f"{x['id']}.npz"
        if dst.exists() and not args.max_seconds:
            continue
        try:
            st = run_video(x, model, emb, dst if not args.max_seconds else Path(str(dst) + ".bench.npz"), args.imgsz, args.device, args.max_seconds, args.batch)
            print(f"[worker {args.worker}] {x['id']}: 处理帧 {st['frames']}, {st['sec']:.0f}s, {st['fps']:.1f} 帧/秒, 轨迹 {st['tracks']}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[worker {args.worker}] {x['id']}: 失败 {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"[worker {args.worker}] [done]", flush=True)


if __name__ == "__main__":
    main()
