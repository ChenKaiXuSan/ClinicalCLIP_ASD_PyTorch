#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
File: run_sam3d_whole.py
Project: analysis/whole_video
Author: Kaixu Chen
-----
Comment:
长录像的 SAM 3D Body 三维骨骼:只对受试者(select_subject.py 选出的框)推理,帧率与跟踪一致(约 30 fps)。
相机内参每段视频用 MoGe-2 估一次(机位固定),之后各帧共用。代码与权重取自 Drive_Face_Mesh_PyTorch/SAM3Dbody,
在 sam_3d_body 环境里跑。为了把 GPU 用满,同一张卡上并行多个本进程(--worker / --nworkers 按帧数均衡分配视频)。

输出 <out>/sam3d/<id>.npz(紧凑格式,不存网格顶点与图像;网格可由 mhr_model_params / shape_params / scale_params 重建):
  frame_idx, box, ok, focal, kp3d (N,70,3), kp2d (N,70,2), joints (N,127,3), cam_t (N,3), global_rot (N,3),
  body_pose (N,133), hand_pose (N,108), scale (N,28), shape (N,45), mhr (N,204)

    python analysis/whole_video/run_sam3d_whole.py --manifest $M --out $OUT --worker 0 --nworkers 6
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FIELDS = {"kp3d": ("pred_keypoints_3d", (70, 3)), "kp2d": ("pred_keypoints_2d", (70, 2)), "joints": ("pred_joint_coords", (127, 3)),
          "cam_t": ("pred_cam_t", (3,)), "global_rot": ("global_rot", (3,)), "body_pose": ("body_pose_params", (133,)),
          "hand_pose": ("hand_pose_params", (108,)), "scale": ("scale_params", (28,)), "shape": ("shape_params", (45,)),
          "mhr": ("mhr_model_params", (204,))}


def subject_boxes(out: Path, vid: str, from_tracks: bool):
    if not from_tracks:
        z = np.load(out / "subject" / f"{vid}.npz")
        return z["frame_idx"].astype(int), z["box"].astype(np.float32)
    z = np.load(out / "tracks" / f"{vid}.npz")          # 测速用:每帧取面积最大的人
    f, b = z["det_f"], z["det_box"]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    best = {}
    for i in range(len(f)):
        if f[i] not in best or area[i] > area[best[f[i]]]:
            best[f[i]] = i
    idx = np.array(sorted(best.values()), dtype=int)
    return f[idx].astype(int), b[idx].astype(np.float32)


def balance(items, frames, n):
    """按帧数从大到小贪心分给最空的 worker。"""
    load = [0] * n; assign = [[] for _ in range(n)]
    for x, k in sorted(zip(items, frames), key=lambda t: -t[1]):
        w = int(np.argmin(load)); assign[w].append(x); load[w] += k
    return assign


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="patient_ap,normal_ap,normal_lat")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--code-root", default="/work/1/SKIING/chenkaixu/code/Drive_Face_Mesh_PyTorch")
    ap.add_argument("--ckpt-root", default="/work/1/SKIING/chenkaixu/ckpt/sam-3d-body-dinov3")
    ap.add_argument("--bench-frames", type=int, default=0, help="测速用:每段视频只推理这么多帧,框取自跟踪结果里最大的人")
    ap.add_argument("--exclude-review", action="store_true", help="跳过 subject_summary.json 里标记需复核的视频")
    ap.add_argument("--ids", default=None, help="只处理这些编号(逗号分隔)")
    args = ap.parse_args()
    sys.path.insert(0, args.code_root)
    import cv2
    import torch
    from SAM3Dbody.sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from SAM3Dbody.tools.build_fov_estimator import FOVEstimator

    out = Path(args.out); (out / "sam3d").mkdir(parents=True, exist_ok=True)
    bench = args.bench_frames > 0
    items = [x for x in json.load(open(args.manifest)) if x["group"] in args.groups.split(",")]
    src = "tracks" if bench else "subject"
    items = [x for x in items if (out / src / f"{x['id']}.npz").exists()]
    if args.exclude_review:
        summ = json.load(open(out / "subject_summary.json"))
        items = [x for x in items if not summ.get(x["id"], {}).get("review", False)]
    if args.ids:
        want_ids = set(args.ids.split(","))
        items = [x for x in items if x["id"] in want_ids]
    nfr = [len(subject_boxes(out, x["id"], bench)[0]) for x in items]
    mine = balance(items, nfr, args.nworkers)[args.worker]
    if bench:
        mine = mine[:1]
    model, cfg = load_sam_3d_body(f"{args.ckpt_root}/model.ckpt", device="cuda", mhr_path=f"{args.ckpt_root}/assets/mhr_model.pt")
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None, human_segmentor=None, fov_estimator=None)
    fov = FOVEstimator(name="moge2", device="cuda")
    print(f"[worker {args.worker}/{args.nworkers}] pid {os.getpid()} 视频 {len(mine)}, 帧 {sum(len(subject_boxes(out, x['id'], bench)[0]) for x in mine)}", flush=True)
    for x in mine:
        dst = out / "sam3d" / (f"{x['id']}.npz" if not bench else f"{x['id']}.bench.npz")
        if dst.exists() and not bench:
            continue
        fidx, boxes = subject_boxes(out, x["id"], bench)
        if bench:
            fidx, boxes = fidx[: args.bench_frames], boxes[: args.bench_frames]
        want = {int(f): j for j, f in enumerate(fidx)}
        N = len(fidx)
        res = {k: np.full((N, *shp), np.nan, np.float32) for k, (_, shp) in FIELDS.items()}
        ok = np.zeros(N, bool); cam_int, focal = None, np.nan
        t0 = time.time()
        try:
            cap = cv2.VideoCapture(x["path"])      # sam_3d_body 环境没有 PyAV;帧序号与跟踪时一样按解码顺序计数
            last = int(fidx[-1]) if N else -1
            i = -1
            while i < last:
                if not cap.grab():
                    break
                i += 1
                j = want.get(i)
                if j is None:
                    continue
                okr, bgr = cap.retrieve()
                if not okr:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if cam_int is None:
                    cam_int = torch.as_tensor(np.asarray(fov.get_cam_intrinsics(rgb)), dtype=torch.float32)
                    focal = float(cam_int[0, 1, 1])
                with contextlib.redirect_stdout(io.StringIO()):
                    outs = est.process_one_image(img=rgb, bboxes=boxes[j][None], cam_int=cam_int)
                if outs:
                    o = outs[0]
                    for k, (name, _) in FIELDS.items():
                        res[k][j] = np.asarray(o[name], dtype=np.float32).reshape(res[k][j].shape)
                    ok[j] = True
            cap.release()
            np.savez_compressed(dst, frame_idx=fidx.astype(np.int32), box=boxes, ok=ok, focal=focal, fps=x["fps"], **res)
            dt = time.time() - t0
            print(f"[worker {args.worker}] {x['id']}: 帧 {N}, 成功 {ok.sum()}, 焦距 {focal:.0f}px, {dt:.0f}s, {N / max(dt, 1e-6):.2f} 帧/秒", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[worker {args.worker}] {x['id']}: 失败 {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"[worker {args.worker}] [done]", flush=True)


if __name__ == "__main__":
    main()
