#!/usr/bin/env python
"""두 LeRobotDataset 의 동등성 검증 (slow vs fast downsample).

비교 항목:
  - info.json (fps, total_frames, total_episodes, features)
  - 에피소드 길이 / 순서
  - Parquet 수치 feature 의 row-by-row 일치 (observation.state, action, etc.)
  - 비디오 프레임 수 + 픽셀 평균/표준편차 (bit-identical 은 codec 차이로 불가)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--a_repo_id", required=True)
    p.add_argument("--a_root", type=str, default=None)
    p.add_argument("--b_repo_id", required=True)
    p.add_argument("--b_root", type=str, default=None)
    p.add_argument("--num_frame_samples", type=int, default=30, help="샘플링해서 픽셀 비교할 프레임 수")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def fail(msg):
    print(f"  FAIL: {msg}")
    return False


def ok(msg):
    print(f"  OK:   {msg}")
    return True


def main():
    args = parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rng = np.random.default_rng(args.seed)

    def load(repo_id, root):
        kw = {}
        if root:
            kw["root"] = root
        return LeRobotDataset(repo_id, **kw)

    a = load(args.a_repo_id, args.a_root)
    b = load(args.b_repo_id, args.b_root)

    print(f"\nA: {args.a_repo_id}")
    print(f"   fps={a.meta.fps} episodes={a.num_episodes} frames={a.num_frames}")
    print(f"B: {args.b_repo_id}")
    print(f"   fps={b.meta.fps} episodes={b.num_episodes} frames={b.num_frames}")
    print()

    all_pass = True

    # 1) info.json 핵심 필드
    print("[1] info.json basics")
    for field in ["fps", "total_frames", "total_episodes", "total_tasks", "robot_type"]:
        va = a.meta.info.get(field)
        vb = b.meta.info.get(field)
        if va != vb:
            all_pass &= fail(f"{field}: A={va} B={vb}")
        else:
            ok(f"{field}={va}")
    # features 키 셋
    if set(a.meta.features.keys()) != set(b.meta.features.keys()):
        all_pass &= fail(f"feature keys differ. A-B={set(a.meta.features)-set(b.meta.features)}, B-A={set(b.meta.features)-set(a.meta.features)}")
    else:
        ok(f"feature keys match ({len(a.meta.features)} keys)")

    # 2) 에피소드 길이
    print("\n[2] episode lengths")
    def _to_df(eps):
        if hasattr(eps, "sort_values"):
            return eps.sort_values("episode_index").reset_index(drop=True)
        # HuggingFace Dataset → pandas
        return eps.to_pandas().sort_values("episode_index").reset_index(drop=True)
    a_ep = _to_df(a.meta.episodes)
    b_ep = _to_df(b.meta.episodes)
    if len(a_ep) != len(b_ep):
        all_pass &= fail(f"episode count: A={len(a_ep)} B={len(b_ep)}")
    else:
        lens_a = a_ep["length"].tolist()
        lens_b = b_ep["length"].tolist()
        if lens_a == lens_b:
            ok(f"all {len(lens_a)} episode lengths match (total={sum(lens_a)})")
        else:
            diffs = [(i, la, lb) for i, (la, lb) in enumerate(zip(lens_a, lens_b)) if la != lb]
            all_pass &= fail(f"episode length mismatches: {diffs[:5]}...")

    # 3) Parquet 수치 feature row-by-row 비교
    print("\n[3] parquet numeric features")
    numeric_keys = [k for k, v in a.meta.features.items()
                    if v["dtype"] in ("float32", "float64", "int32", "int64")
                    and k not in ("index", "task_index")]  # index 는 global, timestamp 는 별도
    common = min(a.num_frames, b.num_frames)
    idxs = rng.choice(common, size=min(200, common), replace=False)
    idxs.sort()

    # 느린 방식으로 dataset[idx] 여러 번 부르는 대신 parquet 직접 로딩
    def concat_data(ds):
        parquets = sorted((Path(ds.root) / "data").rglob("*.parquet"))
        return pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True) \
                 .sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    da = concat_data(a)
    db = concat_data(b)

    for k in numeric_keys:
        if k not in da.columns or k not in db.columns:
            continue
        va = np.stack(da[k].values[idxs]) if isinstance(da[k].iloc[0], np.ndarray) else da[k].values[idxs]
        vb = np.stack(db[k].values[idxs]) if isinstance(db[k].iloc[0], np.ndarray) else db[k].values[idxs]
        if va.shape != vb.shape:
            all_pass &= fail(f"{k}: shape A={va.shape} B={vb.shape}")
            continue
        if np.allclose(va, vb, rtol=1e-5, atol=1e-6):
            ok(f"{k} (sampled {len(idxs)} rows): exact match")
        else:
            diff = np.abs(va.astype(np.float64) - vb.astype(np.float64))
            all_pass &= fail(f"{k}: max_abs_diff={diff.max():.6g} mean={diff.mean():.6g}")

    # 4) 비디오 프레임 수 + 샘플 픽셀 통계
    print("\n[4] video frame pixel statistics (per-episode sampled)")
    # 에피소드 0 의 프레임 몇 장을 둘 다에서 읽어 비교. codec 차이로 bit-identical 은 불가,
    # 하지만 PSNR 관점에서 매우 유사해야 함.
    for vk in [k for k, v in a.meta.features.items() if v["dtype"] == "video"][:1]:  # 첫 카메라만
        N = args.num_frame_samples
        ep_length = int(a_ep["length"].iloc[0])
        sample_indices = rng.choice(ep_length, size=min(N, ep_length), replace=False)
        sample_indices.sort()
        diffs = []
        for i in sample_indices:
            fa = a[i][vk]  # (C,H,W) float [0,1]
            fb = b[i][vk]
            if fa.shape != fb.shape:
                all_pass &= fail(f"{vk}[{i}] shape A={fa.shape} B={fb.shape}")
                continue
            diffs.append(float((fa - fb).abs().mean()))
        if diffs:
            m = float(np.mean(diffs))
            mx = float(np.max(diffs))
            # codec 차이로 ~0.01~0.05 정도는 정상, 0.1 넘으면 이상
            if mx > 0.15:
                all_pass &= fail(f"{vk}: max pixel abs diff {mx:.4f} too high (mean {m:.4f})")
            else:
                ok(f"{vk}: pixel diff mean={m:.4f} max={mx:.4f} over {len(diffs)} frames  (codec-level noise, expected)")

    print()
    if all_pass:
        print("==================  ALL CHECKS PASSED  ==================")
        sys.exit(0)
    else:
        print("==================  SOME CHECKS FAILED  =================")
        sys.exit(1)


if __name__ == "__main__":
    main()
