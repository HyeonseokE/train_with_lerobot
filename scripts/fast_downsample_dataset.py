#!/usr/bin/env python
"""Fast dataset downsampler — ffmpeg + pandas 직접 조작.

느린 path 의 병목:
  src[gi] 프레임 decode → PNG 저장 → AV1 재인코딩
빠른 path:
  1) ffmpeg 로 source mp4 → 10fps mp4 직접 변환 (PNG 경유 없음)
  2) pandas 로 parquet row 필터링
  3) meta 는 lerobot LeRobotDataset 로 로드해서 재계산

정렬 보장: video 와 parquet 모두 동일한 "per-episode index % stride == 0" 규칙 적용.
"""

import argparse
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src_repo_id", required=True)
    p.add_argument("--tgt_repo_id", required=True)
    p.add_argument("--src_fps", type=int, required=True)
    p.add_argument("--tgt_fps", type=int, required=True)
    p.add_argument("--push_to_hub", type=lambda s: s.lower() == "true", default=False)
    p.add_argument("--tgt_root", type=str, default=None)
    p.add_argument("--vcodec", type=str, default="libsvtav1")
    return p.parse_args()


def run_ffmpeg(cmd):
    """ffmpeg 실행. 실패 시 stderr 출력 후 raise."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log.error("ffmpeg failed: %s", " ".join(cmd))
        log.error(res.stderr[-2000:])
        raise RuntimeError(f"ffmpeg exit {res.returncode}")


def main():
    args = parse_args()
    if args.src_fps % args.tgt_fps != 0:
        raise ValueError(f"src_fps ({args.src_fps}) must be divisible by tgt_fps ({args.tgt_fps})")
    stride = args.src_fps // args.tgt_fps
    log.info("Fast downsample %d -> %d fps (stride=%d)", args.src_fps, args.tgt_fps, stride)

    # ---- src dataset 로드 (로컬 캐시 사용) ----
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME

    src = LeRobotDataset(args.src_repo_id)
    if src.meta.fps != args.src_fps:
        raise ValueError(f"src fps={src.meta.fps} != --src_fps={args.src_fps}")
    src_root = src.root
    log.info("src root: %s  episodes=%d  frames=%d", src_root, src.num_episodes, src.num_frames)

    # ---- tgt 디렉토리 준비 ----
    tgt_root = Path(args.tgt_root) if args.tgt_root else Path(HF_LEROBOT_HOME) / args.tgt_repo_id
    if tgt_root.exists():
        log.warning("tgt exists, removing: %s", tgt_root)
        shutil.rmtree(tgt_root)
    tgt_root.mkdir(parents=True, exist_ok=True)

    # ---- src 메타 로드 ----
    src_info = json.loads((src_root / "meta/info.json").read_text())
    video_keys = [k for k, v in src_info["features"].items() if v["dtype"] == "video"]
    log.info("video keys: %s", video_keys)

    # episodes meta 는 parquet 여러 파일로 쪼개져 있을 수 있음
    ep_parquets = sorted((src_root / "meta/episodes").rglob("*.parquet"))
    episodes_df = pd.concat([pd.read_parquet(p) for p in ep_parquets], ignore_index=True)
    episodes_df = episodes_df.sort_values("episode_index").reset_index(drop=True)
    log.info("episodes meta rows: %d", len(episodes_df))

    t0 = time.perf_counter()

    # ---- STEP 1: 비디오 — 에피소드별 ffmpeg (trim + select + setpts) ----
    # 각 에피소드의 video chunk 파일에서 [from_ts, to_ts] 구간을 잘라 stride 적용.
    # 결과는 per-episode tmp mp4. 마지막에 chunk 로 concat.
    tmp_video_dir = tgt_root / "_tmp_videos"
    tmp_video_dir.mkdir(exist_ok=True)

    # (video_key, chunk_index, file_index) -> list of (ep_order, tmp_mp4)
    # 나중에 concat 할 때 에피소드 순서대로
    ep_video_tmps: dict[str, list] = {vk: [] for vk in video_keys}

    for _, ep in episodes_df.iterrows():
        ep_idx = int(ep["episode_index"])
        for vk in video_keys:
            ci = int(ep[f"videos/{vk}/chunk_index"])
            fi = int(ep[f"videos/{vk}/file_index"])
            from_ts = float(ep[f"videos/{vk}/from_timestamp"])
            to_ts = float(ep[f"videos/{vk}/to_timestamp"])
            src_mp4 = src_root / "videos" / vk / f"chunk-{ci:03d}" / f"file-{fi:03d}.mp4"
            tmp_mp4 = tmp_video_dir / f"{vk.replace('.', '_')}_ep{ep_idx:04d}.mp4"

            # trim 을 비디오 프레임 인덱스로 정확히 하려면 -ss 를 -i 뒤에 두고
            # select 로 추가 필터. 여기선 -ss/-to 를 -i 앞에 둬서 빠른 seek 사용.
            # 정확도: AV1 은 keyframe-aligned seek 가 아닐 수 있으므로 select 로 세밀 조정.
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                "-ss", f"{from_ts:.6f}",
                "-to", f"{to_ts:.6f}",
                "-i", str(src_mp4),
                "-vf", f"select='not(mod(n\\,{stride}))',setpts=N/{args.tgt_fps}/TB",
                "-r", str(args.tgt_fps),
                "-c:v", args.vcodec,
                "-an",
                str(tmp_mp4),
            ]
            run_ffmpeg(cmd)
            ep_video_tmps[vk].append((ep_idx, tmp_mp4))
        if ep_idx % 5 == 0:
            log.info("ffmpeg processed ep %d / %d", ep_idx, len(episodes_df) - 1)

    elapsed_video = time.perf_counter() - t0
    log.info("STEP 1 (video ffmpeg) done in %.1fs", elapsed_video)

    # ---- STEP 2: 에피소드별 tmp mp4 들을 chunk 단위로 concat ----
    # src 의 비디오 chunk 구조를 그대로 따라감 (같은 (chunk_index, file_index) 에 모으기)
    t1 = time.perf_counter()
    video_chunk_layout: dict[tuple[str, int, int], list] = {}
    for _, ep in episodes_df.iterrows():
        ep_idx = int(ep["episode_index"])
        for vk in video_keys:
            ci = int(ep[f"videos/{vk}/chunk_index"])
            fi = int(ep[f"videos/{vk}/file_index"])
            tmp_mp4 = tmp_video_dir / f"{vk.replace('.', '_')}_ep{ep_idx:04d}.mp4"
            video_chunk_layout.setdefault((vk, ci, fi), []).append(tmp_mp4)

    # 각 chunk 에 대해 concat demuxer 사용 (stream copy, 매우 빠름)
    for (vk, ci, fi), tmp_list in video_chunk_layout.items():
        out_chunk_mp4 = tgt_root / "videos" / vk / f"chunk-{ci:03d}" / f"file-{fi:03d}.mp4"
        out_chunk_mp4.parent.mkdir(parents=True, exist_ok=True)
        concat_list = tmp_video_dir / f"concat_{vk.replace('.', '_')}_c{ci}_f{fi}.txt"
        concat_list.write_text("\n".join(f"file '{p}'" for p in tmp_list))
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",  # 재인코딩 없음
            str(out_chunk_mp4),
        ]
        run_ffmpeg(cmd)
    log.info("STEP 2 (video concat) done in %.1fs", time.perf_counter() - t1)

    # ---- STEP 3: data parquet 필터링 + 에피소드별 프레임 재번호 ----
    t2 = time.perf_counter()
    data_parquets = sorted((src_root / "data").rglob("*.parquet"))

    # 한 번에 다 읽기 (크지 않음)
    all_data = pd.concat([pd.read_parquet(p) for p in data_parquets], ignore_index=True)
    log.info("src data total rows: %d", len(all_data))

    # 에피소드별 stride 필터: 원본 frame_index (에피소드 내 0..N-1) 기준
    kept = all_data[all_data["frame_index"] % stride == 0].copy()

    # 에피소드별로 frame_index 0..N-1 재번호, timestamp 재계산
    kept = kept.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    kept["frame_index"] = kept.groupby("episode_index").cumcount().astype("int64")
    kept["timestamp"] = (kept["frame_index"] / args.tgt_fps).astype("float32")
    kept["index"] = np.arange(len(kept), dtype="int64")
    log.info("tgt data total rows: %d", len(kept))

    # src 의 data chunk 구조를 따라 분할 저장
    # 각 에피소드는 src 의 (chunk_index, file_index) 를 그대로 유지
    ep_to_data_loc = {
        int(episodes_df["episode_index"][i]): (
            int(episodes_df["data/chunk_index"][i]),
            int(episodes_df["data/file_index"][i]),
        )
        for i in range(len(episodes_df))
    }
    kept["_data_chunk"] = kept["episode_index"].map(lambda e: ep_to_data_loc[e][0])
    kept["_data_file"] = kept["episode_index"].map(lambda e: ep_to_data_loc[e][1])

    for (ci, fi), grp in kept.groupby(["_data_chunk", "_data_file"]):
        out_pq = tgt_root / "data" / f"chunk-{ci:03d}" / f"file-{fi:03d}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        grp = grp.drop(columns=["_data_chunk", "_data_file"])
        grp.to_parquet(out_pq, index=False)
    log.info("STEP 3 (data parquet) done in %.1fs", time.perf_counter() - t2)

    # ---- STEP 4: 에피소드 메타 재계산 ----
    t3 = time.perf_counter()
    # 에피소드별로 새 length, dataset_from/to_index, 비디오 from/to_timestamp 계산
    new_episodes_rows = []
    cumulative = 0
    # 에피소드별로 chunk 내 비디오 누적 시간 추적 (각 chunk 별로 리셋)
    video_chunk_cursor: dict[tuple[str, int, int], float] = {}

    for _, ep in episodes_df.iterrows():
        ep_idx = int(ep["episode_index"])
        ep_len_new = int((kept["episode_index"] == ep_idx).sum())
        new_ep = ep.copy()
        new_ep["length"] = ep_len_new
        new_ep["dataset_from_index"] = cumulative
        new_ep["dataset_to_index"] = cumulative + ep_len_new
        cumulative += ep_len_new

        # 비디오 timestamp: 새 chunk 내에서 누적
        for vk in video_keys:
            ci = int(ep[f"videos/{vk}/chunk_index"])
            fi = int(ep[f"videos/{vk}/file_index"])
            key = (vk, ci, fi)
            cur = video_chunk_cursor.get(key, 0.0)
            ep_duration = ep_len_new / args.tgt_fps
            new_ep[f"videos/{vk}/from_timestamp"] = cur
            new_ep[f"videos/{vk}/to_timestamp"] = cur + ep_duration
            video_chunk_cursor[key] = cur + ep_duration

        new_episodes_rows.append(new_ep)

    new_episodes_df = pd.DataFrame(new_episodes_rows).reset_index(drop=True)

    # 원본 메타 episodes 의 (meta/episodes/chunk_index, file_index) 구조 그대로 저장
    ep_to_meta_loc = {
        int(episodes_df["episode_index"][i]): (
            int(episodes_df["meta/episodes/chunk_index"][i]),
            int(episodes_df["meta/episodes/file_index"][i]),
        )
        for i in range(len(episodes_df))
    }
    for (mci, mfi), grp_idx in new_episodes_df.groupby(
        new_episodes_df["episode_index"].map(lambda e: ep_to_meta_loc[e])
    ).groups.items():
        grp = new_episodes_df.loc[grp_idx]
        out_ep = tgt_root / "meta/episodes" / f"chunk-{mci:03d}" / f"file-{mfi:03d}.parquet"
        out_ep.parent.mkdir(parents=True, exist_ok=True)
        grp.to_parquet(out_ep, index=False)
    log.info("STEP 4 (episodes meta) done in %.1fs", time.perf_counter() - t3)

    # ---- STEP 5: tasks.parquet 복사, info.json 업데이트, stats.json 복사 ----
    shutil.copy(src_root / "meta/tasks.parquet", tgt_root / "meta/tasks.parquet")

    new_info = dict(src_info)
    new_info["fps"] = args.tgt_fps
    new_info["total_frames"] = int(len(kept))
    # total_episodes 는 동일, total_tasks 동일
    (tgt_root / "meta/info.json").write_text(json.dumps(new_info, indent=4))

    # stats.json: 일단 복사 (VISUAL=IDENTITY 라 이미지 stats 는 학습에 영향 X,
    # 숫자 feature stats 는 uniform subsample 이라 근사 유효)
    shutil.copy(src_root / "meta/stats.json", tgt_root / "meta/stats.json")

    # ---- STEP 6: 정리 ----
    shutil.rmtree(tgt_video_dir := tmp_video_dir)
    total_elapsed = time.perf_counter() - t0
    log.info("DONE in %.1fs  (tgt=%s  frames=%d  episodes=%d)",
             total_elapsed, tgt_root, new_info["total_frames"], src.num_episodes)

    # ---- STEP 7: 검증 로드 ----
    log.info("Validating by loading tgt dataset...")
    tgt_check = LeRobotDataset(args.tgt_repo_id, root=tgt_root)
    log.info("  fps=%d  episodes=%d  frames=%d",
             tgt_check.meta.fps, tgt_check.num_episodes, tgt_check.num_frames)
    f = tgt_check[0]
    log.info("  first frame: timestamp=%.4f (expected 0.0)", f["timestamp"].item())
    f2 = tgt_check[1]
    dt = f2["timestamp"].item() - f["timestamp"].item()
    log.info("  dt: %.4f (expected %.4f)", dt, 1 / args.tgt_fps)

    # ---- STEP 8: Hub push ----
    if args.push_to_hub:
        log.info("Pushing to hub: %s", args.tgt_repo_id)
        tgt_check.push_to_hub()
        from huggingface_hub import HfApi
        try:
            HfApi().create_tag(
                repo_id=args.tgt_repo_id, tag="v3.0", repo_type="dataset",
                tag_message="lerobot codebase_version v3.0",
            )
            log.info("Created tag v3.0")
        except Exception as e:
            log.warning("create_tag: %s", e)


if __name__ == "__main__":
    main()
