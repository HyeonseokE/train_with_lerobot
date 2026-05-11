#!/usr/bin/env python
"""SmolVLA offline inference: 학습된 체크포인트로 데이터셋의 observation → action 예측.

Ground truth action 과 비교하여 MSE/L1/cosine similarity 를 출력하고,
결과를 JSON + CSV 로 저장한다.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="SmolVLA offline inference")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="pretrained_model 디렉토리 경로 (예: outputs/train/.../checkpoints/last/pretrained_model)")
    p.add_argument("--dataset_repo_id", type=str, default="skkuprism/test_pick_red_place_blue_50epi")
    p.add_argument("--rename_map", type=str, default='{"observation.images.left_wrist":"observation.images.camera1","observation.images.top":"observation.images.camera2"}')
    p.add_argument("--episodes", type=int, nargs="*", default=None, help="추론할 episode 번호 (미지정 시 전체)")
    p.add_argument("--num_samples", type=int, default=500, help="최대 추론 프레임 수")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output_dir", type=str, default=None, help="결과 저장 디렉토리 (미지정 시 checkpoint 옆)")
    p.add_argument("--seed", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ---- 출력 디렉토리 ----
    ckpt_path = Path(args.checkpoint)
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = ckpt_path.parent.parent.parent / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- rename_map 파싱 ----
    rename_map = json.loads(args.rename_map) if args.rename_map else {}

    # ---- 데이터셋 로드 ----
    log.info("Loading dataset: %s", args.dataset_repo_id)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        episodes=args.episodes,
    )
    log.info("  frames=%d  episodes=%d", dataset.num_frames, dataset.num_episodes)

    # ---- Policy 로드 ----
    log.info("Loading policy from: %s", ckpt_path)
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    policy_cfg_path = ckpt_path / "config.json"
    with open(policy_cfg_path) as f:
        policy_cfg_dict = json.load(f)

    from lerobot.configs.policies import PreTrainedConfig
    policy_cfg = PreTrainedConfig.from_pretrained(str(ckpt_path))
    policy_cfg.pretrained_path = str(ckpt_path)

    policy = make_policy(
        cfg=policy_cfg,
        ds_meta=dataset.meta,
        rename_map=rename_map,
    )
    policy.eval()
    policy.to(device)
    log.info("  type=%s  params=%d", policy_cfg_dict.get("type"), sum(p.numel() for p in policy.parameters()))

    # ---- Preprocessor / Postprocessor ----
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(ckpt_path),
        preprocessor_overrides={
            "device_processor": {"device": device.type},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy_cfg.input_features, **policy_cfg.output_features},
                "norm_map": policy_cfg.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": rename_map},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy_cfg.output_features,
                "norm_map": policy_cfg.normalization_mapping,
            },
        },
    )

    # ---- DataLoader ----
    num_samples = min(args.num_samples, dataset.num_frames)
    # 랜덤 서브셋 인덱스
    indices = torch.randperm(dataset.num_frames)[:num_samples].tolist()
    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    # ---- 추론 ----
    log.info("Running inference on %d frames (batch_size=%d) ...", num_samples, args.batch_size)
    all_pred_actions = []
    all_gt_actions = []
    total_time = 0.0

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Inference", unit="batch"):
            # ground truth action 추출 (normalize 전)
            gt_action = batch["action"].clone()  # [B, action_dim]

            # preprocessor 적용
            batch = preprocessor(batch)

            t0 = time.perf_counter()
            # policy.select_action 은 단일 샘플 용. forward 로 배치 처리.
            pred_action = policy.select_action(batch)
            total_time += time.perf_counter() - t0

            # postprocessor 적용
            pred_action = postprocessor(pred_action)

            # 결과 수집
            if isinstance(pred_action, dict):
                pred_action = pred_action["action"]
            pred_np = pred_action.cpu().numpy()
            gt_np = gt_action.cpu().numpy()

            all_pred_actions.append(pred_np)
            all_gt_actions.append(gt_np)

    all_pred = np.concatenate(all_pred_actions, axis=0)  # [N, chunk_size, action_dim] or [N, action_dim]
    all_gt = np.concatenate(all_gt_actions, axis=0)

    # chunk 출력이면 첫 스텝만 비교
    if all_pred.ndim == 3:
        all_pred_first = all_pred[:, 0, :]
    else:
        all_pred_first = all_pred
    if all_gt.ndim == 3:
        all_gt_first = all_gt[:, 0, :]
    else:
        all_gt_first = all_gt

    # ---- 메트릭 계산 ----
    diff = all_pred_first - all_gt_first
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    per_joint_mse = np.mean(diff ** 2, axis=0).tolist()
    per_joint_mae = np.mean(np.abs(diff), axis=0).tolist()

    # cosine similarity
    dot = np.sum(all_pred_first * all_gt_first, axis=-1)
    norm_pred = np.linalg.norm(all_pred_first, axis=-1) + 1e-8
    norm_gt = np.linalg.norm(all_gt_first, axis=-1) + 1e-8
    cos_sim = float(np.mean(dot / (norm_pred * norm_gt)))

    fps = num_samples / total_time if total_time > 0 else 0

    # ---- 결과 출력 ----
    action_names = list(dataset.meta.features.get("action", {}).get("names", [f"joint_{i}" for i in range(all_gt_first.shape[-1])]))
    if not action_names or len(action_names) != all_gt_first.shape[-1]:
        action_names = [f"joint_{i}" for i in range(all_gt_first.shape[-1])]

    print("\n" + "=" * 50)
    print(" SmolVLA Inference Results")
    print("=" * 50)
    print(f"  checkpoint   : {ckpt_path}")
    print(f"  dataset      : {args.dataset_repo_id}")
    print(f"  num_samples  : {num_samples}")
    print(f"  inference fps: {fps:.1f}")
    print(f"\n  MSE (overall): {mse:.6f}")
    print(f"  MAE (overall): {mae:.6f}")
    print(f"  Cosine sim   : {cos_sim:.4f}")
    print(f"\n  Per-joint MSE / MAE:")
    for i, name in enumerate(action_names):
        print(f"    {name:20s}  MSE={per_joint_mse[i]:.6f}  MAE={per_joint_mae[i]:.6f}")
    print("=" * 50)

    # ---- 결과 저장 ----
    results = {
        "checkpoint": str(ckpt_path),
        "dataset": args.dataset_repo_id,
        "num_samples": num_samples,
        "inference_fps": round(fps, 1),
        "mse": mse,
        "mae": mae,
        "cosine_similarity": cos_sim,
        "per_joint_mse": {n: v for n, v in zip(action_names, per_joint_mse)},
        "per_joint_mae": {n: v for n, v in zip(action_names, per_joint_mae)},
    }
    results_path = out_dir / "inference_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Results saved to %s", results_path)

    # 예측 vs GT CSV 저장
    csv_path = out_dir / "predictions.csv"
    header = ",".join(
        [f"gt_{n}" for n in action_names] + [f"pred_{n}" for n in action_names]
    )
    combined = np.concatenate([all_gt_first, all_pred_first], axis=-1)
    np.savetxt(csv_path, combined, delimiter=",", header=header, comments="")
    log.info("Predictions saved to %s", csv_path)


if __name__ == "__main__":
    main()
