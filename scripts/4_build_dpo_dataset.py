"""Build a torchtune-compatible DPO preference dataset from annotated audio/video & BVH pairs.

Each input folder in `--data-dirs` should contain an `annotations.json` file with entries:
  {"video_name": "clip.mp4", "best_bvh_path": "...", "worst_bvh_path": "...", "start_time": 0, "end_time": 4}
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import torch
from transformers import EncodecFeatureExtractor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.vq.casual_vqvae import get_causal_attn_PoolingMLP4_rvqvae_model
from process_zm_dataset import (
    hands_body_indices_feature_indices,
    lower_body_indices_feature_indices,
    preprocess_animation,
    upper_body_indices_feature_indices,
)
from refers.encodec.encodec.model import EncodecModel

DEFAULT_CKPT_LOWER = (
    "./ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_lower_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_65000.pth"
)
DEFAULT_CKPT_UPPER = (
    "./ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_upper_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_54000.pth"
)
DEFAULT_CKPT_HANDS = (
    "./ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_hands_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_60000.pth"
)


def _resolve_vq_checkpoint(explicit_path: Optional[str], default_path: str, body_part: str) -> str:
    if explicit_path is not None:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Specified {body_part} RVQ-VAE checkpoint not found: {explicit_path}")
        return explicit_path
    if os.path.exists(default_path):
        return default_path
    candidates = sorted(
        glob.glob(f"./output_bp_30fps_attn_pool_wandb/*_bp_{body_part}_*/net_best_fid.pth")
    )
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(
        f"Could not find {body_part} RVQ-VAE checkpoint at '{default_path}'. Pass --ckpt-{body_part} explicitly."
    )


def _token_list_to_str(tokens: List[int], kind: str) -> str:
    if kind == "audio":
        return "".join([f"<|audio_{t:04d}|>" for t in tokens])
    if kind == "motion":
        return "".join([f"<|motion_{t:04d}|>" for t in tokens])
    raise ValueError(f"Unknown token kind: {kind}")


@torch.inference_mode()
def encode_audio_tokens_from_media(
    media_path: str,
    *,
    feature_extractor: EncodecFeatureExtractor,
    audio_tokenizer: EncodecModel,
    device: torch.device,
    clip_duration_s: float = 4.0,
    n_q: int = 2,
    audio_codebook_num: int = 1024,
) -> List[int]:
    sr = feature_extractor.sampling_rate
    target_samples = int(round(sr * clip_duration_s))
    wav, _ = librosa.load(media_path, sr=sr, mono=True)
    if wav.ndim != 1:
        wav = wav.reshape(-1)

    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
    elif len(wav) > target_samples:
        wav = wav[:target_samples]

    inputs = feature_extractor(raw_audio=wav, sampling_rate=sr, return_tensors="pt")
    encoded = audio_tokenizer.encode(inputs["input_values"].to(device))[0][0]
    tokens = encoded.squeeze()[:n_q].transpose(0, 1).contiguous().view(-1).tolist()
    for idx in range(len(tokens)):
        q = idx % n_q
        tokens[idx] = int(tokens[idx]) + audio_codebook_num * q
    return tokens


@torch.inference_mode()
def _encode_one_body_motion(
    pose_segment: np.ndarray,
    *,
    indices: List[int],
    tokenizer_model: Any,
    pose_mean: np.ndarray,
    pose_std: np.ndarray,
    device: torch.device,
) -> List[int]:
    tar_pose = (torch.from_numpy(pose_segment).float() - torch.from_numpy(pose_mean).float()) / torch.from_numpy(
        pose_std
    ).float()
    body_pose = tar_pose.to(device).float()[:, indices].unsqueeze(0)
    codes = tokenizer_model.encode(body_pose)[0].squeeze().detach().cpu().flatten().tolist()
    return [int(x) for x in codes]


def _offset_rvq_tokens(tokens: List[int], *, rvq_layer_num: int, base_offset: int, nb_code: int) -> List[int]:
    return [int(t) + nb_code * (idx % rvq_layer_num) + base_offset for idx, t in enumerate(tokens)]


def _interleave_three_bodies(lower: List[int], upper: List[int], hands: List[int], *, rvq_layer_num: int) -> List[int]:
    n_steps = min(len(lower), len(upper), len(hands)) // rvq_layer_num
    out: List[int] = []
    for i in range(n_steps):
        out.extend(lower[i * rvq_layer_num : (i + 1) * rvq_layer_num])
        out.extend(upper[i * rvq_layer_num : (i + 1) * rvq_layer_num])
        out.extend(hands[i * rvq_layer_num : (i + 1) * rvq_layer_num])
    return out


@torch.inference_mode()
def encode_motion_tokens_from_bvh_segment(
    bvh_path: str,
    *,
    start_time_s: float,
    end_time_s: float,
    fps: int,
    bvh_load_fps: int,
    pose_mean: np.ndarray,
    pose_std: np.ndarray,
    motion_tokenizer_lower: Any,
    motion_tokenizer_upper: Any,
    motion_tokenizer_hands: Any,
    device: torch.device,
    rvq_layer_num: int = 6,
    nb_code: int = 512,
) -> List[int]:
    pose, _, _, _, _ = preprocess_animation(bvh_path, fps=bvh_load_fps)
    start_f = max(0, int(round(start_time_s * fps)))
    end_f = min(int(round(end_time_s * fps)), pose.shape[0])
    if end_f <= start_f + 1:
        raise ValueError(f"Motion segment too short after cropping: {bvh_path} [{start_f}, {end_f})")

    pose_segment = pose[start_f:end_f]
    lower_raw = _encode_one_body_motion(
        pose_segment,
        indices=lower_body_indices_feature_indices,
        tokenizer_model=motion_tokenizer_lower,
        pose_mean=pose_mean,
        pose_std=pose_std,
        device=device,
    )
    upper_raw = _encode_one_body_motion(
        pose_segment,
        indices=upper_body_indices_feature_indices,
        tokenizer_model=motion_tokenizer_upper,
        pose_mean=pose_mean,
        pose_std=pose_std,
        device=device,
    )
    hands_raw = _encode_one_body_motion(
        pose_segment,
        indices=hands_body_indices_feature_indices,
        tokenizer_model=motion_tokenizer_hands,
        pose_mean=pose_mean,
        pose_std=pose_std,
        device=device,
    )

    lower = _offset_rvq_tokens(lower_raw, rvq_layer_num=rvq_layer_num, base_offset=0, nb_code=nb_code)
    upper = _offset_rvq_tokens(
        upper_raw, rvq_layer_num=rvq_layer_num, base_offset=nb_code * rvq_layer_num, nb_code=nb_code
    )
    hands = _offset_rvq_tokens(
        hands_raw, rvq_layer_num=rvq_layer_num, base_offset=nb_code * rvq_layer_num * 2, nb_code=nb_code
    )
    return _interleave_three_bodies(lower, upper, hands, rvq_layer_num=rvq_layer_num)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build a torchtune DPO preference JSON dataset from annotated clip directories."
    )
    ap.add_argument(
        "--data-dirs",
        nargs="+",
        required=True,
        help="One or more directories each containing annotations.json, media clips, and candidate BVH files.",
    )
    ap.add_argument(
        "--output-json",
        type=str,
        default="./datasets/dpo/dpo_preference_encodec2_rvq512.json",
        help="Output path for the preference dataset JSON.",
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument(
        "--bvh-load-fps",
        type=int,
        default=60,
        help="FPS passed to preprocess_animation (60 avoids subsampling 30fps BVHs saved with 1/60 header).",
    )
    ap.add_argument("--n-q", type=int, default=2)
    ap.add_argument("--audio-codebook-num", type=int, default=1024)
    ap.add_argument("--rvq-layer-num", type=int, default=6)
    ap.add_argument("--nb-code", type=int, default=None)
    ap.add_argument("--mean-std-path", type=str, default="./stats/body_mean_std_30fps.npy")
    ap.add_argument("--ckpt-lower", type=str, default=None)
    ap.add_argument("--ckpt-upper", type=str, default=None)
    ap.add_argument("--ckpt-hands", type=str, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    mean, std = np.load(args.mean_std_path)
    std = std + 1e-10

    ckpt_lower = _resolve_vq_checkpoint(args.ckpt_lower, DEFAULT_CKPT_LOWER, "lower")
    ckpt_upper = _resolve_vq_checkpoint(args.ckpt_upper, DEFAULT_CKPT_UPPER, "upper")
    ckpt_hands = _resolve_vq_checkpoint(args.ckpt_hands, DEFAULT_CKPT_HANDS, "hands")

    if args.nb_code is not None:
        nb_code = args.nb_code
    else:
        m = re.search(r"nb-code_(\d+)", ckpt_lower)
        nb_code = int(m.group(1)) if m else 512

    feature_extractor = EncodecFeatureExtractor()
    audio_tokenizer = EncodecModel.encodec_model_24khz().eval().to(device)

    motion_tokenizer_lower = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_lower,
        dim_pose=len(lower_body_indices_feature_indices),
        rvq_layer_num=args.rvq_layer_num,
        nb_code=nb_code,
    ).to(device).eval()
    motion_tokenizer_upper = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_upper,
        dim_pose=len(upper_body_indices_feature_indices),
        rvq_layer_num=args.rvq_layer_num,
        nb_code=nb_code,
    ).to(device).eval()
    motion_tokenizer_hands = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_hands,
        dim_pose=len(hands_body_indices_feature_indices),
        rvq_layer_num=args.rvq_layer_num,
        nb_code=nb_code,
    ).to(device).eval()

    out: List[Dict[str, Any]] = []
    skipped = 0

    for data_dir in args.data_dirs:
        ann_path = os.path.join(data_dir, "annotations.json")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"annotations.json not found in {data_dir}")
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        for row in ann:
            video_name = row["video_name"]
            best_bvh = row.get("best_bvh_path")
            worst_bvh = row.get("worst_bvh_path")
            if best_bvh is None or worst_bvh is None:
                skipped += 1
                continue

            video_path = os.path.join(data_dir, video_name)
            best_bvh_path = os.path.join(data_dir, best_bvh)
            worst_bvh_path = os.path.join(data_dir, worst_bvh)
            if not (os.path.exists(video_path) and os.path.exists(best_bvh_path) and os.path.exists(worst_bvh_path)):
                skipped += 1
                continue

            start_time = float(row.get("start_time", 0.0))
            end_time = float(row.get("end_time", 0.0))
            if end_time <= start_time:
                skipped += 1
                continue

            try:
                audio_tokens = encode_audio_tokens_from_media(
                    video_path,
                    feature_extractor=feature_extractor,
                    audio_tokenizer=audio_tokenizer,
                    device=device,
                    clip_duration_s=end_time - start_time,
                    n_q=args.n_q,
                    audio_codebook_num=args.audio_codebook_num,
                )
                chosen_motion = encode_motion_tokens_from_bvh_segment(
                    best_bvh_path,
                    start_time_s=start_time,
                    end_time_s=end_time,
                    fps=args.fps,
                    bvh_load_fps=args.bvh_load_fps,
                    pose_mean=mean,
                    pose_std=std,
                    motion_tokenizer_lower=motion_tokenizer_lower,
                    motion_tokenizer_upper=motion_tokenizer_upper,
                    motion_tokenizer_hands=motion_tokenizer_hands,
                    device=device,
                    rvq_layer_num=args.rvq_layer_num,
                    nb_code=nb_code,
                )
                rejected_motion = encode_motion_tokens_from_bvh_segment(
                    worst_bvh_path,
                    start_time_s=start_time,
                    end_time_s=end_time,
                    fps=args.fps,
                    bvh_load_fps=args.bvh_load_fps,
                    pose_mean=mean,
                    pose_std=std,
                    motion_tokenizer_lower=motion_tokenizer_lower,
                    motion_tokenizer_upper=motion_tokenizer_upper,
                    motion_tokenizer_hands=motion_tokenizer_hands,
                    device=device,
                    rvq_layer_num=args.rvq_layer_num,
                    nb_code=nb_code,
                )
            except Exception:
                skipped += 1
                continue

            prompt = _token_list_to_str(audio_tokens, "audio")
            chosen = _token_list_to_str(chosen_motion, "motion")
            rejected = _token_list_to_str(rejected_motion, "motion")

            out.append(
                {
                    "chosen_conversations": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": chosen},
                    ],
                    "rejected_conversations": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": rejected},
                    ],
                    "meta": {
                        "source_dir": os.path.basename(os.path.normpath(data_dir)),
                        "video_name": video_name,
                        "start_time": start_time,
                        "end_time": end_time,
                        "best_bvh_path": best_bvh,
                        "worst_bvh_path": worst_bvh,
                    },
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(out)} preference pairs to: {args.output_json} (skipped: {skipped})")


if __name__ == "__main__":
    main()
