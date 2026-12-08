#!/usr/bin/env python3
"""Offline body motion generation from audio files (WAV / MP3 / FLAC / OGG).

Generates 30 fps BVH animations (`<name>/<name>_sample{k}.bvh`), beat-alignment metrics,
optional multi-sample 3D skeleton comparison videos (`<name>_all{N}_t{start}-{end}.mp4`),
and an `annotations.json` template ready for preference labeling in `scripts/4_build_dpo_dataset.py`.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

if "VLLM_DISABLE_TQDM" not in os.environ:
    os.environ["VLLM_DISABLE_TQDM"] = "1"

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from scipy.ndimage import gaussian_filter as G
from scipy.signal import argrelextrema
from transformers import EncodecFeatureExtractor
from vllm import LLM, SamplingParams

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.vq.casual_vqvae import get_causal_attn_PoolingMLP4_rvqvae_model
from process_zm_dataset import (
    forward_kinematics,
    hands_body_indices_feature_indices,
    lower_body_indices_feature_indices,
    repre_to_bvh,
    upper_body_indices_feature_indices,
)
from refers.encodec.encodec.model import EncodecModel
from rl.cyclic_logits_processor_bp import CyclicMotionTokenProcessorV1_BP
import utils.rotation_conversions as rc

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

COLORS = [
    "#2E86AB", "#E94F37", "#A23B72", "#F18F01",
    "#2CA58D", "#84BC9C", "#CBA328", "#7B2D8E",
    "#E63946", "#457B9D", "#1D3557", "#F4A261",
    "#2A9D8F", "#E9C46A", "#264653", "#9B2335",
]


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


def calculate_motion_beats_decel_peak(
    joint_positions: np.ndarray,
    smooth_sigma: float = 5.0,
) -> np.ndarray:
    if joint_positions.shape[0] < 3:
        return np.array([])
    velocity = joint_positions[1:] - joint_positions[:-1]
    speed = np.sqrt(np.sum(velocity**2, axis=2))
    kinetic_vel = G(np.mean(speed, axis=1), smooth_sigma)
    deceleration = G(np.clip(-(kinetic_vel[1:] - kinetic_vel[:-1]), 0, None), 3)
    if len(deceleration) < 3:
        return np.array([])
    return argrelextrema(deceleration, np.greater)[0] + 1


def load_audio_24k(audio_path: str, target_sr: int = 24000) -> Tuple[torch.Tensor, int]:
    waveform, sr = torchaudio.load(audio_path)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        sr = target_sr
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sr


def detect_beats_from_segment(
    audio_array: np.ndarray | torch.Tensor,
    sr: int = 24000,
    offset: float = 0.0,
    fps: int = 30,
) -> Tuple[np.ndarray, np.ndarray, float]:
    if isinstance(audio_array, torch.Tensor):
        audio_array = audio_array.numpy()
    if len(audio_array.shape) > 1:
        audio_array = audio_array[0]

    onset_env = librosa.onset.onset_strength(
        y=audio_array.astype(float),
        aggregate=np.median,
        sr=sr,
    )
    onset_tempo, onset_beats = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        units="time",
    )
    tempo = float(onset_tempo[0]) if hasattr(onset_tempo, "__len__") else float(onset_tempo)
    beat_times = onset_beats + offset
    beat_frames = np.rint(beat_times * fps).astype(int)
    return beat_times, beat_frames, tempo


def compute_beat_alignment(audio_beats: np.ndarray, motion_beats: np.ndarray, sigma: float = 3.0) -> float:
    if len(audio_beats) == 0 or len(motion_beats) == 0:
        return 0.0
    audio_beats = np.asarray(audio_beats)
    motion_beats = np.asarray(motion_beats)
    ba = sum(float(np.exp(-np.min((motion_beats - b) ** 2) / (2 * sigma**2))) for b in audio_beats)
    return ba / len(audio_beats)


def _get_grid_layout(n: int) -> Tuple[int, int]:
    if n == 1:
        return 1, 1
    if n == 2:
        return 1, 2
    if n <= 4:
        return 2, 2
    if n <= 6:
        return 2, 3
    if n <= 9:
        return 3, 3
    if n <= 12:
        return 3, 4
    if n <= 16:
        return 4, 4
    cols = math.ceil(math.sqrt(n))
    return math.ceil(n / cols), cols


def _draw_skeleton_on_ax_multi(
    ax,
    joints: np.ndarray,
    bone_connections: list,
    data_center: np.ndarray,
    data_range: float,
    title: str,
    color: str = "blue",
):
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlim([data_center[0] - data_range, data_center[0] + data_range])
    ax.set_ylim([data_center[1] - data_range, data_center[1] + data_range])
    ax.set_zlim([data_center[2] - data_range, data_center[2] + data_range])
    ax.view_init(elev=20, azim=-60)
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c=color, s=15, alpha=0.8, depthshade=True)
    for parent_idx, child_idx in bone_connections:
        ax.plot(
            [joints[parent_idx, 0], joints[child_idx, 0]],
            [joints[parent_idx, 1], joints[child_idx, 1]],
            [joints[parent_idx, 2], joints[child_idx, 2]],
            c=color,
            linewidth=1.5,
            alpha=0.9,
        )
    ax.set_xlabel("X", fontsize=8)
    ax.set_ylabel("Y", fontsize=8)
    ax.set_zlabel("Z", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_box_aspect([1, 1, 1])


def _render_single_frame_multi(args):
    (
        frame_idx,
        joints_list,
        bone_connections,
        data_center,
        data_range,
        seq_len,
        figsize,
        titles,
        temp_dir,
        metrics_list,
        camera_follow,
        grid_layout,
    ) = args

    n_samples = len(joints_list)
    rows, cols = grid_layout
    if camera_follow:
        root_pos = np.mean([joints[0] for joints in joints_list], axis=0)
        data_center = np.array([root_pos[0], root_pos[1], data_center[2]])

    fig = plt.figure(figsize=figsize, facecolor="white")
    for i in range(n_samples):
        joints = joints_list[i]
        title = titles[i] if i < len(titles) else f"Sample {i + 1}"
        metrics = metrics_list[i] if metrics_list and i < len(metrics_list) else None
        color = COLORS[i % len(COLORS)]
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        if metrics:
            metrics_str = ", ".join(f"{k}: {v:.3f}" for k, v in metrics.items())
            full_title = f"{title}\n{metrics_str}"
        else:
            full_title = title
        _draw_skeleton_on_ax_multi(
            ax, joints, bone_connections, data_center, data_range, full_title, color=color
        )

    fig.suptitle(f"Frame: {frame_idx}/{seq_len}", fontsize=14, y=0.98)
    plt.tight_layout()
    frame_path = os.path.join(temp_dir, f"frame_{frame_idx:06d}.png")
    plt.savefig(frame_path, dpi=100, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    return frame_idx


def visualize_multi_motion_with_audio(
    pos_3d_list,
    waveform,
    sr: int,
    parents: np.ndarray,
    save_path: str,
    fps: int = 30,
    figsize=None,
    titles=None,
    num_workers: int = 16,
    metrics_list=None,
    camera_follow: bool = False,
) -> str:
    n_samples = len(pos_3d_list)
    pos_3d_list_np = [
        p.detach().cpu().numpy() if isinstance(p, torch.Tensor) else p for p in pos_3d_list
    ]
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().numpy()
    if len(waveform.shape) > 1:
        waveform = waveform.squeeze()

    seq_len = min(len(pos) for pos in pos_3d_list_np)
    pos_3d_list_np = [pos[:seq_len] for pos in pos_3d_list_np]

    rows, cols = _get_grid_layout(n_samples)
    if figsize is None:
        figsize = (cols * 6, rows * 6)
    if titles is None:
        titles = [f"Sample {i + 1}" for i in range(n_samples)]
    if metrics_list is None:
        metrics_list = [None] * n_samples

    bone_connections = [(p, i) for i, p in enumerate(parents) if p != -1]
    all_data = np.concatenate(pos_3d_list_np, axis=0)
    data_min = all_data.min(axis=0).min(axis=0)
    data_max = all_data.max(axis=0).max(axis=0)
    data_center = (data_min + data_max) / 2
    data_range = max(float((data_max - data_min).max() / 2 * 0.6), 1e-3)

    temp_dir = tempfile.mkdtemp()
    try:
        render_args = [
            (
                frame_idx,
                [pos_3d_list_np[i][frame_idx] for i in range(n_samples)],
                bone_connections,
                data_center,
                data_range,
                seq_len,
                figsize,
                titles,
                temp_dir,
                metrics_list,
                camera_follow,
                (rows, cols),
            )
            for frame_idx in range(seq_len)
        ]

        if num_workers > 1:
            with Pool(processes=num_workers) as pool:
                for _ in pool.imap_unordered(
                    _render_single_frame_multi,
                    render_args,
                    chunksize=max(1, seq_len // (num_workers * 4)),
                ):
                    pass
        else:
            for item in render_args:
                _render_single_frame_multi(item)

        audio_path = os.path.join(temp_dir, "audio.wav")
        sf.write(audio_path, waveform, sr)

        silent_video_path = os.path.join(temp_dir, "silent_video.mp4")
        frame_pattern = os.path.join(temp_dir, "frame_%06d.png")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-start_number", "0",
                "-i", frame_pattern,
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "fast",
                silent_video_path,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", silent_video_path,
                "-i", audio_path,
                "-map", "0:v",
                "-map", "1:a",
                "-c:v", "copy",
                "-c:a", "aac",
                save_path,
            ],
            check=True,
            capture_output=True,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return save_path


def decode_bp_motion_tokens(
    motion_tokens_list: List[int],
    motion_tokenizer_lower,
    motion_tokenizer_upper,
    motion_tokenizer_hands,
    use_motion_rvq_num: int,
    nb_code: int,
    total_dim: int = 531,
) -> torch.Tensor:
    total_rvq_num = use_motion_rvq_num * 3
    valid_len = (len(motion_tokens_list) // total_rvq_num) * total_rvq_num
    convert_to_tokenlist = [
        motion_tokens_list[i] - (i % total_rvq_num) * nb_code for i in range(valid_len)
    ]

    lower_codes, upper_codes, hands_codes = [], [], []
    for i, tok in enumerate(convert_to_tokenlist):
        idx_in_cycle = i % total_rvq_num
        if idx_in_cycle < use_motion_rvq_num:
            lower_codes.append(tok)
        elif idx_in_cycle < use_motion_rvq_num * 2:
            upper_codes.append(tok)
        else:
            hands_codes.append(tok)

    rec_lower = motion_tokenizer_lower.forward_decoder(
        torch.tensor(lower_codes, device="cuda").reshape(1, -1, use_motion_rvq_num)
    )
    rec_upper = motion_tokenizer_upper.forward_decoder(
        torch.tensor(upper_codes, device="cuda").reshape(1, -1, use_motion_rvq_num)
    )
    rec_hands = motion_tokenizer_hands.forward_decoder(
        torch.tensor(hands_codes, device="cuda").reshape(1, -1, use_motion_rvq_num)
    )

    rec_normal_pose = torch.zeros((1, rec_lower.shape[1], total_dim), device="cuda")
    rec_normal_pose[..., lower_body_indices_feature_indices] = rec_lower
    rec_normal_pose[..., upper_body_indices_feature_indices] = rec_upper
    rec_normal_pose[..., hands_body_indices_feature_indices] = rec_hands
    return rec_normal_pose


def tokenize_audio(
    wav: np.ndarray,
    feature_extractor: EncodecFeatureExtractor,
    audio_tokenizer: EncodecModel,
    n_q: int = 2,
    audio_codebook_num: int = 1024,
) -> List[str]:
    inputs = feature_extractor(
        raw_audio=wav,
        sampling_rate=feature_extractor.sampling_rate,
        return_tensors="pt",
    )
    encoder_outputs = audio_tokenizer.encode(inputs["input_values"].cuda())[0][0]
    audio_tokens = encoder_outputs.squeeze()[:n_q].transpose(0, 1).flatten().tolist()
    for idx in range(len(audio_tokens)):
        q = idx % n_q
        audio_tokens[idx] = audio_tokens[idx] + audio_codebook_num * q
    return [f"<|audio_{num:04d}|>" for num in audio_tokens]


def get_initial_motion_seed_from_dataset(
    dataset_path: str,
    rvq_layer_num: int,
    seed_idx: int = 0,
) -> List[str]:
    ds = load_dataset(dataset_path)["train"]

    def _collect_part(part_type: str) -> List[List[str]]:
        part_files: List[List[str]] = []
        cur: List[str] = []
        last_file = None
        for item in ds:
            if item["type"] != part_type:
                continue
            file_name = "_".join(item["file"].split("_")[:-1])
            if file_name != last_file:
                if cur:
                    part_files.append(cur)
                last_file = file_name
                cur = []
            cur += item["text"]
        if cur:
            part_files.append(cur)
        return part_files

    all_lower = _collect_part("lower_motion_token")
    all_upper = _collect_part("upper_motion_token")
    all_hands = _collect_part("hands_motion_token")

    seed_idx = min(seed_idx, len(all_lower) - 1)
    lower_tokens = all_lower[seed_idx]
    upper_tokens = all_upper[seed_idx]
    hands_tokens = all_hands[seed_idx]

    num_timesteps = min(len(lower_tokens), len(upper_tokens), len(hands_tokens)) // rvq_layer_num
    merged_tokens: List[str] = []
    for t in range(num_timesteps):
        s, e = t * rvq_layer_num, (t + 1) * rvq_layer_num
        merged_tokens.extend(lower_tokens[s:e])
        merged_tokens.extend(upper_tokens[s:e])
        merged_tokens.extend(hands_tokens[s:e])
    return merged_tokens


def get_initial_motion_seed_fallback(
    motion_tokenizer_lower,
    motion_tokenizer_upper,
    motion_tokenizer_hands,
    rvq_layer_num: int,
    nb_code: int,
    seed_frames: int = 120,
) -> List[str]:
    # Normalized mean pose corresponds to all-zeros in z-score space
    seed_pose = torch.zeros((1, seed_frames, 531), dtype=torch.float32, device="cuda")
    lower = (
        motion_tokenizer_lower.encode(seed_pose[:, :, lower_body_indices_feature_indices])[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )
    upper = (
        motion_tokenizer_upper.encode(seed_pose[:, :, upper_body_indices_feature_indices])[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )
    hands = (
        motion_tokenizer_hands.encode(seed_pose[:, :, hands_body_indices_feature_indices])[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )

    for idx in range(len(lower)):
        lower[idx] = lower[idx] + nb_code * (idx % rvq_layer_num)
    for idx in range(len(upper)):
        upper[idx] = upper[idx] + nb_code * (idx % rvq_layer_num) + nb_code * rvq_layer_num
    for idx in range(len(hands)):
        hands[idx] = hands[idx] + nb_code * (idx % rvq_layer_num) + nb_code * rvq_layer_num * 2

    num_timesteps = len(lower) // rvq_layer_num
    merged: List[int] = []
    for t in range(num_timesteps):
        s, e = t * rvq_layer_num, (t + 1) * rvq_layer_num
        merged.extend(lower[s:e])
        merged.extend(upper[s:e])
        merged.extend(hands[s:e])
    return [f"<|motion_{num:04d}|>" for num in merged]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline body motion BVH & video generator (also prepares multi-sample candidates for DPO)."
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="Directory containing input audio files (*.mp3, *.wav, *.flac, *.ogg).",
    )
    parser.add_argument(
        "--audio-path",
        type=str,
        default=None,
        help="Single input audio file path (alternative to --audio-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_offline_motion",
        help="Directory to write generated BVHs, videos, metrics, and annotations.json template.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./ckpts/body_g_d",
        help="Path to the EchoAvatar LLM checkpoint.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of candidate motion samples per audio file (use 8 for DPO labeling, 1 for single inference).",
    )
    parser.add_argument(
        "--segment-length",
        type=float,
        default=4.0,
        help="Segment duration in seconds for rendered comparison videos (set <=0 for a single full-length video).",
    )
    parser.add_argument(
        "--no-render-video",
        action="store_true",
        help="Skip matplotlib/ffmpeg MP4 video rendering and only save BVHs and metrics.",
    )
    parser.add_argument("--render-workers", type=int, default=16)
    parser.add_argument("--system-prompt", type=str, default=None)
    parser.add_argument(
        "--seed-dataset",
        type=str,
        default="./datasets/zm_tokens/full",
        help="Optional tokenized dataset directory used to extract an initial motion seed.",
    )
    parser.add_argument("--seed-idx", type=int, default=0)
    parser.add_argument("--trans-mode", type=str, default="full", choices=["full", "loop", "camera_follow"])
    parser.add_argument("--trans-limit", type=float, default=300.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)

    parser.add_argument("--mean-std-path", type=str, default="./stats/body_mean_std_30fps.npy")
    parser.add_argument("--meta-info-path", type=str, default="./stats/zm_meta_info.npz")
    parser.add_argument("--ckpt-lower", type=str, default=None)
    parser.add_argument("--ckpt-upper", type=str, default=None)
    parser.add_argument("--ckpt-hands", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.audio_dir and not args.audio_path:
        raise ValueError("Provide either --audio-dir or --audio-path.")

    audio_files: List[str] = []
    if args.audio_path:
        if not os.path.isfile(args.audio_path):
            raise FileNotFoundError(f"Audio file not found: {args.audio_path}")
        audio_files.append(args.audio_path)
    if args.audio_dir:
        for ext in ("*.mp3", "*.wav", "*.flac", "*.ogg"):
            audio_files.extend(sorted(glob.glob(os.path.join(args.audio_dir, ext))))
    audio_files = sorted(set(audio_files))
    if not audio_files:
        raise FileNotFoundError("No audio files (*.mp3, *.wav, *.flac, *.ogg) found.")

    ckpt_lower = _resolve_vq_checkpoint(args.ckpt_lower, DEFAULT_CKPT_LOWER, "lower")
    ckpt_upper = _resolve_vq_checkpoint(args.ckpt_upper, DEFAULT_CKPT_UPPER, "upper")
    ckpt_hands = _resolve_vq_checkpoint(args.ckpt_hands, DEFAULT_CKPT_HANDS, "hands")

    m_nb = re.search(r"nb-code_(\d+)", ckpt_lower)
    nb_code = int(m_nb.group(1)) if m_nb else 512
    rvq_layer_num = 6
    total_rvq_num = rvq_layer_num * 3

    CyclicMotionTokenProcessorV1_BP.configure(
        nb_code=nb_code,
        use_motion_rvq_num=rvq_layer_num,
        motion_vocab_start_index=156690,
    )
    llm = LLM(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        logits_processors=[CyclicMotionTokenProcessorV1_BP],
        enforce_eager=True,
    )

    pose_mean, pose_std = np.load(args.mean_std_path)
    pose_std = pose_std + 1e-10
    fps = 30

    feature_extractor = EncodecFeatureExtractor()
    audio_tokenizer = EncodecModel.encodec_model_24khz().eval().cuda()

    motion_tokenizer_lower = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_lower,
        dim_pose=len(lower_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=nb_code,
    ).eval()
    motion_tokenizer_upper = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_upper,
        dim_pose=len(upper_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=nb_code,
    ).eval()
    motion_tokenizer_hands = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_hands,
        dim_pose=len(hands_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=nb_code,
    ).eval()

    meta_info = np.load(args.meta_info_path)
    default_skeleton = torch.tensor(meta_info["offsets"]).float().cuda()
    parents = meta_info["parents"]

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "_eval_result.txt"), "w", encoding="utf-8") as f:
        f.write(f"model: {args.model_path}\n")

    n_q = 2
    audio_codebook_num = 1024
    generate_time = 0.4
    seg_audio_token = int(generate_time * 75 * n_q)
    pre_audio_token = 75 * n_q * 4 - seg_audio_token
    seg_motion_token = int(generate_time * 30 / 4 * total_rvq_num)
    pre_motion_token = 30 * total_rvq_num - seg_motion_token

    if args.seed_dataset and os.path.exists(args.seed_dataset):
        print(f"Loading initial motion seed from dataset: {args.seed_dataset}")
        initial_motion_seed = get_initial_motion_seed_from_dataset(
            args.seed_dataset, rvq_layer_num, seed_idx=args.seed_idx
        )
    else:
        print("Tokenized seed dataset not found; encoding mean-pose motion seed fallback.")
        initial_motion_seed = get_initial_motion_seed_fallback(
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            rvq_layer_num,
            nb_code,
        )

    def _generate_batch(audio_tokens: List[str], num_samples: int) -> List[List[int]]:
        seg_num = (len(audio_tokens) - pre_audio_token) // seg_audio_token
        motion_tokens_str_list = [
            "".join(initial_motion_seed[:pre_motion_token]) for _ in range(num_samples)
        ]
        sys_prefix = (
            f"<|im_start|>system\n{args.system_prompt}<|im_end|>\n"
            if args.system_prompt
            else ""
        )
        sampling_params = SamplingParams(max_tokens=seg_motion_token)

        for i in range(seg_num):
            audio_input = "".join(
                audio_tokens[seg_audio_token * i : pre_audio_token + seg_audio_token * (i + 1)]
            )
            batch_texts = [
                f"{sys_prefix}<|im_start|>user\n{audio_input}<|im_end|>\n<|im_start|>assistant\n"
                + motion_tokens_str_list[b][-15 * pre_motion_token :]
                for b in range(num_samples)
            ]
            outputs = llm.generate(batch_texts, sampling_params=sampling_params)
            for b in range(num_samples):
                motion_tokens_str_list[b] += outputs[b].outputs[0].text

        all_results: List[List[int]] = []
        for b in range(num_samples):
            matches = re.findall(r"<\|motion_\d{4}\|>", motion_tokens_str_list[b])
            all_results.append([int(m[9:13]) for m in matches])
        return all_results

    num_samples = args.num_samples
    sample_titles = [f"Sample_{i + 1}" for i in range(num_samples)]
    camera_follow = args.trans_mode == "camera_follow"
    annotation_entries: List[Dict[str, object]] = []

    with torch.no_grad():
        for music_file in audio_files:
            music_name = os.path.splitext(os.path.basename(music_file))[0]
            print(f"\nProcessing: {music_name} ({music_file})")

            wav, sr = librosa.load(music_file, sr=feature_extractor.sampling_rate)
            aligned_length = int(len(wav) / sr)
            aligned_length = aligned_length - (aligned_length % 4)
            if aligned_length < 8:
                print(f"Skipping {music_name}: audio shorter than 8s ({len(wav) / sr:.2f}s).")
                continue

            wav = wav[: int(aligned_length * sr)]
            music_out_dir = os.path.join(args.output_dir, music_name)
            os.makedirs(music_out_dir, exist_ok=True)

            audio_tokens = tokenize_audio(
                wav, feature_extractor, audio_tokenizer, n_q=n_q, audio_codebook_num=audio_codebook_num
            )
            batch_results = _generate_batch(audio_tokens, num_samples=num_samples)

            waveform, sr_vis = load_audio_24k(music_file, target_sr=24000)
            waveform = waveform[..., : int(aligned_length * sr_vis)]
            _, audio_beat_frames, _ = detect_beats_from_segment(waveform, sr=sr_vis, offset=0.0, fps=fps)

            pred_pos_3d_list = []
            metrics_list = []

            for sample_idx, generated_motion_tokens in enumerate(batch_results):
                pred_motion = decode_bp_motion_tokens(
                    generated_motion_tokens,
                    motion_tokenizer_lower,
                    motion_tokenizer_upper,
                    motion_tokenizer_hands,
                    rvq_layer_num,
                    nb_code,
                    total_dim=531,
                )
                unnormal_motion = pred_motion.squeeze(0).detach().cpu().numpy() * pose_std + pose_mean
                pred_seq = unnormal_motion.shape[0]

                bvh_save_path = os.path.join(music_out_dir, f"{music_name}_sample{sample_idx + 1}.bvh")
                repre_to_bvh(unnormal_motion, bvh_save_path)

                pred_rot_mat = rc.rotation_6d_to_matrix(
                    torch.tensor(unnormal_motion[..., :-3]).float().cuda().reshape(-1, 88, 6)
                ).reshape(-1, 88, 3, 3)
                pred_pos_3d = forward_kinematics(pred_rot_mat, default_skeleton, parents)

                trans = torch.tensor(unnormal_motion[..., -3:]).float().cuda()
                trans[..., 0] = torch.cumsum(trans[..., 0], dim=0)
                trans[..., 1] = torch.cumsum(trans[..., 1], dim=0)
                if args.trans_mode == "loop":
                    trans[..., 0] = ((trans[..., 0] + args.trans_limit) % (2 * args.trans_limit)) - args.trans_limit
                    trans[..., 1] = ((trans[..., 1] + args.trans_limit) % (2 * args.trans_limit)) - args.trans_limit

                pred_pos_3d = pred_pos_3d + trans.unsqueeze(1)
                pred_pos_3d_list.append(pred_pos_3d)

                pred_motion_beats = calculate_motion_beats_decel_peak(
                    pred_pos_3d.detach().cpu().numpy(), smooth_sigma=5.0
                )
                ba_am = compute_beat_alignment(audio_beat_frames, pred_motion_beats, sigma=3.0)
                ba_ma = compute_beat_alignment(pred_motion_beats, audio_beat_frames, sigma=3.0)
                ba_f1 = 2 * ba_ma * ba_am / (ba_ma + ba_am + 1e-8)
                div = (torch.sum(torch.abs(pred_pos_3d - pred_pos_3d.mean(0, keepdim=True))) / pred_seq).item()
                metrics_list.append({"BA_AM": ba_am, "BA_MA": ba_ma, "BA_F1": ba_f1, "Div": div})
                print(f"  Sample {sample_idx + 1}/{num_samples}: BA_F1={ba_f1:.4f}, Div={div:.2f} -> {bvh_save_path}")

            wav_samples = int(waveform.shape[-1])
            motion_frames = min(int(p.shape[0]) for p in pred_pos_3d_list)
            effective_seconds = min(wav_samples / float(sr_vis), motion_frames / float(fps))

            if args.segment_length and args.segment_length > 0:
                seg_len = float(args.segment_length)
                seg_count = int(effective_seconds // seg_len)
                seg_wav_len = int(round(seg_len * sr_vis))
                seg_motion_len = int(round(seg_len * fps))

                for seg_idx in range(seg_count):
                    seg_start = seg_idx * seg_len
                    seg_end = seg_start + seg_len
                    start_str = f"{seg_start:.1f}".replace(".", "p")
                    end_str = f"{seg_end:.1f}".replace(".", "p")
                    video_name = f"{music_name}_all{num_samples}_t{start_str}-{end_str}.mp4"
                    video_save_path = os.path.join(args.output_dir, video_name)

                    if not args.no_render_video:
                        s0, s1 = seg_idx * seg_wav_len, (seg_idx + 1) * seg_wav_len
                        f0, f1 = seg_idx * seg_motion_len, (seg_idx + 1) * seg_motion_len
                        pred_seg = [
                            (p[:motion_frames][f0:f1] - p[:motion_frames][f0 : f0 + 1, 0:1, :])
                            for p in pred_pos_3d_list
                        ]
                        seg_titles = [f"{t}_{seg_start:.1f}s_{seg_end:.1f}s" for t in sample_titles]
                        visualize_multi_motion_with_audio(
                            pos_3d_list=pred_seg,
                            waveform=waveform[..., s0:s1],
                            sr=sr_vis,
                            parents=parents,
                            save_path=video_save_path,
                            fps=fps,
                            titles=seg_titles,
                            num_workers=args.render_workers,
                            metrics_list=metrics_list,
                            camera_follow=camera_follow,
                        )
                    else:
                        # Save lightweight audio clip so 4_build_dpo_dataset.py can slice audio directly if needed
                        s0, s1 = seg_idx * seg_wav_len, (seg_idx + 1) * seg_wav_len
                        wav_clip_name = f"{music_name}_all{num_samples}_t{start_str}-{end_str}.wav"
                        sf.write(
                            os.path.join(args.output_dir, wav_clip_name),
                            waveform[..., s0:s1].squeeze().cpu().numpy(),
                            sr_vis,
                        )
                        video_name = wav_clip_name

                    annotation_entries.append(
                        {
                            "video_name": video_name,
                            "best_bvh_path": None,
                            "worst_bvh_path": None,
                            "start_time": seg_start,
                            "end_time": seg_end,
                        }
                    )
            elif not args.no_render_video:
                video_save_path = os.path.join(args.output_dir, f"{music_name}_all{num_samples}.mp4")
                visualize_multi_motion_with_audio(
                    pos_3d_list=pred_pos_3d_list,
                    waveform=waveform,
                    sr=sr_vis,
                    parents=parents,
                    save_path=video_save_path,
                    fps=fps,
                    titles=sample_titles,
                    num_workers=args.render_workers,
                    metrics_list=metrics_list,
                    camera_follow=camera_follow,
                )

            metrics_path = os.path.join(args.output_dir, f"{music_name}_metrics.txt")
            with open(metrics_path, "w", encoding="utf-8") as f:
                f.write(f"Audio: {music_name}\n")
                f.write(f"Aligned length: {aligned_length}s\n")
                f.write(f"Num samples: {num_samples}\n\n")
                f.write(f"Average BA_AM: {np.mean([m['BA_AM'] for m in metrics_list]):.4f}\n")
                f.write(f"Average BA_MA: {np.mean([m['BA_MA'] for m in metrics_list]):.4f}\n")
                f.write(f"Average BA_F1: {np.mean([m['BA_F1'] for m in metrics_list]):.4f}\n")
                f.write(f"Average Diversity: {np.mean([m['Div'] for m in metrics_list]):.4f}\n\n")
                for i, m in enumerate(metrics_list):
                    f.write(
                        f"Sample {i + 1}: BA_AM={m['BA_AM']:.4f}, BA_MA={m['BA_MA']:.4f}, "
                        f"BA_F1={m['BA_F1']:.4f}, Div={m['Div']:.4f}\n"
                    )

    annotations_path = os.path.join(args.output_dir, "annotations.json")
    if annotation_entries and not os.path.exists(annotations_path):
        with open(annotations_path, "w", encoding="utf-8") as f:
            json.dump(annotation_entries, f, indent=2, ensure_ascii=False)
        print(f"\nWrote DPO annotation template ({len(annotation_entries)} segments) to: {annotations_path}")


if __name__ == "__main__":
    main()
