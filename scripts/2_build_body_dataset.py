import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

import librosa
import numpy as np
import torch
from datasets import Dataset, DatasetDict
from tqdm import tqdm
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

SPEECH_FILTERED_EXCLUDED_STYLES = (
    "Tired",
    "Old",
    "Sad",
    "Still",
    "Scared",
    "Flirty",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tokenize paired audio (EnCodec) and body-part motion (RVQ-VAE) into Hugging Face Parquet datasets."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="all",
        choices=["all", "full", "speech_only", "speech_filtered", "music_filtered"],
        help="Which tokenized dataset preset(s) to build.",
    )
    parser.add_argument(
        "--wav-dir",
        type=str,
        default="./datasets/zm/wav",
        help="Directory containing 24kHz/source WAV files.",
    )
    parser.add_argument(
        "--train-bvh-dir",
        type=str,
        default="./datasets/zm/train",
        help="Directory containing training split BVH files.",
    )
    parser.add_argument(
        "--valid-bvh-dir",
        type=str,
        default="./datasets/zm/valid",
        help="Directory containing validation split BVH files.",
    )
    parser.add_argument(
        "--all-bvh-dir",
        type=str,
        default="./datasets/zm/all",
        help="Optional directory containing all processed BVH files (used to check mirror availability).",
    )
    parser.add_argument(
        "--mean-std-path",
        type=str,
        default="./stats/body_mean_std_30fps.npy",
        help="Path to 30fps body motion [mean, std] statistics.",
    )
    parser.add_argument(
        "--motorica-segments-json",
        type=str,
        default="./configs/motorica_good_segments.json",
        help="Curated Motorica dance segment JSON for music_filtered.",
    )
    parser.add_argument(
        "--ckpt-lower",
        type=str,
        default=None,
        help="Path to lower-body RVQ-VAE checkpoint (defaults to ./ckpts/body_rvqvae/... or trained output).",
    )
    parser.add_argument(
        "--ckpt-upper",
        type=str,
        default=None,
        help="Path to upper-body RVQ-VAE checkpoint (defaults to ./ckpts/body_rvqvae/... or trained output).",
    )
    parser.add_argument(
        "--ckpt-hands",
        type=str,
        default=None,
        help="Path to hands RVQ-VAE checkpoint (defaults to ./ckpts/body_rvqvae/... or trained output).",
    )
    parser.add_argument(
        "--nb-code",
        type=int,
        default=None,
        help="RVQ codebook size (inferred from checkpoint path if omitted, default 512).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="./datasets/zm_tokens",
        help="Root directory where tokenized dataset folders will be saved.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap on number of BVH files per split (for smoke testing).",
    )
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Optional Hugging Face username/org prefix (e.g. 'username') to also push datasets to the Hub.",
    )
    return parser.parse_args()


def _resolve_vq_checkpoint(explicit_path: Optional[str], default_path: str, body_part: str) -> str:
    if explicit_path is not None:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Specified {body_part} RVQ-VAE checkpoint not found: {explicit_path}")
        return explicit_path

    if os.path.exists(default_path):
        return default_path

    # Fallback: search locally trained tokenizer checkpoints under output_bp_30fps_attn_pool_wandb/
    candidates = sorted(
        glob.glob(f"./output_bp_30fps_attn_pool_wandb/*_bp_{body_part}_*/net_best_fid.pth")
    )
    if candidates:
        return candidates[-1]

    iter_candidates = glob.glob(f"./output_bp_30fps_attn_pool_wandb/*_bp_{body_part}_*/net_*.pth")
    numeric_candidates = []
    for path in iter_candidates:
        m = re.search(r"net_(\d+)\.pth$", os.path.basename(path))
        if m:
            numeric_candidates.append((int(m.group(1)), path))
    if numeric_candidates:
        numeric_candidates.sort(key=lambda x: x[0])
        return numeric_candidates[-1][1]

    raise FileNotFoundError(
        f"Could not find {body_part} RVQ-VAE checkpoint at '{default_path}' or under "
        f"'./output_bp_30fps_attn_pool_wandb/'. Download pretrained checkpoints (`ckpts/body_rvqvae/**`) "
        f"or pass --ckpt-{body_part} explicitly."
    )


def _infer_nb_code(ckpt_path: str, explicit_nb_code: Optional[int]) -> int:
    if explicit_nb_code is not None:
        return explicit_nb_code
    match = re.search(r"nb-code_(\d+)", ckpt_path)
    return int(match.group(1)) if match else 512


def _build_stem_map(directory: str, ext: str) -> Dict[str, str]:
    if not os.path.isdir(directory):
        return {}
    paths = sorted(glob.glob(os.path.join(directory, f"*{ext}")))
    return {os.path.basename(p)[: -len(ext)]: p for p in paths}


def _resolve_wav_path(file_stem: str, wav_map: Dict[str, str]) -> Optional[str]:
    if file_stem in wav_map:
        return wav_map[file_stem]
    if file_stem.endswith("_mirror"):
        unmirrored = file_stem[: -len("_mirror")]
        if unmirrored in wav_map:
            return wav_map[unmirrored]
    if "_mirror_" in file_stem:
        unmirrored = file_stem.replace("_mirror_", "_", 1)
        if unmirrored in wav_map:
            return wav_map[unmirrored]
    for wav_stem, wav_path in wav_map.items():
        if file_stem in wav_stem or wav_stem in file_stem:
            return wav_path
    return None


@torch.no_grad()
def _encode_clip(
    sub_wav: np.ndarray,
    sub_pose: torch.Tensor,
    feature_extractor: EncodecFeatureExtractor,
    audio_tokenizer: EncodecModel,
    motion_tokenizer_lower,
    motion_tokenizer_upper,
    motion_tokenizer_hands,
    nb_code: int,
    n_q: int = 2,
    audio_codebook_num: int = 1024,
    rvq_layer_num: int = 6,
    trim_tail: bool = False,
):
    inputs = feature_extractor(
        raw_audio=sub_wav,
        sampling_rate=feature_extractor.sampling_rate,
        return_tensors="pt",
    )
    encoder_outputs = audio_tokenizer.encode(inputs["input_values"].cuda())[0][0]
    audio_tokens = encoder_outputs.squeeze()[:n_q].transpose(0, 1).flatten().tolist()
    for idx in range(len(audio_tokens)):
        q = idx % n_q
        audio_tokens[idx] = audio_tokens[idx] + audio_codebook_num * q

    motion_tokens_lower = (
        motion_tokenizer_lower.encode(
            sub_pose[:, lower_body_indices_feature_indices].unsqueeze(0)
        )[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )
    motion_tokens_upper = (
        motion_tokenizer_upper.encode(
            sub_pose[:, upper_body_indices_feature_indices].unsqueeze(0)
        )[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )
    motion_tokens_hands = (
        motion_tokenizer_hands.encode(
            sub_pose[:, hands_body_indices_feature_indices].unsqueeze(0)
        )[0]
        .squeeze()
        .cpu()
        .flatten()
        .tolist()
    )

    lower_offset = 0
    upper_offset = nb_code * rvq_layer_num
    hands_offset = nb_code * rvq_layer_num * 2

    for idx in range(len(motion_tokens_lower)):
        q = idx % rvq_layer_num
        motion_tokens_lower[idx] += nb_code * q + lower_offset

    for idx in range(len(motion_tokens_upper)):
        q = idx % rvq_layer_num
        motion_tokens_upper[idx] += nb_code * q + upper_offset

    for idx in range(len(motion_tokens_hands)):
        q = idx % rvq_layer_num
        motion_tokens_hands[idx] += nb_code * q + hands_offset

    if trim_tail:
        aligned_audio_len = len(audio_tokens) - len(audio_tokens) % (10 * n_q)
        audio_tokens = audio_tokens[:aligned_audio_len]
        motion_keep = int(len(audio_tokens) / (10 * n_q)) * rvq_layer_num
        motion_tokens_lower = motion_tokens_lower[:motion_keep]
        motion_tokens_upper = motion_tokens_upper[:motion_keep]
        motion_tokens_hands = motion_tokens_hands[:motion_keep]

    return (
        [f"<|audio_{num:04d}|>" for num in audio_tokens],
        [f"<|motion_{num:04d}|>" for num in motion_tokens_lower],
        [f"<|motion_{num:04d}|>" for num in motion_tokens_upper],
        [f"<|motion_{num:04d}|>" for num in motion_tokens_hands],
    )


def _records_to_data_dict(records: Sequence[dict]) -> dict:
    key_id_list = [r["key_id"] for r in records]
    audio_tokens = [r["audio"] for r in records]
    lower_tokens = [r["lower"] for r in records]
    upper_tokens = [r["upper"] for r in records]
    hands_tokens = [r["hands"] for r in records]

    n = len(records)
    return {
        "file": key_id_list * 4,
        "text": audio_tokens + lower_tokens + upper_tokens + hands_tokens,
        "type": (
            ["audio_token"] * n
            + ["lower_motion_token"] * n
            + ["upper_motion_token"] * n
            + ["hands_motion_token"] * n
        ),
    }


def _is_speech_only(file_stem: str) -> bool:
    return ("kth" not in file_stem) and ("mirror" not in file_stem)


def _is_speech_filtered(file_stem: str) -> bool:
    if not _is_speech_only(file_stem):
        return False
    return not any(style in file_stem for style in SPEECH_FILTERED_EXCLUDED_STYLES)


def encode_directory_records(
    wav_map: Dict[str, str],
    pose_dir_path: str,
    pose_mean: np.ndarray,
    pose_std: np.ndarray,
    feature_extractor: EncodecFeatureExtractor,
    audio_tokenizer: EncodecModel,
    motion_tokenizer_lower,
    motion_tokenizer_upper,
    motion_tokenizer_hands,
    nb_code: int,
    file_filter_fn=None,
    max_files: Optional[int] = None,
    fps: int = 30,
    motion_squeeze_time: int = 8,
) -> List[dict]:
    all_pose_files = sorted(glob.glob(os.path.join(pose_dir_path, "*.bvh")))
    if file_filter_fn is not None:
        all_pose_files = [
            p for p in all_pose_files if file_filter_fn(os.path.basename(p)[:-4])
        ]
    if max_files is not None:
        all_pose_files = all_pose_files[:max_files]

    records: List[dict] = []
    for pose_file_path in tqdm(all_pose_files, desc=f"Encoding {pose_dir_path}"):
        file_name = os.path.basename(pose_file_path)[:-4]
        wav_file_path = _resolve_wav_path(file_name, wav_map)
        if wav_file_path is None:
            print(f"[warn] WAV file not found for BVH: {file_name}")
            continue

        wav, _ = librosa.load(wav_file_path, sr=feature_extractor.sampling_rate)
        pose, _, _, _, _ = preprocess_animation(pose_file_path, fps=fps)

        audio_length = wav.shape[0] / 24000.0
        motion_length = (pose.shape[0] - pose.shape[0] % motion_squeeze_time) / float(fps)
        cut_off_length = int(min(audio_length, motion_length))
        cut_off_length -= cut_off_length % 2
        if cut_off_length <= 0:
            continue

        wav = wav[: int(cut_off_length * 24000)]
        tar_pose = torch.from_numpy((pose - pose_mean) / pose_std).float()
        tar_pose = tar_pose[: int(cut_off_length * fps)].cuda()

        sub_seg_num = cut_off_length // 16
        j = -1
        for j in range(sub_seg_num):
            key_id = f"{file_name}_{j}"
            sub_wav = wav[j * 16 * 24000 : (j + 1) * 16 * 24000]
            sub_pose = tar_pose[j * 16 * fps : (j + 1) * 16 * fps]
            a_tok, l_tok, u_tok, h_tok = _encode_clip(
                sub_wav,
                sub_pose,
                feature_extractor,
                audio_tokenizer,
                motion_tokenizer_lower,
                motion_tokenizer_upper,
                motion_tokenizer_hands,
                nb_code=nb_code,
                trim_tail=False,
            )
            records.append(
                {
                    "base_file": file_name,
                    "key_id": key_id,
                    "audio": a_tok,
                    "lower": l_tok,
                    "upper": u_tok,
                    "hands": h_tok,
                }
            )

        remaining_length = cut_off_length - (j + 1) * 16
        if remaining_length > 5:
            seg_idx = j + 1
            key_id = f"{file_name}_{seg_idx}"
            sub_wav = wav[seg_idx * 16 * 24000 :]
            sub_pose = tar_pose[seg_idx * 16 * fps :]
            a_tok, l_tok, u_tok, h_tok = _encode_clip(
                sub_wav,
                sub_pose,
                feature_extractor,
                audio_tokenizer,
                motion_tokenizer_lower,
                motion_tokenizer_upper,
                motion_tokenizer_hands,
                nb_code=nb_code,
                trim_tail=True,
            )
            records.append(
                {
                    "base_file": file_name,
                    "key_id": key_id,
                    "audio": a_tok,
                    "lower": l_tok,
                    "upper": u_tok,
                    "hands": h_tok,
                }
            )

    return records


def encode_curated_music_records(
    segments_json_path: str,
    wav_map: Dict[str, str],
    train_pose_dir: str,
    extra_pose_dirs: Sequence[str],
    pose_mean: np.ndarray,
    pose_std: np.ndarray,
    feature_extractor: EncodecFeatureExtractor,
    audio_tokenizer: EncodecModel,
    motion_tokenizer_lower,
    motion_tokenizer_upper,
    motion_tokenizer_hands,
    nb_code: int,
    max_files: Optional[int] = None,
    fps: int = 30,
    motion_squeeze_time: int = 8,
) -> List[dict]:
    with open(segments_json_path, "r", encoding="utf-8") as f:
        raw_entries = json.load(f)

    all_pose_stems = set(_build_stem_map(train_pose_dir, ".bvh").keys())
    for d in extra_pose_dirs:
        all_pose_stems |= set(_build_stem_map(d, ".bvh").keys())

    expanded_entries = []
    seen_mirror_keys = set()
    for entry in raw_entries:
        expanded_entries.append(entry)
        base_name = entry.get("file", "")
        if not base_name or "mirror" in base_name:
            continue
        mirror_name = f"{base_name}_mirror"
        key = (mirror_name, entry.get("start_time"), entry.get("end_time"))
        if key in seen_mirror_keys:
            continue
        if (mirror_name not in all_pose_stems) or (_resolve_wav_path(mirror_name, wav_map) is None):
            continue
        mirror_entry = dict(entry)
        mirror_entry["file"] = mirror_name
        mirror_entry["mirror_of"] = base_name
        expanded_entries.append(mirror_entry)
        seen_mirror_keys.add(key)

    if max_files is not None:
        expanded_entries = expanded_entries[:max_files]

    pose_map = _build_stem_map(train_pose_dir, ".bvh")
    loaded_cache = {}
    records: List[dict] = []

    for entry in tqdm(expanded_entries, desc="Encoding curated Motorica segments"):
        file_name = entry["file"]
        start_time = entry["start_time"]
        end_time = entry["end_time"]

        pose_file_path = pose_map.get(file_name)
        if pose_file_path is None:
            for pose_stem, path in pose_map.items():
                if file_name in pose_stem or pose_stem in file_name:
                    pose_file_path = path
                    break
        if pose_file_path is None:
            continue

        wav_file_path = _resolve_wav_path(file_name, wav_map)
        if wav_file_path is None:
            print(f"[warn] WAV file not found for Motorica segment: {file_name}")
            continue

        if file_name not in loaded_cache:
            wav_full, _ = librosa.load(wav_file_path, sr=feature_extractor.sampling_rate)
            pose_full, _, _, _, _ = preprocess_animation(pose_file_path, fps=fps)
            pose_norm = torch.from_numpy((pose_full - pose_mean) / pose_std).float()
            loaded_cache[file_name] = {"wav": wav_full, "pose": pose_norm}

        wav_full = loaded_cache[file_name]["wav"]
        pose_full = loaded_cache[file_name]["pose"]

        audio_start = int(start_time * 24000)
        audio_end = min(int(end_time * 24000), wav_full.shape[0])
        pose_start = int(start_time * fps)
        pose_end = min(int(end_time * fps), pose_full.shape[0])

        wav = wav_full[audio_start:audio_end]
        tar_pose = pose_full[pose_start:pose_end].cuda()

        audio_length = wav.shape[0] / 24000.0
        motion_length = (tar_pose.shape[0] - tar_pose.shape[0] % motion_squeeze_time) / float(fps)
        cut_off_length = int(min(audio_length, motion_length))
        cut_off_length -= cut_off_length % 2
        if cut_off_length < 5:
            continue

        wav = wav[: int(cut_off_length * 24000)]
        tar_pose = tar_pose[: int(cut_off_length * fps)]

        sub_seg_num = cut_off_length // 16
        j = -1
        for j in range(sub_seg_num):
            key_id = f"{file_name}_s{start_time}_e{end_time}_{j}"
            sub_wav = wav[j * 16 * 24000 : (j + 1) * 16 * 24000]
            sub_pose = tar_pose[j * 16 * fps : (j + 1) * 16 * fps]
            a_tok, l_tok, u_tok, h_tok = _encode_clip(
                sub_wav,
                sub_pose,
                feature_extractor,
                audio_tokenizer,
                motion_tokenizer_lower,
                motion_tokenizer_upper,
                motion_tokenizer_hands,
                nb_code=nb_code,
                trim_tail=False,
            )
            records.append(
                {
                    "base_file": file_name,
                    "key_id": key_id,
                    "audio": a_tok,
                    "lower": l_tok,
                    "upper": u_tok,
                    "hands": h_tok,
                }
            )

        remaining_length = cut_off_length - (j + 1) * 16
        if remaining_length > 5:
            seg_idx = j + 1
            key_id = f"{file_name}_s{start_time}_e{end_time}_{seg_idx}"
            sub_wav = wav[seg_idx * 16 * 24000 :]
            sub_pose = tar_pose[seg_idx * 16 * fps :]
            a_tok, l_tok, u_tok, h_tok = _encode_clip(
                sub_wav,
                sub_pose,
                feature_extractor,
                audio_tokenizer,
                motion_tokenizer_lower,
                motion_tokenizer_upper,
                motion_tokenizer_hands,
                nb_code=nb_code,
                trim_tail=True,
            )
            records.append(
                {
                    "base_file": file_name,
                    "key_id": key_id,
                    "audio": a_tok,
                    "lower": l_tok,
                    "upper": u_tok,
                    "hands": h_tok,
                }
            )

    return records


def save_parquet_dataset_dict(
    dataset_dict: DatasetDict,
    output_dir: str,
    push_to_hub_prefix: Optional[str] = None,
    hub_name: Optional[str] = None,
):
    data_dir = os.path.join(output_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    for split_name, ds in dataset_dict.items():
        parquet_path = os.path.join(data_dir, f"{split_name}-00000-of-00001.parquet")
        ds.to_parquet(parquet_path)

    readme_yaml = (
        "---\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: all_data\n"
        "    path: data/all_data-*\n"
        "  - split: train\n"
        "    path: data/train-*\n"
        "  - split: valid\n"
        "    path: data/valid-*\n"
        "---\n"
    )
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_yaml)

    print(
        f"Saved tokenized dataset to {output_dir} "
        f"(train={len(dataset_dict['train'])}, valid={len(dataset_dict['valid'])})"
    )

    if push_to_hub_prefix and hub_name:
        repo_id = f"{push_to_hub_prefix.rstrip('/')}/{hub_name}"
        dataset_dict.push_to_hub(repo_id)
        print(f"Pushed dataset to Hugging Face Hub: {repo_id}")


def _make_dataset_dict(train_records: Sequence[dict], valid_records: Sequence[dict]) -> DatasetDict:
    train_dict = _records_to_data_dict(train_records)
    valid_dict = _records_to_data_dict(valid_records)
    return DatasetDict(
        {
            "all_data": Dataset.from_dict(valid_dict),
            "train": Dataset.from_dict(train_dict),
            "valid": Dataset.from_dict(valid_dict),
        }
    )


def main():
    args = parse_args()

    if not os.path.exists(args.mean_std_path):
        fallback_stats = "./datasets/zm/mean_std_30fps.npy"
        if os.path.exists(fallback_stats):
            args.mean_std_path = fallback_stats
        else:
            raise FileNotFoundError(
                f"Body motion mean/std file not found at '{args.mean_std_path}' or '{fallback_stats}'."
            )

    mean, std = np.load(args.mean_std_path)
    pose_mean = mean
    pose_std = std + 1e-10

    ckpt_lower = _resolve_vq_checkpoint(args.ckpt_lower, DEFAULT_CKPT_LOWER, "lower")
    ckpt_upper = _resolve_vq_checkpoint(args.ckpt_upper, DEFAULT_CKPT_UPPER, "upper")
    ckpt_hands = _resolve_vq_checkpoint(args.ckpt_hands, DEFAULT_CKPT_HANDS, "hands")
    nb_code = _infer_nb_code(ckpt_lower, args.nb_code)
    rvq_layer_num = 6

    print(f"[Tokenizer] lower: {ckpt_lower}")
    print(f"[Tokenizer] upper: {ckpt_upper}")
    print(f"[Tokenizer] hands: {ckpt_hands}")
    print(f"[Tokenizer] nb_code={nb_code}, rvq_layer_num={rvq_layer_num}")

    feature_extractor = EncodecFeatureExtractor()
    audio_tokenizer = EncodecModel.encodec_model_24khz().eval().cuda()

    motion_tokenizer_lower = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_lower,
        dim_pose=len(lower_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=_infer_nb_code(ckpt_lower, args.nb_code),
    ).eval()
    motion_tokenizer_upper = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_upper,
        dim_pose=len(upper_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=_infer_nb_code(ckpt_upper, args.nb_code),
    ).eval()
    motion_tokenizer_hands = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_hands,
        dim_pose=len(hands_body_indices_feature_indices),
        rvq_layer_num=rvq_layer_num,
        nb_code=_infer_nb_code(ckpt_hands, args.nb_code),
    ).eval()

    wav_map = _build_stem_map(args.wav_dir, ".wav")
    if not wav_map:
        raise FileNotFoundError(f"No .wav files found in '{args.wav_dir}'.")

    os.makedirs(args.output_root, exist_ok=True)

    need_full = args.preset in ("all", "full")
    need_speech_only = args.preset in ("all", "speech_only")
    need_speech_filtered = args.preset in ("all", "speech_filtered")
    need_music_filtered = args.preset in ("all", "music_filtered")

    if need_full or (need_speech_only and need_speech_filtered):
        file_filter = None if need_full else _is_speech_only
        train_records = encode_directory_records(
            wav_map,
            args.train_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=file_filter,
            max_files=args.max_files,
        )
        valid_records = encode_directory_records(
            wav_map,
            args.valid_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=file_filter,
            max_files=args.max_files,
        )

        if need_full:
            save_parquet_dataset_dict(
                _make_dataset_dict(train_records, valid_records),
                os.path.join(args.output_root, "full"),
                push_to_hub_prefix=args.push_to_hub,
                hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_full",
            )
        if need_speech_only:
            so_train = [r for r in train_records if _is_speech_only(r["base_file"])]
            so_valid = [r for r in valid_records if _is_speech_only(r["base_file"])]
            save_parquet_dataset_dict(
                _make_dataset_dict(so_train, so_valid),
                os.path.join(args.output_root, "speech_only"),
                push_to_hub_prefix=args.push_to_hub,
                hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_speech_only",
            )
        if need_speech_filtered:
            sf_train = [r for r in train_records if _is_speech_filtered(r["base_file"])]
            sf_valid = [r for r in valid_records if _is_speech_filtered(r["base_file"])]
            save_parquet_dataset_dict(
                _make_dataset_dict(sf_train, sf_valid),
                os.path.join(args.output_root, "speech_filtered"),
                push_to_hub_prefix=args.push_to_hub,
                hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_speech_filtered",
            )
    elif need_speech_only:
        so_train = encode_directory_records(
            wav_map,
            args.train_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=_is_speech_only,
            max_files=args.max_files,
        )
        so_valid = encode_directory_records(
            wav_map,
            args.valid_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=_is_speech_only,
            max_files=args.max_files,
        )
        save_parquet_dataset_dict(
            _make_dataset_dict(so_train, so_valid),
            os.path.join(args.output_root, "speech_only"),
            push_to_hub_prefix=args.push_to_hub,
            hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_speech_only",
        )
    elif need_speech_filtered:
        sf_train = encode_directory_records(
            wav_map,
            args.train_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=_is_speech_filtered,
            max_files=args.max_files,
        )
        sf_valid = encode_directory_records(
            wav_map,
            args.valid_bvh_dir,
            pose_mean,
            pose_std,
            feature_extractor,
            audio_tokenizer,
            motion_tokenizer_lower,
            motion_tokenizer_upper,
            motion_tokenizer_hands,
            nb_code=nb_code,
            file_filter_fn=_is_speech_filtered,
            max_files=args.max_files,
        )
        save_parquet_dataset_dict(
            _make_dataset_dict(sf_train, sf_valid),
            os.path.join(args.output_root, "speech_filtered"),
            push_to_hub_prefix=args.push_to_hub,
            hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_speech_filtered",
        )

    if need_music_filtered:
        music_records = encode_curated_music_records(
            args.motorica_segments_json,
            wav_map,
            args.train_bvh_dir,
            extra_pose_dirs=[args.valid_bvh_dir, args.all_bvh_dir],
            pose_mean=pose_mean,
            pose_std=pose_std,
            feature_extractor=feature_extractor,
            audio_tokenizer=audio_tokenizer,
            motion_tokenizer_lower=motion_tokenizer_lower,
            motion_tokenizer_upper=motion_tokenizer_upper,
            motion_tokenizer_hands=motion_tokenizer_hands,
            nb_code=nb_code,
            max_files=args.max_files,
        )
        music_dict = _records_to_data_dict(music_records)
        music_ds = DatasetDict(
            {
                "all_data": Dataset.from_dict(music_dict),
                "train": Dataset.from_dict(music_dict),
                "valid": Dataset.from_dict(music_dict),
            }
        )
        save_parquet_dataset_dict(
            music_ds,
            os.path.join(args.output_root, "music_filtered"),
            push_to_hub_prefix=args.push_to_hub,
            hub_name=f"echoavatar_zm_30fps_rvq6_nbc{nb_code}_music_filtered",
        )


if __name__ == "__main__":
    main()
