#!/usr/bin/env python3
"""Build a Parquet audio prompt dataset for EchoAvatar Motion RL (GRPO / PPO) post-training.

For each 4.0s audio clip segment, stores:
- EnCodec 2-codebook audio tokens (`<|audio_####|>`) as the user prompt
- Detected beat times and beat frames
- Normalized `AudioMotionCLIP` audio embedding (`extra_info.audio_feature`) for fast cosine-similarity reward computation
"""

import argparse
import os
import sys
from glob import glob
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import datasets
import librosa
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as ta_kaldi
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.audio_motion_clip.models import create_model
from refers.encodec.encodec.model import EncodecModel

N_Q = 2
AUDIO_CODEBOOK_NUM = 1024

TARGET_SAMPLE_RATE_ENCODEC = 24000
TARGET_SAMPLE_RATE_16K = 16000
SEGMENT_DURATION = 4.0

AUDIO_MOTION_CLIP_SAMPLES = int(TARGET_SAMPLE_RATE_16K * SEGMENT_DURATION)
FBANK_MEAN = 15.41663
FBANK_STD = 6.55582


def load_encodec_model(device: str = "cuda"):
    audio_tokenizer = EncodecModel.encodec_model_24khz().eval()
    if device == "cuda" and torch.cuda.is_available():
        audio_tokenizer = audio_tokenizer.cuda()
    return audio_tokenizer


def load_audio_dual_sr(
    audio_path: str,
    target_sr_encodec: int = TARGET_SAMPLE_RATE_ENCODEC,
    target_sr_16k: int = TARGET_SAMPLE_RATE_16K,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr_encodec:
        waveform_24k = torchaudio.transforms.Resample(sr, target_sr_encodec)(waveform)
    else:
        waveform_24k = waveform

    if sr != target_sr_16k:
        waveform_16k = torchaudio.transforms.Resample(sr, target_sr_16k)(waveform)
    else:
        waveform_16k = waveform

    return waveform_24k, waveform_16k, target_sr_encodec, target_sr_16k


def split_audio_into_segments_dual(
    waveform_24k: torch.Tensor,
    waveform_16k: torch.Tensor,
    sr_24k: int,
    sr_16k: int,
    segment_duration: float = SEGMENT_DURATION,
) -> List[Tuple[torch.Tensor, torch.Tensor, float, float]]:
    total_samples_24k = waveform_24k.shape[1]
    segment_samples_24k = int(segment_duration * sr_24k)
    segment_samples_16k = int(segment_duration * sr_16k)

    segments = []
    start_sample_24k = 0
    start_sample_16k = 0

    while start_sample_24k + segment_samples_24k <= total_samples_24k:
        end_sample_24k = start_sample_24k + segment_samples_24k
        end_sample_16k = start_sample_16k + segment_samples_16k

        segment_24k = waveform_24k[:, start_sample_24k:end_sample_24k]
        segment_16k = waveform_16k[:, start_sample_16k:end_sample_16k]

        start_time = start_sample_24k / sr_24k
        end_time = end_sample_24k / sr_24k
        segments.append((segment_24k, segment_16k, start_time, end_time))

        start_sample_24k = end_sample_24k
        start_sample_16k = end_sample_16k

    return segments


@torch.no_grad()
def reconstruct_with_rvq_layers(
    audio_tokenizer,
    waveform: torch.Tensor,
    n_layers: int = N_Q,
) -> torch.Tensor:
    device = next(audio_tokenizer.parameters()).device
    x = waveform.unsqueeze(0).to(device)
    encoded_frames = audio_tokenizer.encode(x)

    modified_frames = []
    for codes, scale in encoded_frames:
        codes_modified = codes.clone()
        if codes.shape[1] > n_layers:
            codes_modified = codes_modified[:, :n_layers, :]
        modified_frames.append((codes_modified, scale))

    reconstructed = audio_tokenizer.decode(modified_frames)
    return reconstructed.squeeze(0).cpu()


@torch.no_grad()
def encode_audio_to_tokens(
    audio_tokenizer,
    waveform: torch.Tensor,
    n_q: int = N_Q,
    codebook_size: int = AUDIO_CODEBOOK_NUM,
) -> List[int]:
    device = next(audio_tokenizer.parameters()).device
    x = waveform.unsqueeze(0).to(device)
    encoded_frames = audio_tokenizer.encode(x)
    encoder_outputs = encoded_frames[0][0]
    audio_tokens = encoder_outputs.squeeze(0)[:n_q]
    audio_tokens = audio_tokens.transpose(0, 1).flatten().cpu().tolist()

    for idx in range(len(audio_tokens)):
        q = idx % n_q
        audio_tokens[idx] = audio_tokens[idx] + codebook_size * q

    return audio_tokens


def tokens_to_string(audio_tokens: List[int]) -> str:
    return "".join([f"<|audio_{num:04d}|>" for num in audio_tokens])


def detect_beats_from_segment(
    audio_array: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE_ENCODEC,
    offset: float = 0.0,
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
    if hasattr(onset_tempo, "__len__"):
        onset_tempo = float(onset_tempo[0])
    else:
        onset_tempo = float(onset_tempo)

    beat_times = onset_beats + offset
    fps = 30
    beat_frames = np.rint(beat_times * fps).astype(int)
    return beat_times, beat_frames, onset_tempo


def process_single_file_cpu_part(audio_path: str) -> Optional[List[Dict[str, Any]]]:
    try:
        waveform_24k, waveform_16k, sr_24k, sr_16k = load_audio_dual_sr(
            audio_path,
            TARGET_SAMPLE_RATE_ENCODEC,
            TARGET_SAMPLE_RATE_16K,
        )
        segments = split_audio_into_segments_dual(
            waveform_24k, waveform_16k, sr_24k, sr_16k, SEGMENT_DURATION
        )
        if len(segments) == 0:
            return None

        audio_filename = os.path.basename(audio_path)
        results = []
        for seg_idx, (segment_24k, segment_16k, start_time, end_time) in enumerate(segments):
            results.append(
                {
                    "audio_path": audio_path,
                    "audio_filename": audio_filename,
                    "segment_idx": seg_idx,
                    "segment_waveform_24k": segment_24k.numpy(),
                    "segment_waveform_16k": segment_16k.numpy(),
                    "start_time": start_time,
                    "end_time": end_time,
                    "sr_24k": sr_24k,
                    "sr_16k": sr_16k,
                }
            )
        return results
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None


def gpu_encode_segment(
    audio_tokenizer,
    segment_info: Dict[str, Any],
    n_q: int = N_Q,
    codebook_size: int = AUDIO_CODEBOOK_NUM,
) -> Dict[str, Any]:
    try:
        waveform = torch.from_numpy(segment_info["segment_waveform_24k"])
        audio_tokens = encode_audio_to_tokens(
            audio_tokenizer,
            waveform,
            n_q=n_q,
            codebook_size=codebook_size,
        )
        reconstructed_waveform = reconstruct_with_rvq_layers(
            audio_tokenizer,
            waveform,
            n_layers=n_q,
        )
        segment_info["audio_tokens"] = audio_tokens
        segment_info["audio_tokens_str"] = tokens_to_string(audio_tokens)
        segment_info["reconstructed_waveform"] = reconstructed_waveform.numpy()
        segment_info["gpu_success"] = True
        return segment_info
    except Exception as e:
        print(
            f"Error GPU encoding {segment_info['audio_filename']} segment {segment_info['segment_idx']}: {e}"
        )
        segment_info["gpu_success"] = False
        return segment_info


@torch.no_grad()
def gpu_encode_audio_emb_batch(
    model,
    segments: List[Dict[str, Any]],
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    device = next(model.parameters()).device
    for batch_start in tqdm(range(0, len(segments), batch_size), desc="Extracting AudioMotionCLIP embeddings"):
        batch_segments = segments[batch_start : batch_start + batch_size]

        fbank_batch = []
        for seg in batch_segments:
            waveform_16k = seg["segment_waveform_16k"]
            if len(waveform_16k.shape) == 2:
                waveform_16k = waveform_16k[0]
            wav = torch.from_numpy(waveform_16k).float()
            if wav.numel() < AUDIO_MOTION_CLIP_SAMPLES:
                wav = F.pad(wav, (0, AUDIO_MOTION_CLIP_SAMPLES - wav.numel()))
            elif wav.numel() > AUDIO_MOTION_CLIP_SAMPLES:
                wav = wav[:AUDIO_MOTION_CLIP_SAMPLES]

            wav_kaldi = wav.unsqueeze(0) * (2**15)
            fbank = ta_kaldi.fbank(
                wav_kaldi,
                num_mel_bins=128,
                sample_frequency=TARGET_SAMPLE_RATE_16K,
                frame_length=25,
                frame_shift=10,
            )
            fbank = (fbank - FBANK_MEAN) / (2 * FBANK_STD)
            fbank_batch.append(fbank)

        fbank_tensor = torch.stack(fbank_batch).to(device)
        audio_feats = model.encode_audio(fbank=fbank_tensor)
        audio_feats = F.normalize(audio_feats, dim=-1)
        audio_embs = audio_feats.detach().cpu().numpy()

        for i, seg in enumerate(batch_segments):
            seg["audio_feature"] = audio_embs[i]
            seg["audio_feature_dim"] = audio_embs.shape[1]

    return segments


def process_beat_detection_on_reconstructed(segment_info: Dict[str, Any]) -> Dict[str, Any]:
    try:
        beat_times, beat_frames, tempo = detect_beats_from_segment(
            segment_info["reconstructed_waveform"],
            sr=segment_info["sr_24k"],
            offset=0.0,
        )
        segment_info["beat_times"] = beat_times.tolist()
        segment_info["beat_frames"] = beat_frames.tolist()
        segment_info["tempo"] = tempo
        segment_info["beat_success"] = True
        return segment_info
    except Exception as e:
        print(
            f"Error detecting beats for {segment_info['audio_filename']} segment {segment_info['segment_idx']}: {e}"
        )
        segment_info["beat_success"] = False
        return segment_info


def process_audio_files_multiprocess(
    audio_dir: str,
    output_dir: str,
    num_workers: int = 16,
    max_files: Optional[int] = None,
    train_ratio: float = 0.9,
    gpu_batch_size: int = 32,
    audio_motion_clip_ckpt_path: str = "./output_audio_motion_clip/full_train/checkpoint_best.pt",
    audio_motion_clip_beats_ckpt_path: str = "./ckpts/beats/BEATs_iter3_plus_AS2M.pt",
):
    os.makedirs(output_dir, exist_ok=True)

    audio_files: List[str] = []
    for ext in ("*.mp3", "*.wav", "*.flac"):
        found = sorted(glob(os.path.join(audio_dir, ext)))
        if found:
            audio_files.extend(found)
    audio_files = sorted(set(audio_files))

    if max_files is not None:
        audio_files = audio_files[:max_files]

    if not audio_files:
        raise FileNotFoundError(f"No audio files (*.mp3, *.wav, *.flac) found in {audio_dir}")

    print(f"Found {len(audio_files)} audio files (workers={num_workers})")

    all_segments: List[Dict[str, Any]] = []
    failed_files: List[str] = []

    if num_workers > 1:
        with Pool(processes=num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(process_single_file_cpu_part, audio_files),
                    total=len(audio_files),
                    desc="Loading audio files",
                )
            )
    else:
        results = [process_single_file_cpu_part(p) for p in tqdm(audio_files, desc="Loading audio files")]

    for file_path, result in zip(audio_files, results):
        if result is None:
            failed_files.append(file_path)
        else:
            all_segments.extend(result)

    print(f"Loaded {len(audio_files) - len(failed_files)} files -> {len(all_segments)} 4.0s segments")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio_tokenizer = load_encodec_model(device)

    encoded_segments = []
    for segment in tqdm(all_segments, desc="EnCodec encoding"):
        encoded = gpu_encode_segment(audio_tokenizer, segment)
        if encoded.get("gpu_success", False):
            encoded_segments.append(encoded)

    del audio_tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if num_workers > 1:
        with Pool(processes=num_workers) as pool:
            beat_detected_segments = list(
                tqdm(
                    pool.imap(process_beat_detection_on_reconstructed, encoded_segments),
                    total=len(encoded_segments),
                    desc="Detecting beats",
                )
            )
    else:
        beat_detected_segments = [
            process_beat_detection_on_reconstructed(s)
            for s in tqdm(encoded_segments, desc="Detecting beats")
        ]

    successful_segments = [s for s in beat_detected_segments if s.get("beat_success", False)]
    print(f"Beat detection succeeded on {len(successful_segments)} segments")

    print(f"Loading AudioMotionCLIP checkpoint: {audio_motion_clip_ckpt_path}")
    model = (
        create_model(
            beats_ckpt_path=audio_motion_clip_beats_ckpt_path,
            motion_input_dim=531,
            embed_dim=768,
            motion_hidden_dim=512,
            motion_num_layers=4,
            motion_num_heads=8,
            dropout=0.1,
            temperature=0.07,
            freeze_beats=False,
            finetune_beats_layers=-1,
        )
        .to(device)
        .eval()
    )
    ckpt = torch.load(audio_motion_clip_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)

    successful_segments = gpu_encode_audio_emb_batch(
        model,
        successful_segments,
        batch_size=gpu_batch_size,
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    data_items = []
    for idx, seg in enumerate(successful_segments):
        audio_feature = seg.get("audio_feature", np.zeros(768, dtype=np.float32))
        if isinstance(audio_feature, np.ndarray):
            audio_feature = audio_feature.tolist()

        data_items.append(
            {
                "data_source": "audio_motion",
                "prompt": [{"role": "user", "content": seg["audio_tokens_str"]}],
                "ability": "audio_to_motion",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": "",
                    "beat_times": seg["beat_times"],
                    "beat_frames": seg["beat_frames"],
                },
                "extra_info": {
                    "audio_file": seg["audio_filename"],
                    "segment_index": seg["segment_idx"],
                    "start_time": seg["start_time"],
                    "end_time": seg["end_time"],
                    "num_audio_tokens": len(seg["audio_tokens"]),
                    "tempo": seg["tempo"],
                    "num_beats": len(seg["beat_times"]),
                    "index": idx,
                    "beat_times": seg["beat_times"],
                    "beat_frames": seg["beat_frames"],
                    "motion_fps": 30,
                    "audio_feature": audio_feature,
                    "audio_feature_dim": seg.get("audio_feature_dim", 768),
                },
            }
        )

    if not data_items:
        raise RuntimeError("No valid audio segments generated.")

    if len(data_items) == 1:
        train_data, val_data = data_items, data_items
    else:
        split_idx = min(max(1, int(len(data_items) * train_ratio)), len(data_items) - 1)
        train_data = data_items[:split_idx]
        val_data = data_items[split_idx:]

    train_dataset = datasets.Dataset.from_list(train_data)
    val_dataset = datasets.Dataset.from_list(val_data)

    train_path = os.path.join(output_dir, "train.parquet")
    val_path = os.path.join(output_dir, "test.parquet")
    train_dataset.to_parquet(train_path)
    val_dataset.to_parquet(val_path)

    print(
        f"Saved RL audio dataset:\n"
        f"  - Train: {train_path} ({len(train_dataset)} samples)\n"
        f"  - Val:   {val_path} ({len(val_dataset)} samples)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate Parquet audio prompt dataset for EchoAvatar Motion RL (GRPO / PPO)."
    )
    parser.add_argument(
        "--audio-dir",
        "--audio_dir",
        dest="audio_dir",
        type=str,
        default="./datasets/zm/wav",
        help="Directory containing audio files (*.mp3, *.wav, *.flac).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default="./datasets/rl_audio",
        help="Output directory for train.parquet and test.parquet.",
    )
    parser.add_argument(
        "--max-files",
        "--max_files",
        dest="max_files",
        type=int,
        default=None,
        help="Maximum number of audio files to process.",
    )
    parser.add_argument(
        "--train-ratio",
        "--train_ratio",
        dest="train_ratio",
        type=float,
        default=0.9,
        help="Fraction of segments placed in train.parquet (default: 0.9).",
    )
    parser.add_argument(
        "--num-workers",
        "--num_workers",
        dest="num_workers",
        type=int,
        default=16,
        help="Number of CPU worker processes (default: 16).",
    )
    parser.add_argument(
        "--gpu-batch-size",
        "--gpu_batch_size",
        dest="gpu_batch_size",
        type=int,
        default=32,
        help="Batch size for AudioMotionCLIP embedding extraction.",
    )
    parser.add_argument(
        "--audio-motion-clip-ckpt",
        "--audio_motion_clip_ckpt",
        dest="audio_motion_clip_ckpt",
        type=str,
        default="./output_audio_motion_clip/full_train/checkpoint_best.pt",
        help="Path to trained AudioMotionCLIP checkpoint.",
    )
    parser.add_argument(
        "--beats-ckpt",
        "--audio_motion_clip_beats_ckpt",
        dest="beats_ckpt",
        type=str,
        default="./ckpts/beats/BEATs_iter3_plus_AS2M.pt",
        help="Path to pretrained BEATs weights used by AudioMotionCLIP.",
    )

    args = parser.parse_args()
    process_audio_files_multiprocess(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        max_files=args.max_files,
        train_ratio=args.train_ratio,
        gpu_batch_size=args.gpu_batch_size,
        audio_motion_clip_ckpt_path=args.audio_motion_clip_ckpt,
        audio_motion_clip_beats_ckpt_path=args.beats_ckpt,
    )


if __name__ == "__main__":
    main()
