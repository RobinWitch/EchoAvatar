"""Dataset utilities for Audio-Motion CLIP training (4-second aligned audio-motion clips)."""

import os
import random
from typing import Optional

import h5py
import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as ta_kaldi
from torch.utils.data import Dataset


class AudioMotionDataset(Dataset):
    """Paired 4-second audio fbank and normalized 30 fps body motion dataset."""

    def __init__(
        self,
        motion_npy_path: str,
        audio_dir: str,
        mean_std_path: str,
        clip_duration: float = 4.0,
        motion_fps: int = 30,
        audio_sr: int = 16000,
        split: str = "train",
        max_clips_per_file: Optional[int] = None,
        fbank_cache_path: Optional[str] = None,
        use_fbank_cache: bool = True,
    ):
        self.audio_dir = audio_dir
        self.clip_duration = clip_duration
        self.motion_fps = motion_fps
        self.audio_sr = audio_sr
        self.split = split
        self.max_clips_per_file = max_clips_per_file
        self.use_fbank_cache = bool(use_fbank_cache and fbank_cache_path and os.path.exists(fbank_cache_path))

        mean_std = np.load(mean_std_path)
        self.motion_mean = mean_std[0]
        self.motion_std = np.where(mean_std[1] < 1e-6, 1.0, mean_std[1])

        raw_motion = np.load(motion_npy_path, allow_pickle=True)
        self.motion_data = {item["file"]: item["pose"] for item in raw_motion}

        if self.use_fbank_cache:
            self.fbank_cache = h5py.File(fbank_cache_path, "r")
        else:
            self.fbank_cache = None

        self.pairs = []
        self._build_pairs()

    def _extract_base_name(self, filename: str):
        name = filename.replace(".bvh", "").replace(".wav", "")
        if "_mirror_" in name:
            return name.replace("_mirror_", "_"), True
        if name.endswith("_mirror"):
            return name[:-7], True
        return name, False

    def _get_audio_filename(self, base_name: str) -> Optional[str]:
        if self.use_fbank_cache:
            if base_name in self.fbank_cache:
                return base_name
            mirror_parts = base_name.rsplit("_", 3)
            if len(mirror_parts) >= 4:
                mirror_name = "_".join(mirror_parts[:-3]) + "_mirror_" + "_".join(mirror_parts[-3:])
                if mirror_name in self.fbank_cache:
                    return mirror_name
        else:
            audio_path = os.path.join(self.audio_dir, base_name + ".wav")
            if os.path.exists(audio_path):
                return base_name
            mirror_parts = base_name.rsplit("_", 3)
            if len(mirror_parts) >= 4:
                mirror_name = "_".join(mirror_parts[:-3]) + "_mirror_" + "_".join(mirror_parts[-3:])
                if os.path.exists(os.path.join(self.audio_dir, mirror_name + ".wav")):
                    return mirror_name
        return None

    def _build_pairs(self):
        clip_frames = int(self.clip_duration * self.motion_fps)
        for filename, pose in self.motion_data.items():
            base_name, is_motion_mirror = self._extract_base_name(filename)
            total_frames = pose.shape[0]
            audio_filename = self._get_audio_filename(base_name)
            if audio_filename is None or total_frames < clip_frames:
                continue

            if self.use_fbank_cache:
                audio_grp = self.fbank_cache[audio_filename]
                num_audio_clips = audio_grp.attrs["num_clips"]
                for clip_idx in range(num_audio_clips):
                    clip_key = f"clip_{clip_idx}"
                    if clip_key not in audio_grp:
                        continue
                    clip_grp = audio_grp[clip_key]
                    start_frame = clip_grp.attrs["start_frame"]
                    end_frame = clip_grp.attrs["end_frame"]
                    if end_frame > total_frames:
                        continue
                    self.pairs.append(
                        {
                            "motion_file": filename,
                            "audio_filename": audio_filename,
                            "fbank_clip_key": clip_key,
                            "start_frame": start_frame,
                            "is_motion_mirror": is_motion_mirror,
                            "base_name": base_name,
                        }
                    )
            else:
                num_clips = (total_frames - clip_frames) // clip_frames + 1
                if self.max_clips_per_file is not None:
                    num_clips = min(num_clips, self.max_clips_per_file)
                for i in range(num_clips):
                    if self.split == "train":
                        start_frame = random.randint(0, total_frames - clip_frames)
                    else:
                        start_frame = i * clip_frames
                    self.pairs.append(
                        {
                            "motion_file": filename,
                            "audio_filename": audio_filename,
                            "audio_path": os.path.join(self.audio_dir, audio_filename + ".wav"),
                            "start_frame": start_frame,
                            "is_motion_mirror": is_motion_mirror,
                            "base_name": base_name,
                        }
                    )

    def __len__(self):
        return len(self.pairs)

    def _compute_fbank(self, audio: np.ndarray) -> np.ndarray:
        waveform = torch.from_numpy(audio).float().unsqueeze(0) * (2**15)
        fbank = ta_kaldi.fbank(
            waveform,
            num_mel_bins=128,
            sample_frequency=self.audio_sr,
            frame_length=25,
            frame_shift=10,
        )
        fbank = (fbank - 15.41663) / (2 * 6.55582)
        return fbank.numpy()

    def _load_audio_clip(self, audio_path: str, start_frame: int) -> np.ndarray:
        start_time = start_frame / self.motion_fps
        end_time = start_time + self.clip_duration
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        if sr != self.audio_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.audio_sr)

        start_sample = int(start_time * self.audio_sr)
        end_sample = int(end_time * self.audio_sr)
        target_len = int(round(self.clip_duration * self.audio_sr))

        audio_clip = np.zeros(target_len, dtype=np.float32)
        segment = audio[start_sample:end_sample]
        copy_len = min(target_len, max(0, len(segment)))
        if copy_len > 0:
            audio_clip[:copy_len] = segment[:copy_len]

        return self._compute_fbank(audio_clip)

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        motion = self.motion_data[pair["motion_file"]]
        start_frame = pair["start_frame"]
        clip_frames = int(self.clip_duration * self.motion_fps)

        motion_clip = (motion[start_frame : start_frame + clip_frames].copy() - self.motion_mean) / self.motion_std
        if self.use_fbank_cache:
            fbank = self.fbank_cache[pair["audio_filename"]][pair["fbank_clip_key"]]["fbank"][:]
        else:
            fbank = self._load_audio_clip(pair["audio_path"], start_frame)

        return {
            "motion": torch.from_numpy(motion_clip).float(),
            "fbank": torch.from_numpy(fbank).float(),
            "base_name": pair["base_name"],
            "start_frame": start_frame,
            "is_motion_mirror": pair["is_motion_mirror"],
        }

    def __del__(self):
        try:
            if getattr(self, "fbank_cache", None) is not None:
                self.fbank_cache.close()
        except Exception:
            pass


class AudioMotionCollator:
    def __call__(self, batch):
        return {
            "motion": torch.stack([item["motion"] for item in batch]),
            "fbank": torch.stack([item["fbank"] for item in batch]),
            "base_names": [item["base_name"] for item in batch],
            "start_frames": [item["start_frame"] for item in batch],
            "is_motion_mirrors": [item["is_motion_mirror"] for item in batch],
        }


def get_dataloaders(
    train_motion_path: str,
    valid_motion_path: str,
    audio_dir: str,
    mean_std_path: str,
    batch_size: int = 32,
    num_workers: int = 4,
    clip_duration: float = 4.0,
    motion_fps: int = 30,
    audio_sr: int = 16000,
    fbank_cache_path: Optional[str] = None,
    use_fbank_cache: bool = True,
):
    train_dataset = AudioMotionDataset(
        motion_npy_path=train_motion_path,
        audio_dir=audio_dir,
        mean_std_path=mean_std_path,
        clip_duration=clip_duration,
        motion_fps=motion_fps,
        audio_sr=audio_sr,
        split="train",
        fbank_cache_path=fbank_cache_path,
        use_fbank_cache=use_fbank_cache,
    )
    valid_dataset = AudioMotionDataset(
        motion_npy_path=valid_motion_path,
        audio_dir=audio_dir,
        mean_std_path=mean_std_path,
        clip_duration=clip_duration,
        motion_fps=motion_fps,
        audio_sr=audio_sr,
        split="valid",
        fbank_cache_path=fbank_cache_path,
        use_fbank_cache=use_fbank_cache,
    )

    collator = AudioMotionCollator()
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    return train_loader, valid_loader
