"""Audio-Motion CLIP models (BEATs audio encoder + Transformer motion encoder + InfoNCE loss)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from refers.beats.BEATs import BEATs, BEATsConfig


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(1)]
        return self.dropout(x)


class MotionEncoder(nn.Module):
    """Bidirectional Transformer encoder for 30 fps body motion sequences."""

    def __init__(
        self,
        input_dim: int = 531,
        hidden_dim: int = 512,
        output_dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 200,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.output_proj(x)
        x = self.layer_norm(x)
        return x


class AudioEncoder(nn.Module):
    """Audio encoder initialized from pretrained BEATs weights."""

    def __init__(
        self,
        beats_ckpt_path: str,
        output_dim: int = 768,
        freeze_beats: bool = False,
        finetune_layers: int = -1,
    ):
        super().__init__()

        checkpoint = torch.load(beats_ckpt_path, map_location="cpu")
        cfg = BEATsConfig(checkpoint["cfg"])
        self.beats = BEATs(cfg)
        self.beats.load_state_dict(checkpoint["model"])

        self.encoder_dim = cfg.encoder_embed_dim
        self.input_patch_size = cfg.input_patch_size

        if output_dim != self.encoder_dim:
            self.output_proj = nn.Linear(self.encoder_dim, output_dim)
        else:
            self.output_proj = nn.Identity()

        self.layer_norm = nn.LayerNorm(output_dim)

        if freeze_beats:
            for param in self.beats.parameters():
                param.requires_grad = False
        elif finetune_layers > 0:
            for param in self.beats.parameters():
                param.requires_grad = False
            for layer in self.beats.encoder.layers[-finetune_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            for param in self.beats.layer_norm.parameters():
                param.requires_grad = True

    def forward_fbank(self, fbank: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        fbank = fbank.unsqueeze(1)
        features = self.beats.patch_embedding(fbank)
        features = features.reshape(features.shape[0], features.shape[1], -1)
        features = features.transpose(1, 2)
        features = self.beats.layer_norm(features)

        if padding_mask is not None:
            padding_mask = self.beats.forward_padding_mask(features, padding_mask)

        if self.beats.post_extract_proj is not None:
            features = self.beats.post_extract_proj(features)

        x = self.beats.dropout_input(features)
        x, _ = self.beats.encoder(x, padding_mask=padding_mask)

        if padding_mask is not None and padding_mask.any():
            x[padding_mask] = 0
            x = x.sum(dim=1) / (~padding_mask).sum(dim=1).unsqueeze(-1)
        else:
            x = x.mean(dim=1)

        x = self.output_proj(x)
        x = self.layer_norm(x)
        return x

    def forward(
        self,
        audio: torch.Tensor = None,
        fbank: torch.Tensor = None,
        padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if fbank is not None:
            return self.forward_fbank(fbank, padding_mask)
        if audio is not None:
            features, _ = self.beats.extract_features(audio)
            features = features.mean(dim=1)
            features = self.output_proj(features)
            features = self.layer_norm(features)
            return features
        raise ValueError("Either audio or fbank must be provided")


class AudioMotionCLIP(nn.Module):
    """Audio-Motion contrastive alignment model."""

    def __init__(
        self,
        beats_ckpt_path: str,
        motion_input_dim: int = 531,
        embed_dim: int = 768,
        motion_hidden_dim: int = 512,
        motion_num_layers: int = 4,
        motion_num_heads: int = 8,
        dropout: float = 0.1,
        temperature: float = 0.07,
        freeze_beats: bool = False,
        finetune_beats_layers: int = -1,
    ):
        super().__init__()

        self.audio_encoder = AudioEncoder(
            beats_ckpt_path=beats_ckpt_path,
            output_dim=embed_dim,
            freeze_beats=freeze_beats,
            finetune_layers=finetune_beats_layers,
        )
        self.motion_encoder = MotionEncoder(
            input_dim=motion_input_dim,
            hidden_dim=motion_hidden_dim,
            output_dim=embed_dim,
            num_layers=motion_num_layers,
            num_heads=motion_num_heads,
            dropout=dropout,
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature))

    def encode_audio(self, audio=None, fbank=None) -> torch.Tensor:
        return self.audio_encoder(audio=audio, fbank=fbank)

    def encode_motion(self, motion: torch.Tensor) -> torch.Tensor:
        return self.motion_encoder(motion)

    def forward(self, motion: torch.Tensor, audio=None, fbank=None):
        audio_features = F.normalize(self.encode_audio(audio=audio, fbank=fbank), dim=-1)
        motion_features = F.normalize(self.encode_motion(motion), dim=-1)
        return audio_features, motion_features, self.logit_scale.exp()


class InfoNCELoss(nn.Module):
    """Symmetric InfoNCE loss treating mirrored variants of the same clip as positives."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        audio_features: torch.Tensor,
        motion_features: torch.Tensor,
        logit_scale: torch.Tensor,
        base_names=None,
        start_frames=None,
        is_motion_mirrors=None,
    ):
        batch_size = audio_features.size(0)
        device = audio_features.device
        logits = logit_scale * (audio_features @ motion_features.T)

        if base_names is None or start_frames is None:
            labels = torch.arange(batch_size, device=device)
            loss_a2m = F.cross_entropy(logits, labels)
            loss_m2a = F.cross_entropy(logits.T, labels)
        else:
            positive_mask = torch.zeros(batch_size, batch_size, dtype=torch.bool, device=device)
            for i in range(batch_size):
                for j in range(batch_size):
                    if base_names[i] == base_names[j] and start_frames[i] == start_frames[j]:
                        positive_mask[i, j] = True
            positive_mask.fill_diagonal_(True)

            soft_labels = positive_mask.float()
            soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)

            loss_a2m = -torch.sum(F.log_softmax(logits, dim=1) * soft_labels, dim=1).mean()
            loss_m2a = -torch.sum(F.log_softmax(logits.T, dim=1) * soft_labels.T, dim=1).mean()

        loss = 0.5 * (loss_a2m + loss_m2a)

        with torch.no_grad():
            pred_a2m = logits.argmax(dim=1)
            pred_m2a = logits.argmax(dim=0)
            labels = torch.arange(batch_size, device=device)
            acc_a2m = (pred_a2m == labels).float().mean()
            acc_m2a = (pred_m2a == labels).float().mean()

        metrics = {
            "loss": loss.item(),
            "loss_a2m": loss_a2m.item(),
            "loss_m2a": loss_m2a.item(),
            "acc_a2m": acc_a2m.item(),
            "acc_m2a": acc_m2a.item(),
            "logit_scale": logit_scale.item(),
        }
        return loss, metrics


def create_model(
    beats_ckpt_path: str = "./ckpts/beats/BEATs_iter3_plus_AS2M.pt",
    motion_input_dim: int = 531,
    embed_dim: int = 768,
    **kwargs,
) -> AudioMotionCLIP:
    return AudioMotionCLIP(
        beats_ckpt_path=beats_ckpt_path,
        motion_input_dim=motion_input_dim,
        embed_dim=embed_dim,
        **kwargs,
    )
