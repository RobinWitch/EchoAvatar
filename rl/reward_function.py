"""Body-part Motion RL (GRPO / PPO) reward functions for EchoAvatar (`verl` compatible).

Supports:
1. `compute_joint_velocity_reward_simple`: spatial key-joint velocity reward
2. `compute_motion_audio_similarity_reward`: `AudioMotionCLIP` cosine-similarity reward
3. `compute_combined_similarity_velocity_reward`: weighted combination of
   `AudioMotionCLIP` similarity, `MotionRewardModel` motion quality score, and optional joint velocity
"""

import os
import re
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import rotation_conversions as rc

DEFAULT_CKPT_LOWER = os.path.join(
    PROJECT_ROOT,
    "ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_lower_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_65000.pth",
)
DEFAULT_CKPT_UPPER = os.path.join(
    PROJECT_ROOT,
    "ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_upper_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_54000.pth",
)
DEFAULT_CKPT_HANDS = os.path.join(
    PROJECT_ROOT,
    "ckpts/body_rvqvae/"
    "RVQVAE_PoolingMLP_bp_hands_nb-code_512_commit-0.5_loss-pos-l1-0.02_"
    "loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_"
    "depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_"
    "dropout-0_num_quantizers-6_lookback-15/net_60000.pth",
)
DEFAULT_AUDIO_MOTION_CLIP_CKPT = os.path.join(
    PROJECT_ROOT, "output_audio_motion_clip/full_train/checkpoint_best.pt"
)
DEFAULT_BEATS_CKPT = os.path.join(PROJECT_ROOT, "ckpts/beats/BEATs_iter3_plus_AS2M.pt")

MOTION_NB_CODE = int(os.environ.get("MOTION_NB_CODE", 512))
MOTION_DIM_POSE = int(os.environ.get("MOTION_DIM_POSE", 531))
USE_MOTION_RVQ_NUM = int(os.environ.get("MOTION_RVQ_NUM", 6))
TOTAL_RVQ_NUM = USE_MOTION_RVQ_NUM * 3

_pose_mean = None
_pose_std = None

_motion_tokenizer_lower = None
_motion_tokenizer_upper = None
_motion_tokenizer_hands = None
_nb_code = MOTION_NB_CODE
_use_motion_rvq_num = USE_MOTION_RVQ_NUM
_total_rvq_num = TOTAL_RVQ_NUM
_motion_vocab_start_index = 156690

_default_skeleton = None
_parents = None

_lower_body_indices_feature_indices = None
_upper_body_indices_feature_indices = None
_hands_body_indices_feature_indices = None

_audio_motion_clip_model = None
_audio_motion_clip_ckpt_loaded = None
_audio_motion_clip_device = None

_motion_quality_reward_model = None

# Key joints: Elbow_L(55), Wrist_L(57), Elbow_R(16), Wrist_R(18), Knee_L(81), Ankle_L(83), Knee_R(3), Ankle_R(5)
KEY_JOINT_INDICES = [55, 57, 16, 18, 81, 83, 3, 5]


def _load_pose_mean_std():
    global _pose_mean, _pose_std
    if _pose_mean is None or _pose_std is None:
        mean_std_path = os.environ.get(
            "MOTION_MEAN_STD_PATH",
            os.path.join(PROJECT_ROOT, "stats", "body_mean_std_30fps.npy"),
        )
        mean, std = np.load(mean_std_path)
        _pose_mean = mean
        _pose_std = std + 1e-10
    return _pose_mean, _pose_std


def _load_skeleton_info():
    global _default_skeleton, _parents
    if _default_skeleton is None:
        meta_info_path = os.environ.get(
            "MOTION_META_INFO_PATH",
            os.path.join(PROJECT_ROOT, "stats", "zm_meta_info.npz"),
        )
        meta_info = np.load(meta_info_path)
        _default_skeleton = torch.tensor(meta_info["offsets"]).float()
        _parents = meta_info["parents"]
    return _default_skeleton, _parents


def _load_body_part_indices():
    global _lower_body_indices_feature_indices, _upper_body_indices_feature_indices, _hands_body_indices_feature_indices
    if _lower_body_indices_feature_indices is None:
        from process_zm_dataset import (
            hands_body_indices_feature_indices,
            lower_body_indices_feature_indices,
            upper_body_indices_feature_indices,
        )

        _lower_body_indices_feature_indices = lower_body_indices_feature_indices
        _upper_body_indices_feature_indices = upper_body_indices_feature_indices
        _hands_body_indices_feature_indices = hands_body_indices_feature_indices
    return (
        _lower_body_indices_feature_indices,
        _upper_body_indices_feature_indices,
        _hands_body_indices_feature_indices,
    )


def forward_kinematics(
    joint_rotations: torch.Tensor,
    rest_pose_skeleton: torch.Tensor,
    parents: np.ndarray,
) -> torch.Tensor:
    batch_size = joint_rotations.shape[0]
    joints_num = joint_rotations.shape[1]

    global_rotations = []
    global_positions = []
    for i in range(joints_num):
        parent = parents[i]
        if parent == -1:
            global_rotations.append(joint_rotations[:, i])
            global_positions.append(rest_pose_skeleton[i].expand(batch_size, 3))
        else:
            global_rotations.append(torch.bmm(global_rotations[parent], joint_rotations[:, i]))
            rotated_position = torch.matmul(
                global_rotations[parent], rest_pose_skeleton[i].unsqueeze(-1)
            ).squeeze(-1)
            global_positions.append(global_positions[parent] + rotated_position)

    return torch.stack(global_positions, dim=-2)


def init_motion_tokenizers(
    ckpt_path_lower: str,
    ckpt_path_upper: str,
    ckpt_path_hands: str,
    nb_code: int = 512,
    use_motion_rvq_num: int = 6,
    motion_vocab_start_index: int = 156690,
    dim_pose: int = 531,
):
    global _motion_tokenizer_lower, _motion_tokenizer_upper, _motion_tokenizer_hands
    global _nb_code, _use_motion_rvq_num, _total_rvq_num, _motion_vocab_start_index

    _nb_code = nb_code
    _use_motion_rvq_num = use_motion_rvq_num
    _total_rvq_num = use_motion_rvq_num * 3
    _motion_vocab_start_index = motion_vocab_start_index

    lower_indices, upper_indices, hands_indices = _load_body_part_indices()
    from models.vq.casual_vqvae import get_causal_attn_PoolingMLP4_rvqvae_model_cpu

    _motion_tokenizer_lower = get_causal_attn_PoolingMLP4_rvqvae_model_cpu(
        ckpt_path_lower,
        dim_pose=len(lower_indices),
        rvq_layer_num=use_motion_rvq_num,
        nb_code=nb_code,
    )
    _motion_tokenizer_upper = get_causal_attn_PoolingMLP4_rvqvae_model_cpu(
        ckpt_path_upper,
        dim_pose=len(upper_indices),
        rvq_layer_num=use_motion_rvq_num,
        nb_code=nb_code,
    )
    _motion_tokenizer_hands = get_causal_attn_PoolingMLP4_rvqvae_model_cpu(
        ckpt_path_hands,
        dim_pose=len(hands_indices),
        rvq_layer_num=use_motion_rvq_num,
        nb_code=nb_code,
    )

    if torch.cuda.is_available():
        _motion_tokenizer_lower = _motion_tokenizer_lower.cuda()
        _motion_tokenizer_upper = _motion_tokenizer_upper.cuda()
        _motion_tokenizer_hands = _motion_tokenizer_hands.cuda()

    _motion_tokenizer_lower.eval()
    _motion_tokenizer_upper.eval()
    _motion_tokenizer_hands.eval()

    _load_skeleton_info()
    return _motion_tokenizer_lower, _motion_tokenizer_upper, _motion_tokenizer_hands


def decode_bp_motion_tokens(motion_tokens_list):
    global _motion_tokenizer_lower, _motion_tokenizer_upper, _motion_tokenizer_hands
    global _use_motion_rvq_num, _total_rvq_num, _nb_code

    lower_indices, upper_indices, hands_indices = _load_body_part_indices()

    convert_to_tokenlist = [
        token_num - (i % _total_rvq_num) * _nb_code
        for i, token_num in enumerate(motion_tokens_list)
    ]

    convert_to_tokenlist_lower = []
    convert_to_tokenlist_upper = []
    convert_to_tokenlist_hands = []

    for i, code in enumerate(convert_to_tokenlist):
        idx_in_cycle = i % _total_rvq_num
        if idx_in_cycle < _use_motion_rvq_num:
            convert_to_tokenlist_lower.append(code)
        elif idx_in_cycle < _use_motion_rvq_num * 2:
            convert_to_tokenlist_upper.append(code)
        else:
            convert_to_tokenlist_hands.append(code)

    device = next(_motion_tokenizer_lower.parameters()).device
    with torch.no_grad():
        rec_lower_pose = _motion_tokenizer_lower.forward_decoder(
            torch.tensor(convert_to_tokenlist_lower, device=device).reshape(1, -1, _use_motion_rvq_num)
        )
        rec_upper_pose = _motion_tokenizer_upper.forward_decoder(
            torch.tensor(convert_to_tokenlist_upper, device=device).reshape(1, -1, _use_motion_rvq_num)
        )
        rec_hands_pose = _motion_tokenizer_hands.forward_decoder(
            torch.tensor(convert_to_tokenlist_hands, device=device).reshape(1, -1, _use_motion_rvq_num)
        )

    total_dim = 531
    rec_normal_pose = torch.zeros((1, rec_lower_pose.shape[1], total_dim), device=device)
    rec_normal_pose[..., lower_indices] = rec_lower_pose
    rec_normal_pose[..., upper_indices] = rec_upper_pose
    rec_normal_pose[..., hands_indices] = rec_hands_pose
    return rec_normal_pose


def get_joint_positions_from_normalized_motion(motion_normalized: torch.Tensor) -> np.ndarray:
    skeleton, parents = _load_skeleton_info()
    pose_mean, pose_std = _load_pose_mean_std()

    device = motion_normalized.device
    motion_unnorm = (
        motion_normalized * torch.from_numpy(pose_std).to(device)
        + torch.from_numpy(pose_mean).to(device)
    )

    bs, seq, _ = motion_unnorm.shape
    rot6d = motion_unnorm[..., :-3].reshape(bs, seq, 88, 6)
    rot_mat = rc.rotation_6d_to_matrix(rot6d).reshape(bs * seq, 88, 3, 3)

    joint_positions = forward_kinematics(rot_mat, skeleton.to(device), parents)
    joint_positions = joint_positions.reshape(bs, seq, 88, 3)
    return joint_positions.squeeze(0).detach().cpu().numpy()


def compute_joint_velocity_reward(
    joint_positions: np.ndarray,
    key_joint_indices: list | None = None,
    scale: float = 0.05,
) -> float:
    if joint_positions.shape[0] < 2:
        return 0.0
    if key_joint_indices is None:
        key_joint_indices = KEY_JOINT_INDICES

    key_positions = joint_positions[:, key_joint_indices, :]
    velocity = key_positions[1:] - key_positions[:-1]
    speed = np.sqrt(np.sum(velocity**2, axis=2))
    mean_speed = float(np.mean(speed))
    normalized_reward = 2.0 / (1.0 + np.exp(-mean_speed / scale)) - 1.0
    return float(np.clip(normalized_reward, 0.0, 1.0))


def compute_joint_velocity_reward_simple(
    data_source: str,
    solution_str: str,
    ground_truth: str = None,
    extra_info: dict = None,
    ckpt_path_lower: str = DEFAULT_CKPT_LOWER,
    ckpt_path_upper: str = DEFAULT_CKPT_UPPER,
    ckpt_path_hands: str = DEFAULT_CKPT_HANDS,
    nb_code: int = 512,
    use_motion_rvq_num: int = 6,
    motion_vocab_start_index: int = 156690,
    dim_pose: int = 531,
    velocity_scale: float = 0.05,
    min_tokens_required: int = 18,
    base_reward: float = 0.0,
    **kwargs,
) -> float:
    global _motion_tokenizer_lower
    total_rvq_num = use_motion_rvq_num * 3

    if _motion_tokenizer_lower is None:
        init_motion_tokenizers(
            ckpt_path_lower=ckpt_path_lower,
            ckpt_path_upper=ckpt_path_upper,
            ckpt_path_hands=ckpt_path_hands,
            nb_code=nb_code,
            use_motion_rvq_num=use_motion_rvq_num,
            motion_vocab_start_index=motion_vocab_start_index,
            dim_pose=dim_pose,
        )

    try:
        motion_tokens_list = re.findall(r"<\|motion_\d{4}\|>", solution_str)
        if len(motion_tokens_list) < min_tokens_required:
            return base_reward

        re_motion = [int(match[9:13]) for match in motion_tokens_list]
        valid_len = (len(re_motion) // total_rvq_num) * total_rvq_num
        if valid_len == 0:
            return base_reward

        motion_normalized = decode_bp_motion_tokens(re_motion[:valid_len])
        joint_positions = get_joint_positions_from_normalized_motion(motion_normalized)
        return float(
            compute_joint_velocity_reward(joint_positions, KEY_JOINT_INDICES, scale=velocity_scale)
        )
    except Exception as e:
        print(f"Error computing joint velocity reward: {e}")
        return base_reward


class MotionRewardModel(torch.nn.Module):
    """Transformer motion quality scorer outputting a scalar in [0, 1]."""

    def __init__(
        self,
        input_dim: int = 531,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        from models.timm_transformer.transformer import Block

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.input_proj = torch.nn.Linear(input_dim, hidden_dim)
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, 256, hidden_dim))
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.encoder = torch.nn.ModuleList(
            [
                Block(
                    dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    qk_norm=None,
                    drop_path=dropout * i / depth,
                    is_causal=False,
                )
                for i in range(depth)
            ]
        )

        self.norm = torch.nn.LayerNorm(hidden_dim)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, hidden_dim // 4),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 4, 1),
            torch.nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, torch.nn.LayerNorm):
                torch.nn.init.ones_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :T, :]
        for blk in self.encoder:
            x = blk(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def init_motion_quality_reward_model(
    reward_ckpt_path: str,
    input_dim: int = 531,
    hidden_dim: int = 512,
    depth: int = 4,
    num_heads: int = 8,
    mlp_ratio: float = 4.0,
    dropout: float = 0.1,
    device: str | None = None,
):
    global _motion_quality_reward_model
    if _motion_quality_reward_model is not None:
        return _motion_quality_reward_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MotionRewardModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
    )
    ckpt = torch.load(reward_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    _motion_quality_reward_model = model.to(device).eval()
    return _motion_quality_reward_model


@torch.no_grad()
def compute_motion_quality_score(
    motion_normalized: torch.Tensor,
    window_size: int = 120,
) -> float:
    global _motion_quality_reward_model
    if _motion_quality_reward_model is None:
        raise RuntimeError("Motion quality reward model is not initialized.")

    if motion_normalized.dim() == 2:
        motion_normalized = motion_normalized.unsqueeze(0)

    _, T, _ = motion_normalized.shape
    device = next(_motion_quality_reward_model.parameters()).device
    motion_normalized = motion_normalized.to(device).float()

    if T < window_size:
        pad_len = window_size - T
        motion_window = torch.nn.functional.pad(
            motion_normalized, (0, 0, 0, pad_len), mode="replicate"
        )
    else:
        motion_window = motion_normalized[:, :window_size, :]

    score = _motion_quality_reward_model(motion_window)
    return float(score.mean().detach().cpu().item())


def init_audio_motion_clip_model(
    ckpt_path: str = DEFAULT_AUDIO_MOTION_CLIP_CKPT,
    beats_ckpt_path: str = DEFAULT_BEATS_CKPT,
    device: str | None = None,
    embed_dim: int = 768,
    motion_input_dim: int = 531,
    motion_hidden_dim: int = 512,
    motion_num_layers: int = 4,
    motion_num_heads: int = 8,
    dropout: float = 0.1,
    temperature: float = 0.07,
):
    global _audio_motion_clip_model, _audio_motion_clip_ckpt_loaded, _audio_motion_clip_device

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if (
        _audio_motion_clip_model is not None
        and _audio_motion_clip_ckpt_loaded == ckpt_path
        and _audio_motion_clip_device == device
    ):
        return _audio_motion_clip_model

    from models.audio_motion_clip.models import create_model

    model = create_model(
        beats_ckpt_path=beats_ckpt_path,
        motion_input_dim=motion_input_dim,
        embed_dim=embed_dim,
        motion_hidden_dim=motion_hidden_dim,
        motion_num_layers=motion_num_layers,
        motion_num_heads=motion_num_heads,
        dropout=dropout,
        temperature=temperature,
        freeze_beats=False,
        finetune_beats_layers=-1,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    _audio_motion_clip_model = model
    _audio_motion_clip_ckpt_loaded = ckpt_path
    _audio_motion_clip_device = device
    return _audio_motion_clip_model


@torch.no_grad()
def compute_motion_audio_dot(
    motion_normalized: torch.Tensor,
    audio_emb: np.ndarray | list,
    model=None,
) -> float:
    global _audio_motion_clip_model, _audio_motion_clip_device

    if model is None:
        if _audio_motion_clip_model is None:
            raise RuntimeError("AudioMotionCLIP is not initialized.")
        model = _audio_motion_clip_model

    device = _audio_motion_clip_device or ("cuda" if torch.cuda.is_available() else "cpu")
    if motion_normalized.dim() == 2:
        motion_normalized = motion_normalized.unsqueeze(0)
    motion_normalized = motion_normalized.to(device).float()

    motion_feat = torch.nn.functional.normalize(model.encode_motion(motion_normalized), dim=-1)

    if isinstance(audio_emb, list):
        audio_emb = np.array(audio_emb, dtype=np.float32)
    audio_feat = torch.from_numpy(audio_emb).to(device).float()
    if audio_feat.dim() == 1:
        audio_feat = audio_feat.unsqueeze(0)
    audio_feat = torch.nn.functional.normalize(audio_feat, dim=-1)

    return float((motion_feat * audio_feat).sum(dim=-1).item())


def compute_motion_audio_similarity_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str = None,
    extra_info: dict = None,
    ckpt_path_lower: str = DEFAULT_CKPT_LOWER,
    ckpt_path_upper: str = DEFAULT_CKPT_UPPER,
    ckpt_path_hands: str = DEFAULT_CKPT_HANDS,
    nb_code: int = 512,
    use_motion_rvq_num: int = 6,
    motion_vocab_start_index: int = 156690,
    dim_pose: int = 531,
    audio_motion_clip_ckpt_path: str = DEFAULT_AUDIO_MOTION_CLIP_CKPT,
    audio_motion_clip_beats_ckpt_path: str = DEFAULT_BEATS_CKPT,
    audio_motion_clip_embed_dim: int = 768,
    min_tokens_required: int = 18,
    base_reward: float = 0.0,
    return_dict: bool = True,
    **kwargs,
):
    global _motion_tokenizer_lower, _audio_motion_clip_model
    total_rvq_num = use_motion_rvq_num * 3

    if _motion_tokenizer_lower is None:
        init_motion_tokenizers(
            ckpt_path_lower=ckpt_path_lower,
            ckpt_path_upper=ckpt_path_upper,
            ckpt_path_hands=ckpt_path_hands,
            nb_code=nb_code,
            use_motion_rvq_num=use_motion_rvq_num,
            motion_vocab_start_index=motion_vocab_start_index,
            dim_pose=dim_pose,
        )

    if _audio_motion_clip_model is None:
        init_audio_motion_clip_model(
            ckpt_path=audio_motion_clip_ckpt_path,
            beats_ckpt_path=audio_motion_clip_beats_ckpt_path,
            embed_dim=audio_motion_clip_embed_dim,
        )

    def _pack(score: float, similarity: float, similarity_01: float, similarity_loss: float):
        if not return_dict:
            return float(score)
        return {
            "score": float(score),
            "similarity": float(similarity),
            "similarity_01": float(similarity_01),
            "audio_loss": float(similarity_loss),
            "similarity_loss": float(similarity_loss),
        }

    try:
        if extra_info is None or extra_info.get("audio_feature") is None:
            base_loss = 1.0 - float(np.clip(base_reward, 0.0, 1.0))
            return _pack(base_reward, base_reward, base_reward, base_loss)

        motion_tokens_list = re.findall(r"<\|motion_\d{4}\|>", solution_str)
        if len(motion_tokens_list) < min_tokens_required:
            base_loss = 1.0 - float(np.clip(base_reward, 0.0, 1.0))
            return _pack(base_reward, base_reward, base_reward, base_loss)

        re_motion = [int(match[9:13]) for match in motion_tokens_list]
        valid_len = (len(re_motion) // total_rvq_num) * total_rvq_num
        if valid_len == 0:
            base_loss = 1.0 - float(np.clip(base_reward, 0.0, 1.0))
            return _pack(base_reward, base_reward, base_reward, base_loss)

        motion_normalized = decode_bp_motion_tokens(re_motion[:valid_len])
        dot = float(np.clip(compute_motion_audio_dot(motion_normalized, extra_info["audio_feature"]), -1.0, 1.0))
        dot_01 = float(np.clip((dot + 1.0) / 2.0, 0.0, 1.0))
        return _pack(dot, dot, dot_01, 1.0 - dot_01)
    except Exception as e:
        print(f"Error computing motion-audio similarity reward: {e}")
        base_loss = 1.0 - float(np.clip(base_reward, 0.0, 1.0))
        return _pack(base_reward, base_reward, base_reward, base_loss)


def compute_combined_similarity_velocity_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str = None,
    extra_info: dict = None,
    ckpt_path_lower: str = DEFAULT_CKPT_LOWER,
    ckpt_path_upper: str = DEFAULT_CKPT_UPPER,
    ckpt_path_hands: str = DEFAULT_CKPT_HANDS,
    nb_code: int = 512,
    use_motion_rvq_num: int = 6,
    motion_vocab_start_index: int = 156690,
    dim_pose: int = 531,
    audio_motion_clip_ckpt_path: str = DEFAULT_AUDIO_MOTION_CLIP_CKPT,
    audio_motion_clip_beats_ckpt_path: str = DEFAULT_BEATS_CKPT,
    audio_motion_clip_embed_dim: int = 768,
    min_tokens_required: int = 18,
    base_reward: float = 0.0,
    velocity_scale: float = 0.05,
    similarity_weight: float = 1.0,
    velocity_weight: float = 0.0,
    motion_quality_reward_ckpt_path: str | None = None,
    motion_quality_hidden_dim: int = 512,
    motion_quality_depth: int = 4,
    motion_quality_window_size: int = 120,
    motion_quality_weight: float = 0.0,
    **kwargs,
) -> dict:
    global _motion_tokenizer_lower, _audio_motion_clip_model, _motion_quality_reward_model
    total_rvq_num = use_motion_rvq_num * 3

    if _motion_tokenizer_lower is None:
        init_motion_tokenizers(
            ckpt_path_lower=ckpt_path_lower,
            ckpt_path_upper=ckpt_path_upper,
            ckpt_path_hands=ckpt_path_hands,
            nb_code=nb_code,
            use_motion_rvq_num=use_motion_rvq_num,
            motion_vocab_start_index=motion_vocab_start_index,
            dim_pose=dim_pose,
        )

    if _audio_motion_clip_model is None:
        init_audio_motion_clip_model(
            ckpt_path=audio_motion_clip_ckpt_path,
            beats_ckpt_path=audio_motion_clip_beats_ckpt_path,
            embed_dim=audio_motion_clip_embed_dim,
        )

    try:
        audio_feature = extra_info.get("audio_feature") if extra_info is not None else None
        motion_tokens_list = re.findall(r"<\|motion_\d{4}\|>", solution_str)
        if len(motion_tokens_list) < min_tokens_required:
            return {
                "score": float(base_reward),
                "similarity_reward": float(base_reward),
                "velocity_reward": float(base_reward),
            }

        re_motion = [int(match[9:13]) for match in motion_tokens_list]
        valid_len = (len(re_motion) // total_rvq_num) * total_rvq_num
        if valid_len == 0:
            return {
                "score": float(base_reward),
                "similarity_reward": float(base_reward),
                "velocity_reward": float(base_reward),
            }

        motion_normalized = decode_bp_motion_tokens(re_motion[:valid_len])

        similarity_reward = float(base_reward)
        if audio_feature is not None:
            similarity_reward = float(
                np.clip(compute_motion_audio_dot(motion_normalized, audio_feature), -1.0, 1.0)
            )

        velocity_reward = 0.0
        if velocity_weight != 0.0:
            joint_positions = get_joint_positions_from_normalized_motion(motion_normalized)
            velocity_reward = compute_joint_velocity_reward(
                joint_positions, KEY_JOINT_INDICES, scale=velocity_scale
            )

        motion_quality_score = 0.0
        motion_quality_loss = 0.0
        if motion_quality_reward_ckpt_path is not None and motion_quality_weight != 0.0:
            if _motion_quality_reward_model is None:
                init_motion_quality_reward_model(
                    reward_ckpt_path=motion_quality_reward_ckpt_path,
                    input_dim=dim_pose,
                    hidden_dim=motion_quality_hidden_dim,
                    depth=motion_quality_depth,
                )
            motion_quality_score = compute_motion_quality_score(
                motion_normalized, window_size=motion_quality_window_size
            )
            motion_quality_loss = 1.0 - float(np.clip(motion_quality_score, 0.0, 1.0))

        combined_score = (
            similarity_weight * float(similarity_reward)
            + motion_quality_weight * float(motion_quality_score)
            + velocity_weight * float(velocity_reward)
        )

        sim_loss = float(1.0 - float(np.clip((float(similarity_reward) + 1.0) / 2.0, 0.0, 1.0)))
        return {
            "score": float(combined_score),
            "similarity_reward": float(similarity_reward),
            "velocity_reward": float(velocity_reward),
            "audio_loss": sim_loss,
            "similarity_loss": sim_loss,
            "motion_quality_score": float(motion_quality_score),
            "motion_quality_loss": float(motion_quality_loss),
        }
    except Exception as e:
        print(f"Error computing combined RL reward: {e}")
        return {
            "score": float(base_reward),
            "similarity_reward": float(base_reward),
            "velocity_reward": float(base_reward),
            "audio_loss": float(base_reward),
            "similarity_loss": float(base_reward),
            "motion_quality_score": float(base_reward),
            "motion_quality_loss": float(base_reward),
        }
