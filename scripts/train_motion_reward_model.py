"""Train the Motion Quality Reward Model (0-1 score) based on FID-ordered RVQ corruption."""

import argparse
import glob
import json
import logging
import os
import sys
import warnings

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from torch.utils.tensorboard import SummaryWriter

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.timm_transformer.transformer import Block
from models.vq.casual_vqvae import get_causal_attn_PoolingMLP4_rvqvae_model
from process_zm_dataset import (
    hands_body_indices_feature_indices,
    lower_body_indices_feature_indices,
    upper_body_indices_feature_indices,
)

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


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected true/false, 1/0, yes/no, or on/off.")


def _resolve_vq_checkpoint(explicit_path, default_path: str, body_part: str) -> str:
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
        f"Could not find {body_part} RVQ-VAE checkpoint at '{default_path}'. Pass --rvq-ckpt-{body_part} explicitly."
    )


def get_logger(out_dir: str):
    logger = logging.getLogger("MotionReward")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_hdlr = logging.FileHandler(os.path.join(out_dir, "run.log"))
    file_hdlr.setFormatter(formatter)
    strm_hdlr = logging.StreamHandler(sys.stdout)
    strm_hdlr.setFormatter(formatter)
    logger.addHandler(file_hdlr)
    logger.addHandler(strm_hdlr)
    return logger


def get_args_parser():
    parser = argparse.ArgumentParser(
        description="Motion Quality Reward Model Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--window-size", type=int, default=120, help="4s @ 30fps = 120 frames")
    parser.add_argument("--train-motion-path", type=str, default="./datasets/zm/train_processed_30fps.npy")
    parser.add_argument("--valid-motion-path", type=str, default="./datasets/zm/valid_processed_30fps.npy")
    parser.add_argument("--mean-std-path", type=str, default="./stats/body_mean_std_30fps.npy")

    parser.add_argument("--total-iter", default=100000, type=int)
    parser.add_argument("--warm-up-iter", default=1000, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr-scheduler", default=[50000, 80000], nargs="+", type=int)
    parser.add_argument("--gamma", default=0.1, type=float)
    parser.add_argument("--weight-decay", default=0.01, type=float)

    parser.add_argument("--code-dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--rvq-ckpt-lower", type=str, default=None)
    parser.add_argument("--rvq-ckpt-upper", type=str, default=None)
    parser.add_argument("--rvq-ckpt-hands", type=str, default=None)
    parser.add_argument("--nb-code", type=int, default=512)
    parser.add_argument("--rvq-layer-num", type=int, default=6)

    parser.add_argument("--resume-pth", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="output_reward_model/")
    parser.add_argument("--exp-name", type=str, default="MotionRewardModel")
    parser.add_argument("--print-iter", default=100, type=int)
    parser.add_argument("--eval-iter", default=1000, type=int)
    parser.add_argument("--save-iter", default=5000, type=int)
    parser.add_argument("--seed", default=123, type=int)

    parser.add_argument("--wandb-project", type=str, default="motion_reward_model")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument(
        "--use-wandb",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=False,
        metavar="BOOL",
    )
    return parser.parse_args()


class MotionRewardModel(nn.Module):
    """Bidirectional Transformer quality scorer mapping (B, T, 531) motions to [0, 1]."""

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
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.encoder = nn.ModuleList(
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
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, t, _ = x.shape
        x = self.input_proj(x) + self.pos_embed[:, :t, :]
        for blk in self.encoder:
            x = blk(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


class MotionRewardDataset(torch.utils.data.Dataset):
    PROBS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    def __init__(self, motion_npy_path: str, mean_std_path: str, mode: str, window_size: int = 120):
        self.mode = mode
        self.window_size = window_size

        mean, std = np.load(mean_std_path)
        self.mean = mean
        self.std = std + 1e-10

        raw_data = np.load(motion_npy_path, allow_pickle=True)
        self.data = []
        for item in raw_data:
            pose = item["pose"]
            if pose.shape[0] >= window_size:
                self.data.append(torch.tensor((pose - self.mean) / self.std).float())

        self.ori_data_len = len(self.data)
        self.sample_types = (
            ["gt", "rvq_6"]
            + [f"corrupt_uniform_{p}" for p in self.PROBS]
            + [f"corrupt_hierarchical_{p}" for p in self.PROBS]
        )
        weights = np.array([0.1, 0.1] + [0.4 / 10] * 10 + [0.4 / 10] * 10, dtype=np.float64)
        self.sample_weights = weights / weights.sum()

    def __len__(self):
        return len(self.data) * (20 if self.mode == "train" else 5)

    def __getitem__(self, idx: int):
        motion = self.data[idx % self.ori_data_len]
        start_frame = np.random.randint(0, motion.shape[0] - self.window_size) if motion.shape[0] > self.window_size else 0
        motion_window = motion[start_frame : start_frame + self.window_size].clone()
        valid_len = (motion_window.shape[0] // 8) * 8
        motion_window = motion_window[:valid_len]
        sample_type = np.random.choice(self.sample_types, p=self.sample_weights)
        return motion_window, sample_type


def create_collate_fn(motion_tokenizers, nb_code, window_size, feature_indices):
    motion_tokenizer_lower, motion_tokenizer_upper, motion_tokenizer_hands = motion_tokenizers
    lower_indices, upper_indices, hands_indices = feature_indices

    gt_score = 0.97
    rvq_score = 0.91
    corrupt_uniform_scores = {
        0.1: 0.76, 0.2: 0.58, 0.3: 0.36, 0.4: 0.30, 0.5: 0.24,
        0.6: 0.18, 0.7: 0.12, 0.8: 0.06, 0.9: 0.02, 1.0: 0.00,
    }
    corrupt_hierarchical_scores = {
        0.1: 0.88, 0.2: 0.84, 0.3: 0.79, 0.4: 0.75, 0.5: 0.70,
        0.6: 0.64, 0.7: 0.57, 0.8: 0.52, 0.9: 0.46, 1.0: 0.40,
    }

    def corrupt_tokens_uniform(token_tensor, prob, local_nb_code):
        corrupted = token_tensor.clone()
        mask = torch.rand_like(corrupted.float()) < prob
        random_tokens = torch.randint(0, local_nb_code, corrupted.shape, device=corrupted.device)
        return torch.where(mask, random_tokens, corrupted)

    def corrupt_tokens_hierarchical(token_tensor, prob, local_nb_code):
        corrupted = token_tensor.clone()
        batch_size, seq_len, num_layers = corrupted.shape
        for b in range(batch_size):
            num_to_corrupt = int(seq_len * prob)
            if num_to_corrupt == 0:
                continue
            timestep_indices = torch.randperm(seq_len, device=corrupted.device)[:num_to_corrupt]
            for t in timestep_indices:
                cascade_start = torch.randint(0, num_layers, (1,), device=corrupted.device).item()
                for layer_idx in range(cascade_start, num_layers):
                    corrupted[b, t, layer_idx] = torch.randint(
                        0, local_nb_code, (1,), device=corrupted.device
                    ).item()
        return corrupted

    def encode_bodypart(motion_batch):
        tokens_lower, _ = motion_tokenizer_lower.encode(motion_batch[..., lower_indices])
        tokens_upper, _ = motion_tokenizer_upper.encode(motion_batch[..., upper_indices])
        tokens_hands, _ = motion_tokenizer_hands.encode(motion_batch[..., hands_indices])
        return tokens_lower, tokens_upper, tokens_hands

    def decode_bodypart(tokens_lower, tokens_upper, tokens_hands, total_dim=531):
        pred_lower = motion_tokenizer_lower.forward_decoder(tokens_lower)
        pred_upper = motion_tokenizer_upper.forward_decoder(tokens_upper)
        pred_hands = motion_tokenizer_hands.forward_decoder(tokens_hands)
        pred = torch.zeros(
            pred_lower.shape[0], pred_lower.shape[1], total_dim,
            device=pred_lower.device, dtype=pred_lower.dtype,
        )
        pred[..., lower_indices] = pred_lower
        pred[..., upper_indices] = pred_upper
        pred[..., hands_indices] = pred_hands
        return pred

    def _pad_or_trim(seq_tensor: torch.Tensor) -> torch.Tensor:
        if seq_tensor.shape[0] < window_size:
            pad_len = window_size - seq_tensor.shape[0]
            seq_tensor = torch.nn.functional.pad(seq_tensor, (0, 0, 0, pad_len), mode="replicate")
        return seq_tensor[:window_size]

    def collate_fn(batch):
        motions, scores = [], []
        gt_motions, rvq6_motions = [], []
        corrupt_uniform_groups = {p: [] for p in MotionRewardDataset.PROBS}
        corrupt_hierarchical_groups = {p: [] for p in MotionRewardDataset.PROBS}

        for motion, sample_type in batch:
            if sample_type == "gt":
                gt_motions.append(motion)
            elif sample_type == "rvq_6":
                rvq6_motions.append(motion)
            elif sample_type.startswith("corrupt_uniform_"):
                corrupt_uniform_groups[float(sample_type.split("_")[2])].append(motion)
            elif sample_type.startswith("corrupt_hierarchical_"):
                corrupt_hierarchical_groups[float(sample_type.split("_")[2])].append(motion)

        for motion in gt_motions:
            motions.append(_pad_or_trim(motion))
            scores.append(gt_score)

        with torch.no_grad():
            if rvq6_motions:
                recon_batch = decode_bodypart(*encode_bodypart(torch.stack(rvq6_motions).cuda()))
                for i in range(recon_batch.shape[0]):
                    motions.append(_pad_or_trim(recon_batch[i].cpu()))
                    scores.append(rvq_score)

            for prob, motion_list in corrupt_uniform_groups.items():
                if not motion_list:
                    continue
                tl, tu, th = encode_bodypart(torch.stack(motion_list).cuda())
                recon_batch = decode_bodypart(
                    corrupt_tokens_uniform(tl, prob, nb_code),
                    corrupt_tokens_uniform(tu, prob, nb_code),
                    corrupt_tokens_uniform(th, prob, nb_code),
                )
                for i in range(recon_batch.shape[0]):
                    motions.append(_pad_or_trim(recon_batch[i].cpu()))
                    scores.append(corrupt_uniform_scores[prob])

            for prob, motion_list in corrupt_hierarchical_groups.items():
                if not motion_list:
                    continue
                tl, tu, th = encode_bodypart(torch.stack(motion_list).cuda())
                recon_batch = decode_bodypart(
                    corrupt_tokens_hierarchical(tl, prob, nb_code),
                    corrupt_tokens_hierarchical(tu, prob, nb_code),
                    corrupt_tokens_hierarchical(th, prob, nb_code),
                )
                for i in range(recon_batch.shape[0]):
                    motions.append(_pad_or_trim(recon_batch[i].cpu()))
                    scores.append(corrupt_hierarchical_scores[prob])

        return torch.stack(motions), torch.tensor(scores, dtype=torch.float32).unsqueeze(1)

    return collate_fn


def cycle(iterable):
    while True:
        for x in iterable:
            yield x


def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr


def validate(model, valid_loader, criterion):
    model.eval()
    total_loss, total_mae, num_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for motion, score in valid_loader:
            motion, score = motion.cuda().float(), score.cuda().float()
            pred_score = model(motion)
            total_loss += criterion(pred_score, score).item()
            total_mae += torch.abs(pred_score - score).mean().item()
            num_batches += 1
    model.train()
    return {"loss": total_loss / max(1, num_batches), "mae": total_mae / max(1, num_batches)}


def main():
    args = get_args_parser()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir = os.path.join(
        args.out_dir,
        f"{args.exp_name}_depth-{args.depth}_dim-{args.code_dim}_lr-{args.lr}_bs-{args.batch_size}",
    )
    os.makedirs(args.out_dir, exist_ok=True)
    logger = get_logger(args.out_dir)
    writer = SummaryWriter(args.out_dir)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

    if args.use_wandb:
        wandb.login()
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            name=f"{args.exp_name}_depth-{args.depth}_dim-{args.code_dim}",
            dir=args.out_dir,
        )

    ckpt_lower = _resolve_vq_checkpoint(args.rvq_ckpt_lower, DEFAULT_CKPT_LOWER, "lower")
    ckpt_upper = _resolve_vq_checkpoint(args.rvq_ckpt_upper, DEFAULT_CKPT_UPPER, "upper")
    ckpt_hands = _resolve_vq_checkpoint(args.rvq_ckpt_hands, DEFAULT_CKPT_HANDS, "hands")

    motion_tokenizer_lower = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_lower, len(lower_body_indices_feature_indices), args.rvq_layer_num, args.nb_code
    ).eval()
    motion_tokenizer_upper = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_upper, len(upper_body_indices_feature_indices), args.rvq_layer_num, args.nb_code
    ).eval()
    motion_tokenizer_hands = get_causal_attn_PoolingMLP4_rvqvae_model(
        ckpt_hands, len(hands_body_indices_feature_indices), args.rvq_layer_num, args.nb_code
    ).eval()
    for tok in (motion_tokenizer_lower, motion_tokenizer_upper, motion_tokenizer_hands):
        for p in tok.parameters():
            p.requires_grad = False

    train_dataset = MotionRewardDataset(args.train_motion_path, args.mean_std_path, "train", args.window_size)
    valid_dataset = MotionRewardDataset(args.valid_motion_path, args.mean_std_path, "valid", args.window_size)
    collate_fn = create_collate_fn(
        (motion_tokenizer_lower, motion_tokenizer_upper, motion_tokenizer_hands),
        args.nb_code,
        args.window_size,
        (lower_body_indices_feature_indices, upper_body_indices_feature_indices, hands_body_indices_feature_indices),
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, collate_fn=collate_fn
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=collate_fn
    )
    train_loader_iter = cycle(train_loader)

    model = MotionRewardModel(
        input_dim=531,
        hidden_dim=args.code_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    )
    if args.resume_pth:
        ckpt = torch.load(args.resume_pth, map_location="cpu")
        model.load_state_dict(ckpt["net"], strict=True)
    model.train().cuda()

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_scheduler, gamma=args.gamma)
    criterion = nn.SmoothL1Loss()

    avg_loss, avg_mae, best_val_loss = 0.0, 0.0, float("inf")
    for nb_iter in range(1, args.warm_up_iter):
        optimizer, current_lr = update_lr_warm_up(optimizer, nb_iter, args.warm_up_iter, args.lr)
        motion, score = next(train_loader_iter)
        motion, score = motion.cuda().float(), score.cuda().float()
        pred_score = model(motion)
        loss = criterion(pred_score, score)
        mae = torch.abs(pred_score - score).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        avg_loss += loss.item()
        avg_mae += mae.item()
        if nb_iter % args.print_iter == 0:
            logger.info(
                f"WarmUp Iter {nb_iter}: lr={current_lr:.6f} loss={avg_loss / args.print_iter:.5f} mae={avg_mae / args.print_iter:.4f}"
            )
            avg_loss, avg_mae = 0.0, 0.0

    avg_loss, avg_mae = 0.0, 0.0
    for nb_iter in range(args.warm_up_iter, args.warm_up_iter + args.total_iter + 1):
        motion, score = next(train_loader_iter)
        motion, score = motion.cuda().float(), score.cuda().float()
        pred_score = model(motion)
        loss = criterion(pred_score, score)
        mae = torch.abs(pred_score - score).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        avg_loss += loss.item()
        avg_mae += mae.item()

        if nb_iter % args.print_iter == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            l_val, m_val = avg_loss / args.print_iter, avg_mae / args.print_iter
            writer.add_scalar("./Train/Loss", l_val, nb_iter)
            writer.add_scalar("./Train/MAE", m_val, nb_iter)
            if args.use_wandb:
                wandb.log({"train/loss": l_val, "train/mae": m_val, "learning_rate": current_lr}, step=nb_iter)
            logger.info(f"Train Iter {nb_iter}: lr={current_lr:.6f} loss={l_val:.5f} mae={m_val:.4f}")
            avg_loss, avg_mae = 0.0, 0.0

        if nb_iter % args.eval_iter == 0:
            val_metrics = validate(model, valid_loader, criterion)
            writer.add_scalar("./Valid/Loss", val_metrics["loss"], nb_iter)
            writer.add_scalar("./Valid/MAE", val_metrics["mae"], nb_iter)
            if args.use_wandb:
                wandb.log({"valid/loss": val_metrics["loss"], "valid/mae": val_metrics["mae"]}, step=nb_iter)
            logger.info(f"Valid Iter {nb_iter}: loss={val_metrics['loss']:.5f} mae={val_metrics['mae']:.4f}")
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save({"net": model.state_dict()}, os.path.join(args.out_dir, "net_best.pth"))

        if nb_iter % args.save_iter == 0:
            torch.save({"net": model.state_dict()}, os.path.join(args.out_dir, f"net_{nb_iter}.pth"))

    torch.save({"net": model.state_dict()}, os.path.join(args.out_dir, "net_final.pth"))
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
