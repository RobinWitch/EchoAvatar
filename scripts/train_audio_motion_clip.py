"""Train the Audio-Motion CLIP alignment reward model used in GRPO / PPO post-training."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.audio_motion_clip.dataset import get_dataloaders
from models.audio_motion_clip.models import InfoNCELoss, create_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train Audio-Motion CLIP alignment reward model.")
    parser.add_argument("--train-motion-path", type=str, default="./datasets/zm/train_processed_30fps.npy")
    parser.add_argument("--valid-motion-path", type=str, default="./datasets/zm/valid_processed_30fps.npy")
    parser.add_argument("--audio-dir", type=str, default="./datasets/zm/wav")
    parser.add_argument("--mean-std-path", type=str, default="./stats/body_mean_std_30fps.npy")
    parser.add_argument("--beats-ckpt", type=str, default="./ckpts/beats/BEATs_iter3_plus_AS2M.pt")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)

    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--motion-hidden-dim", type=int, default=512)
    parser.add_argument("--motion-num-layers", type=int, default=4)
    parser.add_argument("--motion-num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--freeze-beats", action="store_true")
    parser.add_argument("--finetune-beats-layers", type=int, default=-1)

    parser.add_argument("--clip-duration", type=float, default=4.0)
    parser.add_argument("--motion-fps", type=int, default=30)
    parser.add_argument("--audio-sr", type=int, default=16000)
    parser.add_argument("--motion-dim", type=int, default=531)
    parser.add_argument("--fbank-cache-path", type=str, default="./datasets/zm/fbank_cache.h5")
    parser.add_argument("--no-fbank-cache", action="store_true")

    parser.add_argument("--output-dir", type=str, default="./output_audio_motion_clip")
    parser.add_argument("--exp-name", type=str, default="full_train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_lr_scheduler(optimizer, warmup_epochs, total_epochs, min_lr, num_iter_per_epoch):
    warmup_steps = warmup_epochs * max(1, num_iter_per_epoch)
    total_steps = total_epochs * max(1, num_iter_per_epoch)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr, 0.5 * (1.0 + np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        exp_name = args.exp_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_dir = Path(args.output_dir) / exp_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        with open(self.exp_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)

        use_fbank_cache = (not args.no_fbank_cache) and bool(args.fbank_cache_path) and os.path.exists(
            args.fbank_cache_path
        )
        fbank_cache_path = args.fbank_cache_path if use_fbank_cache else None

        self.train_loader, self.valid_loader = get_dataloaders(
            train_motion_path=args.train_motion_path,
            valid_motion_path=args.valid_motion_path,
            audio_dir=args.audio_dir,
            mean_std_path=args.mean_std_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            clip_duration=args.clip_duration,
            motion_fps=args.motion_fps,
            audio_sr=args.audio_sr,
            fbank_cache_path=fbank_cache_path,
            use_fbank_cache=use_fbank_cache,
        )

        self.model = create_model(
            beats_ckpt_path=args.beats_ckpt,
            motion_input_dim=args.motion_dim,
            embed_dim=args.embed_dim,
            motion_hidden_dim=args.motion_hidden_dim,
            motion_num_layers=args.motion_num_layers,
            motion_num_heads=args.motion_num_heads,
            dropout=args.dropout,
            temperature=args.temperature,
            freeze_beats=args.freeze_beats,
            finetune_beats_layers=args.finetune_beats_layers,
        ).to(self.device)

        self.criterion = InfoNCELoss()
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.scheduler = get_lr_scheduler(
            self.optimizer,
            args.warmup_epochs,
            args.epochs,
            args.min_lr,
            len(self.train_loader) // args.gradient_accumulation_steps,
        )
        self.writer = SummaryWriter(self.exp_dir / "tensorboard")

        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        if args.resume:
            self.load_checkpoint(args.resume)

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        total_metrics = {}
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            fbank = batch["fbank"].to(self.device)
            motion = batch["motion"].to(self.device)
            audio_feat, motion_feat, logit_scale = self.model(motion=motion, fbank=fbank)
            loss, metrics = self.criterion(
                audio_feat,
                motion_feat,
                logit_scale,
                batch["base_names"],
                batch["start_frames"],
                batch["is_motion_mirrors"],
            )
            (loss / self.args.gradient_accumulation_steps).backward()

            if (batch_idx + 1) % self.args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            total_loss += metrics["loss"]
            for k, v in metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + v

            pbar.set_postfix(
                loss=f"{metrics['loss']:.4f}",
                acc=f"{0.5 * (metrics['acc_a2m'] + metrics['acc_m2a']):.4f}",
            )

        num_batches = max(1, len(self.train_loader))
        return total_loss / num_batches, {k: v / num_batches for k, v in total_metrics.items()}

    @torch.no_grad()
    def validate(self, epoch: int):
        self.model.eval()
        total_loss = 0.0
        total_metrics = {}
        for batch in tqdm(self.valid_loader, desc="Validating"):
            fbank = batch["fbank"].to(self.device)
            motion = batch["motion"].to(self.device)
            audio_feat, motion_feat, logit_scale = self.model(motion=motion, fbank=fbank)
            _, metrics = self.criterion(
                audio_feat,
                motion_feat,
                logit_scale,
                batch["base_names"],
                batch["start_frames"],
                batch["is_motion_mirrors"],
            )
            total_loss += metrics["loss"]
            for k, v in metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + v

        num_batches = max(1, len(self.valid_loader))
        avg_loss = total_loss / num_batches
        avg_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        self.writer.add_scalar("val/loss", avg_loss, epoch)
        return avg_loss, avg_metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
        }
        torch.save(checkpoint, self.exp_dir / "checkpoint_latest.pt")
        if (epoch + 1) % self.args.save_interval == 0:
            torch.save(checkpoint, self.exp_dir / f"checkpoint_epoch{epoch + 1}.pt")
        if is_best:
            torch.save(checkpoint, self.exp_dir / "checkpoint_best.pt")

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

    def train(self):
        for epoch in range(self.start_epoch, self.args.epochs):
            train_loss, _ = self.train_epoch(epoch)
            print(f"Epoch {epoch} Train Loss: {train_loss:.4f}")
            if (epoch + 1) % self.args.eval_interval == 0:
                val_loss, _ = self.validate(epoch)
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                print(f"Epoch {epoch} Valid Loss: {val_loss:.4f} (best: {self.best_val_loss:.4f})")
                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch, False)
        self.writer.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    Trainer(args).train()


if __name__ == "__main__":
    main()
