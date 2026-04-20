"""
train.py - Fast Neural Style Transfer Training Script (AMD DirectML)
  Paper: Perceptual Losses for Real-Time Style Transfer (ECCV 2016)
"""

import argparse
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from models  import TransformerNet, Vgg16
from utils   import (gram_matrix, normalize_batch, load_image, save_image,
                     get_device, is_directml)
from dataset import ContentDataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Fast Neural Style Transfer - Training (ECCV 2016, AMD DirectML)'
    )
    p.add_argument('--style-image',  type=str, required=True,
                   help='Style image path')
    p.add_argument('--content-dir',  type=str,
                   default='./dataset/content_images',
                   help='Content image directory')
    p.add_argument('--output-dir',   type=str, default='./outputs',
                   help='Directory for intermediate images')
    p.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                   help='Model checkpoint directory')
    p.add_argument('--test-image',   type=str, default=None,
                   help='Fixed test image for visual monitoring')
    p.add_argument('--epochs',         type=int,   default=2)
    p.add_argument('--batch-size',     type=int,   default=4)
    p.add_argument('--lr',             type=float, default=1e-3,
                   help='Adam learning rate (default: 1e-3)')
    p.add_argument('--content-weight', type=float, default=1e5,
                   help='Content loss weight alpha (default: 1e5)')
    p.add_argument('--style-weight',   type=float, default=1e10,
                   help='Style loss weight beta (default: 1e10)')
    p.add_argument('--tv-weight',      type=float, default=1e-6,
                   help='Total Variation loss weight (default: 1e-6)')
    p.add_argument('--crop-size',      type=int,   default=256,
                   help='Input image crop size (default: 256)')
    p.add_argument('--style-size',     type=int,   default=384,
                   help='Resize style image to this size for Gram matrix (default: 384, larger=richer texture)')
    p.add_argument('--num-workers',    type=int,   default=4,
                   help='DataLoader worker count (default: 4)')
    p.add_argument('--log-interval',   type=int,   default=200,
                   help='Log every N batches (default: 200)')
    p.add_argument('--seed',           type=int,   default=42)
    p.add_argument('--lr-scheduler',   action='store_true', default=False,
                   help='Enable cosine annealing LR scheduler (off by default, matching reference)')
    p.add_argument('--max-steps',      type=int,   default=None,
                   help='Stop training after N steps (for quick testing)')
    return p


def total_variation_loss(y: torch.Tensor) -> torch.Tensor:
    diff_h = y[:, :, 1:, :] - y[:, :, :-1, :]
    diff_w = y[:, :, :, 1:] - y[:, :, :, :-1]
    return diff_h.abs().mean() + diff_w.abs().mean()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = get_device()
    use_dml = is_directml(device)

    output_dir     = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    dataset = ContentDataset(
        root=args.content_dir,
        crop_size=args.crop_size,
        augment=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(not use_dml and str(device).startswith('cuda')),
        drop_last=True,
    )
    print(f'[Data] {len(dataset)} content images, '
          f'batch_size={args.batch_size}, '
          f'steps/epoch={len(loader)}')

    transformer = TransformerNet().to(device)
    vgg         = Vgg16().to(device).eval()
    optimizer   = torch.optim.Adam(transformer.parameters(), lr=args.lr)
    mse_loss    = nn.MSELoss()

    scheduler = None
    if args.lr_scheduler:
        total_steps = args.epochs * len(loader)
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
        print(f'[Scheduler] Cosine annealing enabled (T_max={total_steps})')

    style_tensor = load_image(args.style_image, size=args.style_size).to(device)
    style_vgg_in = normalize_batch(style_tensor)
    with torch.no_grad():
        style_feats = vgg(style_vgg_in)

    style_gram_targets = {}
    for layer_name in ('relu1_2', 'relu2_2', 'relu3_3', 'relu4_3'):
        g = gram_matrix(style_feats[layer_name])
        style_gram_targets[layer_name] = g.expand(args.batch_size, -1, -1)

    print(f'[Style] Pre-computed Gram matrices from: {args.style_image}')

    test_tensor = None
    if args.test_image and Path(args.test_image).exists():
        test_tensor = load_image(args.test_image, size=512).to(device)
        print(f'[Test] Using {args.test_image} for visual monitoring.')

    global_step = 0
    style_name  = Path(args.style_image).stem
    loss_log = []

    for epoch in range(1, args.epochs + 1):
        transformer.train()
        epoch_content_loss = 0.0
        epoch_style_loss   = 0.0
        epoch_tv_loss      = 0.0
        t_start = time.time()

        for batch_idx, content_batch in enumerate(loader):
            content_batch = content_batch.to(device)
            optimizer.zero_grad()

            generated = transformer(content_batch)

            content_vgg_in   = normalize_batch(content_batch)
            generated_vgg_in = normalize_batch(generated)

            with torch.no_grad():
                content_feats = vgg(content_vgg_in)
            gen_feats = vgg(generated_vgg_in)

            content_loss = args.content_weight * mse_loss(
                gen_feats['relu3_3'],
                content_feats['relu3_3'].detach(),
            )

            style_loss = torch.tensor(0.0, device=device)
            for layer_name in ('relu1_2', 'relu2_2', 'relu3_3', 'relu4_3'):
                gen_gram    = gram_matrix(gen_feats[layer_name])
                target_gram = style_gram_targets[layer_name]
                if gen_gram.size(0) != target_gram.size(0):
                    target_gram = target_gram[:gen_gram.size(0)]
                style_loss = style_loss + mse_loss(gen_gram, target_gram.detach())
            style_loss = style_loss * args.style_weight

            tv_loss = args.tv_weight * total_variation_loss(generated)

            total_loss = content_loss + style_loss + tv_loss
            total_loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            c_val = content_loss.item()
            s_val = style_loss.item()
            t_val = tv_loss.item()
            epoch_content_loss += c_val
            epoch_style_loss   += s_val
            epoch_tv_loss      += t_val
            global_step        += 1

            if args.max_steps and global_step >= args.max_steps:
                print(f'[Debug] Reached --max-steps={args.max_steps}, stopping.')
                break

            if (batch_idx + 1) % args.log_interval == 0 or batch_idx == 0:
                elapsed = time.time() - t_start
                avg_c = epoch_content_loss / (batch_idx + 1)
                avg_s = epoch_style_loss   / (batch_idx + 1)
                avg_t = epoch_tv_loss      / (batch_idx + 1)
                cur_lr = optimizer.param_groups[0]['lr']
                # ETA estimation
                steps_done_epoch = batch_idx + 1
                steps_left_epoch = len(loader) - steps_done_epoch
                steps_left_total = steps_left_epoch + (args.epochs - epoch) * len(loader)
                sec_per_step = elapsed / steps_done_epoch if steps_done_epoch > 0 else 0
                eta_sec = steps_left_total * sec_per_step
                eta_min = eta_sec / 60
                eta_str = f'{eta_min:.0f}min' if eta_min < 120 else f'{eta_min/60:.1f}h'
                print(
                    f'Epoch [{epoch}/{args.epochs}]  '
                    f'Step [{batch_idx+1}/{len(loader)}]  '
                    f'Content: {avg_c:.2e}  '
                    f'Style: {avg_s:.2e}  '
                    f'TV: {avg_t:.2e}  '
                    f'LR: {cur_lr:.2e}  '
                    f'({elapsed:.1f}s, ETA {eta_str})'
                )

                loss_log.append({
                    'epoch': epoch,
                    'step': global_step,
                    'content_loss': avg_c,
                    'style_loss': avg_s,
                    'tv_loss': avg_t,
                })

                img_path = (
                    output_dir
                    / f'{style_name}_epoch{epoch}_step{global_step}.png'
                )
                save_image(generated[0].unsqueeze(0), img_path)

                if test_tensor is not None:
                    transformer.eval()
                    with torch.no_grad():
                        test_out = transformer(test_tensor)
                    save_image(
                        test_out,
                        output_dir / f'{style_name}_test_step{global_step}.png'
                    )
                    transformer.train()

        ckpt_path = checkpoint_dir / f'{style_name}_epoch{epoch}.pth'
        torch.save(transformer.state_dict(), ckpt_path)
        elapsed_total = time.time() - t_start
        print(
            f'\n[Epoch {epoch}] Done, {elapsed_total:.1f}s elapsed. '
            f'Model saved to {ckpt_path}\n'
        )

        if args.max_steps and global_step >= args.max_steps:
            break

    final_path = checkpoint_dir / f'{style_name}_final.pth'
    torch.save(transformer.state_dict(), final_path)
    print(f'[Done] Final model saved to {final_path}')

    log_path = output_dir / f'{style_name}_loss_log.json'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(loss_log, f, indent=2)
    print(f'[Log] Training loss log saved to {log_path}')


if __name__ == '__main__':
    args = build_parser().parse_args()
    train(args)
