"""
train.py — Main training script for RT-DETR on DOTA.

Usage:
    python train.py
    python train.py --config configs/rtdetr_dota.yaml
    python train.py --epochs 100 --batch_size 4
"""
import os
import sys
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
import yaml
import time
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from rtdetr.model import build_rtdetr
from rtdetr.criterion import HungarianMatcher, RTDETRCriterion
from data.dota_dataset import DOTADataset, collate_fn
from data.transforms import get_train_transforms, get_val_transforms


# ── helpers ────────────────────────────────────────────────────────────────────
def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(state, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, filename))


def train_one_epoch(model, criterion, optimizer, loader, device, epoch, writer, scaler, log_every=10):
    model.train()
    criterion.train()

    total_loss = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")

    for i, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            outputs = model(images)
            loss_dict = criterion(outputs, targets)
            loss = sum(criterion.weight_dict.get(k, 1.0) * v
                       for k, v in loss_dict.items()
                       if k in criterion.weight_dict)

        scaler.scale(loss).backward()
        
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        pbar.set_postfix(
            loss=f"{loss.item():.4f}", 
            CE=f"{loss_dict.get('loss_ce', 0):.4f}", 
            BBox=f"{loss_dict.get('loss_bbox', 0):.4f}", 
            GIoU=f"{loss_dict.get('loss_giou', 0):.4f}"
        )

        if (i + 1) % log_every == 0:
            global_step = epoch * len(loader) + i
            writer.add_scalar('train/loss', loss.item(), global_step)
            for k, v in loss_dict.items():
                writer.add_scalar(f'train/{k}', v.item() if hasattr(v, 'item') else v, global_step)

    return total_loss / len(loader)

@torch.no_grad()
@torch.no_grad()
def evaluate(model, criterion, loader, device, epoch, writer):
    model.eval()
    criterion.eval()

    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]")
    
    for images, targets in pbar:
        images = images.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in t.items()} for t in targets]

        outputs = model(images)
        loss_dict = criterion(outputs, targets)
        loss = sum(criterion.weight_dict.get(k, 1.0) * v
                   for k, v in loss_dict.items()
                   if k in criterion.weight_dict)
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        total_loss += loss.item()
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    writer.add_scalar('val/loss', avg_loss, epoch)
    return avg_loss


# ── main ───────────────────────────────────────────────────────────────────────
def main(args):
    cfg = load_config(args.config)

    # Override config with command-line args
    if args.epochs:
        cfg['training']['epochs'] = args.epochs
    if args.batch_size:
        cfg['training']['batch_size'] = args.batch_size
    if args.lr:
        cfg['training']['learning_rate'] = args.lr

    device = get_device()
    print(f"\n{'='*50}")
    print(f"  Device: {device}")
    print(f"  Epochs: {cfg['training']['epochs']}")
    print(f"  Batch size: {cfg['training']['batch_size']}")
    print(f"  Learning rate: {cfg['training']['learning_rate']}")
    print(f"{'='*50}\n")

    # ── Datasets ────────────────────────────────────────────────────────────────
    img_size = cfg['data']['img_size']
    base_split = "DOTA_IMGs_SPLIT"

    train_dataset = DOTADataset(
        image_dir=f"{base_split}/images/train",
        label_dir=f"{base_split}/labels/train_original",
        transforms=get_train_transforms(img_size),
        img_size=img_size
    )
    val_dataset = DOTADataset(
        image_dir=f"{base_split}/images/val",
        label_dir=f"{base_split}/labels/val_original",
        transforms=get_val_transforms(img_size),
        img_size=img_size
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    # ── Model ───────────────────────────────────────────────────────────────────
    model = build_rtdetr(
        num_classes=cfg['model']['num_classes'],
        hidden_dim=cfg['model']['hidden_dim'],
        num_queries=cfg['model']['num_queries'],
        num_decoder_layers=cfg['model']['num_decoder_layers'],
        pretrained_backbone=cfg['model']['pretrained_backbone']
    ).to(device)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss ────────────────────────────────────────────────────────────────────
    matcher = HungarianMatcher(
        cost_class=cfg['loss']['cost_class'],
        cost_bbox=cfg['loss']['cost_bbox'],
        cost_giou=cfg['loss']['cost_giou']
    )
    weight_dict = {
        'loss_ce':   cfg['loss']['weight_ce'],
        'loss_bbox': cfg['loss']['weight_bbox'],
        'loss_giou': cfg['loss']['weight_giou']
    }
    criterion = RTDETRCriterion(
        num_classes=cfg['model']['num_classes'],
        matcher=matcher,
        weight_dict=weight_dict
    ).to(device)

    # ── Optimizer & Scheduler ───────────────────────────────────────────────────
    param_groups = [
        {'params': [p for n, p in model.named_parameters()
                    if 'backbone' in n], 'lr': cfg['training']['learning_rate'] * 0.1},
        {'params': [p for n, p in model.named_parameters()
                    if 'backbone' not in n], 'lr': cfg['training']['learning_rate']}
    ]
    optimizer = torch.optim.AdamW(param_groups,
                                   weight_decay=cfg['training']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg['training']['lr_drop'],
        gamma=0.1
    )
    scaler = torch.amp.GradScaler('cuda')
    # ── Logging ─────────────────────────────────────────────────────────────────
    save_dir = cfg['output']['save_dir']
    log_dir  = os.path.join(save_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # ── Resume ──────────────────────────────────────────────────────────────────
    start_epoch = 0
    if args.resume:
        print(f"  Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1

    # ── Training Loop ───────────────────────────────────────────────────────────
    best_val_loss = float('inf')

    for epoch in range(start_epoch, cfg['training']['epochs']):
        print(f"\nEpoch {epoch}/{cfg['training']['epochs'] - 1}")
        print(f"  LR: {scheduler.get_last_lr()}")

        train_loss = train_one_epoch(
            model, criterion, optimizer, train_loader,
            device, epoch, writer, scaler,  
            log_every=cfg['output']['log_every']
        )

        val_loss = evaluate(model, criterion, val_loader, device, epoch, writer)

        scheduler.step()

        # Save checkpoint
        ckpt = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'val_loss': val_loss
        }

        if (epoch + 1) % cfg['output']['save_every'] == 0:
            save_checkpoint(ckpt, os.path.join(save_dir, 'checkpoints'),
                            f'epoch_{epoch:04d}.pth')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(ckpt, os.path.join(save_dir, 'checkpoints'), 'best.pth')
            print(f"  ✓ New best model saved (val_loss={best_val_loss:.4f})")

    writer.close()
    print("\nTraining complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RT-DETR on DOTA')
    parser.add_argument('--config',     default='configs/rtdetr_dota.yaml')
    parser.add_argument('--epochs',     type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr',         type=float, default=None)
    parser.add_argument('--resume',     type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    main(args)