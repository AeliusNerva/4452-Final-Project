"""
inference.py — Run RT-DETR on a single image and visualize results.

Usage:
    python inference.py --image DOTA_IMGs/images/P1142.png --checkpoint outputs/checkpoints/best.pth
"""
import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(__file__))
from rtdetr.model import build_rtdetr
from data.dota_dataset import DOTA_CLASSES
from data.transforms import get_val_transforms


def load_model(checkpoint_path, num_classes=15, device='cpu'):
    model = build_rtdetr(num_classes=num_classes)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print("No checkpoint found, using random weights.")
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict(model, image_path, device, img_size=640, conf_threshold=0.3):
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size

    transforms = get_val_transforms(img_size)
    tensor, _ = transforms(image, {'boxes': torch.zeros(0, 4)})
    tensor = tensor.unsqueeze(0).to(device)

    outputs = model(tensor)

    # Use last layer predictions
    pred_logits = outputs['pred_logits'][-1][0]  # [Q, C]
    pred_boxes  = outputs['pred_boxes'][-1][0]   # [Q, 4]

    scores = pred_logits.softmax(-1)             # [Q, C]
    scores_max, labels = scores.max(-1)          # [Q]

    # Filter by confidence
    keep = scores_max > conf_threshold
    boxes  = pred_boxes[keep].cpu().numpy()
    labels = labels[keep].cpu().numpy()
    scores = scores_max[keep].cpu().numpy()

    # Convert normalized cxcywh → pixel xyxy
    results = []
    for box, label, score in zip(boxes, labels, scores):
        cx, cy, w, h = box
        x1 = (cx - w/2) * orig_w
        y1 = (cy - h/2) * orig_h
        x2 = (cx + w/2) * orig_w
        y2 = (cy + h/2) * orig_h
        results.append({
            'box': [x1, y1, x2, y2],
            'label': int(label),
            'score': float(score),
            'class_name': DOTA_CLASSES[int(label)] if int(label) < len(DOTA_CLASSES) else 'unknown'
        })
    return image, results


def visualize(image, results, save_path=None):
    fig, ax = plt.subplots(1, figsize=(12, 12))
    ax.imshow(image)
    ax.axis('off')

    colors = plt.cm.tab20(np.linspace(0, 1, 15))

    for det in results:
        x1, y1, x2, y2 = det['box']
        label = det['label']
        color = colors[label % len(colors)]

        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                   linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 5,
                f"{det['class_name']} {det['score']:.2f}",
                color=color, fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',      required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--conf',       type=float, default=0.3)
    parser.add_argument('--img_size',   type=int,   default=640)
    parser.add_argument('--save',       default=None)
    args = parser.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model  = load_model(args.checkpoint, device=device)
    image, results = predict(model, args.image, device,
                              img_size=args.img_size, conf_threshold=args.conf)

    print(f"\nFound {len(results)} detections:")
    for r in results:
        print(f"  {r['class_name']:25s}  score={r['score']:.3f}  box={[int(x) for x in r['box']]}")

    visualize(image, results, save_path=args.save)