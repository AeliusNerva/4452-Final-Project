import os
import sys
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

# Make sure DOTA_devkit is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'DOTA_devkit'))
import dota_utils as util


# DOTA v1.0 class names
DOTA_CLASSES = [
    'plane', 'baseball-diamond', 'bridge', 'ground-track-field',
    'small-vehicle', 'large-vehicle', 'ship', 'tennis-court',
    'basketball-court', 'storage-tank', 'soccer-ball-field',
    'roundabout', 'harbor', 'swimming-pool', 'helicopter'
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(DOTA_CLASSES)}


class DOTADataset(Dataset):
    """
    Dataset loader for DOTA format data.

    Expects the following folder layout:
        basepath/
            images/       ← PNG images
            labelTxt/     ← annotation .txt files
    """
    def __init__(self, image_dir, label_dir, transforms=None, img_size=640):
        # We removed basepath and now accept exact folder paths!
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transforms = transforms
        self.img_size = img_size

        # Collect image IDs (files that have both image AND label)
        label_files = util.GetFileFromThisRootDir(self.label_dir)
        self.img_ids = []
        for lf in label_files:
            img_id = util.custombasename(lf)
            img_path = os.path.join(self.image_dir, img_id + '.png')
            if os.path.exists(img_path):
                self.img_ids.append(img_id)

        print(f"[DOTADataset] Found {len(self.img_ids)} images in {self.image_dir}")

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_path = os.path.join(self.image_dir, img_id + '.png')
        label_path = os.path.join(self.label_dir, img_id + '.txt')

        # Load image
        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size

        # Load annotations
        objects = util.parse_dota_poly(label_path)
        boxes = []
        labels = []

        for obj in objects:
            class_name = obj['name']
            if class_name not in CLASS_TO_IDX:
                continue
            if obj.get('difficult', '0') == '2':
                continue

            # Convert polygon to axis-aligned bounding box
            poly = obj['poly']  # list of (x, y) tuples
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)

            # Clamp to image bounds
            xmin = max(0, min(xmin, orig_w))
            xmax = max(0, min(xmax, orig_w))
            ymin = max(0, min(ymin, orig_h))
            ymax = max(0, min(ymax, orig_h))

            if xmax <= xmin or ymax <= ymin:
                continue

            # Convert to normalized cxcywh
            cx = ((xmin + xmax) / 2) / orig_w
            cy = ((ymin + ymax) / 2) / orig_h
            w  = (xmax - xmin) / orig_w
            h  = (ymax - ymin) / orig_h

            boxes.append([cx, cy, w, h])
            labels.append(CLASS_TO_IDX[class_name])

        # Build target dict
        target = {
            'boxes':  torch.tensor(boxes,  dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'image_id': img_id
        }

        if len(boxes) == 0:
            target['boxes']  = torch.zeros((0, 4), dtype=torch.float32)
            target['labels'] = torch.zeros((0,),   dtype=torch.int64)

        # Apply transforms
        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


def collate_fn(batch):
    """Custom collate for variable-length target lists."""
    images, targets = zip(*batch)
    images = torch.stack(images)
    return images, list(targets)