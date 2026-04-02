from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms.functional import convert_image_dtype

from parse_dota import parse_dota_label_file


'''
    this class represents one object in the DOTA dataset that has been converted to the format expected by faster rcnn.
'''


class DOTADataset(Dataset):
    def __init__(self, dataset_root, transforms=None):
        self.dataset_root = Path(dataset_root)
        self.image_dir = self.dataset_root / "images"
        self.label_dir = self.dataset_root / "labelTxt"
        self.transforms = transforms

        self.image_paths = sorted(
            list(self.image_dir.glob("*.png")) +
            list(self.image_dir.glob("*.jpg")) +
            list(self.image_dir.glob("*.jpeg"))
        )

        if not self.image_paths:
            raise ValueError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        image = read_image(str(img_path))
        image = convert_image_dtype(image, torch.float32)

        # deal with possible grayscale images
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        # handle images with alpha channel
        elif image.shape[0] == 4:
            image = image[:3, :, :]

        boxes, labels = parse_dota_label_file(label_path)


        filtered_boxes = []
        filtered_labels = []

        for box, label in zip(boxes, labels):
            xmin, ymin, xmax, ymax = box

            if not all(map(lambda x: x == x and abs(x) != float("inf"), [xmin, ymin, xmax, ymax])):
                print(f"Skipping non-finite box in {img_path}: {box}")
                continue

            if xmax <= xmin or ymax <= ymin:
                print(f"Skipping degenerate box in {img_path}: {box}")
                continue

            filtered_boxes.append(box)
            filtered_labels.append(label)

        boxes = filtered_boxes
        labels = filtered_labels

        for label in labels:
            if label < 1 or label > 15:
                print(f"Invalid label {label} in {img_path}")
                raise ValueError("Label out of range")

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }

        if boxes.numel() > 0:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        else:
            area = torch.tensor([], dtype=torch.float32)

        target["area"] = area
        target["iscrowd"] = torch.zeros((len(labels),), dtype=torch.int64)

        if self.transforms is not None:
            image = self.transforms(image)

        return image, target