import torch
import torchvision.transforms.functional as TF
import random
import numpy as np
from PIL import Image


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = TF.to_tensor(image)
        return image, target


class Normalize:
    def __init__(self, mean=(0.485, 0.456, 0.406),
                       std=(0.229, 0.224, 0.225)):
        self.mean = mean
        self.std = std

    def __call__(self, image, target):
        image = TF.normalize(image, self.mean, self.std)
        return image, target


class Resize:
    def __init__(self, size=(640, 640)):
        self.size = size  # (H, W)

    def __call__(self, image, target):
        orig_w, orig_h = image.size
        new_h, new_w = self.size

        image = TF.resize(image, [new_h, new_w])

        # Scale boxes
        if 'boxes' in target and len(target['boxes']) > 0:
            boxes = target['boxes'].clone().float()
            # boxes are in [cx, cy, w, h] normalized format
            # so they don't need scaling if they're already normalized
            target['boxes'] = boxes

        return image, target


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            image = TF.hflip(image)
            if 'boxes' in target and len(target['boxes']) > 0:
                boxes = target['boxes'].clone()
                # Flip cx: new_cx = 1 - cx
                boxes[:, 0] = 1.0 - boxes[:, 0]
                target['boxes'] = boxes
        return image, target


class RandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            image = TF.vflip(image)
            if 'boxes' in target and len(target['boxes']) > 0:
                boxes = target['boxes'].clone()
                # Flip cy: new_cy = 1 - cy
                boxes[:, 1] = 1.0 - boxes[:, 1]
                target['boxes'] = boxes
        return image, target


def get_train_transforms(img_size=640):
    return Compose([
        Resize((img_size, img_size)),
        RandomHorizontalFlip(0.5),
        RandomVerticalFlip(0.5),
        ToTensor(),
        Normalize()
    ])


def get_val_transforms(img_size=640):
    return Compose([
        Resize((img_size, img_size)),
        ToTensor(),
        Normalize()
    ])