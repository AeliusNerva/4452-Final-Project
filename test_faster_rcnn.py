import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from faster_rcnn_dataset import DOTADataset


def collate_fn(batch):
    return tuple(zip(*batch))


def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def main():
    dataset = DOTADataset("DOTA_IMGs")

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn
    )

    images, targets = next(iter(dataloader))

    print("Batch size:", len(images))
    print("First image shape:", images[0].shape)
    print("First target keys:", targets[0].keys())
    print("First target boxes shape:", targets[0]["boxes"].shape)
    print("First target labels shape:", targets[0]["labels"].shape)

    num_classes = 19  # 18 classes + 1 background
    model = get_model(num_classes)
    model.train()

    losses = model(list(images), list(targets))

    print("\nLoss dictionary:")
    for loss_name, loss_value in losses.items():
        print(f"{loss_name} = {loss_value.item():.4f}")


if __name__ == "__main__":
    main()