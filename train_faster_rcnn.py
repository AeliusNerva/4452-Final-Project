import torch
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from pathlib import Path

from faster_rcnn_dataset import DOTADataset


def collate_fn(batch):
    return tuple(zip(*batch))

def compute_iou(box1, box2): # UNSUED !!!!!!!!!!
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - inter_area
    if union == 0:
        return 0.0

    return inter_area / union


def validate_one_epoch(model, dataloader, device):
    model.train()  # needed so torchvision detection model returns losses
    running_loss = 0.0

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            total_loss = sum(loss for loss in loss_dict.values())
            running_loss += total_loss.item()

    avg_loss = running_loss / len(dataloader)
    return avg_loss


def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def train_one_epoch(model, dataloader, optimizer, device, epoch_index, base_dataset):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in target.items()} for target in targets]

        # print image ids before forward pass
        image_ids = [int(t["image_id"].item()) for t in targets]
        print(f"Processing batch {batch_idx + 1}, image_ids = {image_ids}")

        # check targets before sending to model
        for i, target in enumerate(targets):
            boxes = target["boxes"]
            labels = target["labels"]

            if not torch.isfinite(boxes).all():
                print(f"Non-finite box values in batch {batch_idx + 1}, sample {i}, image_id={image_ids[i]}")
                print(boxes)
                raise ValueError("Found non-finite boxes")

            if not torch.isfinite(labels).all():
                print(f"Non-finite labels in batch {batch_idx + 1}, sample {i}, image_id={image_ids[i]}")
                print(labels)
                raise ValueError("Found non-finite labels")

            if boxes.numel() > 0:
                if (boxes[:, 2] <= boxes[:, 0]).any() or (boxes[:, 3] <= boxes[:, 1]).any():
                    print(f"Invalid box geometry in batch {batch_idx + 1}, sample {i}, image_id={image_ids[i]}")
                    print(boxes)
                    raise ValueError("Found invalid box geometry")

        loss_dict = model(images, targets)
        total_loss = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(total_loss):
            print(f"\nNaN/Inf loss detected at batch {batch_idx + 1}")

            image_ids = [int(t["image_id"].item()) for t in targets]
            print("image_ids:", image_ids)
            print("loss_dict:", {k: float(v.detach().cpu()) for k, v in loss_dict.items()})

            for i, image_id in enumerate(image_ids):
                print(f"\nSample {i}, image_id={image_id}")
                print("Problem image path:", base_dataset.image_paths[image_id])

                print("boxes shape:", targets[i]["boxes"].shape)
                print("labels shape:", targets[i]["labels"].shape)
                print("first few boxes:", targets[i]["boxes"][:5].detach().cpu())
                print("first few labels:", targets[i]["labels"][:10].detach().cpu())

            raise ValueError("Stopping because total_loss became NaN or Inf")

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        running_loss += total_loss.item()

        print(
            f"Epoch {epoch_index + 1}, "
            f"Batch {batch_idx + 1}/{len(dataloader)}, "
            f"Total Loss: {total_loss.item():.4f}"
        )

    avg_loss = running_loss / len(dataloader)
    return avg_loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)


    full_dataset = DOTADataset("DOTA_IMGs")

    num_images = len(full_dataset)
    torch.manual_seed(42)
    indices = torch.randperm(num_images).tolist()

    train_end = int(0.70 * num_images)
    val_end = int(0.85 * num_images)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn) # UNSUED !!!!!!!!!!

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))


    #full_dataset = DOTADataset("DOTA_IMGs")

    # Start small for debugging/training sanity checks

    # full_dataset = DOTADataset("DOTA_IMGs")
    # dataset = full_dataset


    # if isinstance(dataset, Subset):
    #     base_dataset = dataset.dataset
    # else:
    #     base_dataset = dataset

    base_dataset = full_dataset

    num_classes = 16  # 15 classes + background
    model = get_model(num_classes)
    model.to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005
    )

    num_epochs = 5

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    try:
        for epoch in range(num_epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, base_dataset)
            val_loss = validate_one_epoch(model, val_loader, device)

            print(f"\nEpoch {epoch + 1} complete.")
            print(f"Train loss: {train_loss:.4f}")
            print(f"Val loss:   {val_loss:.4f}\n")

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
            }

            checkpoint_path = checkpoint_dir / f"faster_rcnn_epoch_{epoch + 1}.pth"
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

        final_model_path = checkpoint_dir / "faster_rcnn_dota_final.pth"
        final_model = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(final_model, final_model_path)
        print(f"Final model saved to {final_model_path}")

    except KeyboardInterrupt:
        interrupted_path = checkpoint_dir / "faster_rcnn_interrupted.pth"
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(checkpoint, interrupted_path)
        print("\nTraining interrupted by user.")
        print(f"Saved interrupted model to {interrupted_path}")


if __name__ == "__main__":
    main()