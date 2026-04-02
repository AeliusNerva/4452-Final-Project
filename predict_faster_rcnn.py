from pathlib import Path
from xml.parsers.expat import model

import torch
from PIL import Image, ImageDraw
from torchvision.io import read_image
from torchvision.transforms.functional import convert_image_dtype
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from parse_dota import ID_TO_CLASS


def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def load_image_for_model(img_path: Path):
    image = read_image(str(img_path))
    image = convert_image_dtype(image, torch.float32)

    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)

    return image


def draw_predictions_on_image(img_path, boxes, labels, scores, score_threshold=0.5):
    image = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for box, label_id, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        xmin, ymin, xmax, ymax = box.tolist()
        class_name = ID_TO_CLASS.get(int(label_id), f"class_{label_id}")

        draw.rectangle([xmin, ymin, xmax, ymax], outline="lime", width=3)
        draw.text((xmin, ymin), f"{class_name} {score:.2f}", fill="lime")

    return image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_classes = 16  # 15 classes + background
    model = get_model(num_classes)

    checkpoint_path = Path("checkpoints/faster_rcnn_dota_final.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    dataset_root = Path("DOTA_IMGs")
    image_dir = dataset_root / "images"

    image_files = sorted(
        list(image_dir.glob("*.png")) +
        list(image_dir.glob("*.jpg")) +
        list(image_dir.glob("*.jpeg"))
    )

    if not image_files:
        print("No images found.")
        return

    image_index = 1400
    if image_index >= len(image_files):
        print(f"Image index {image_index} is out of range for {len(image_files)} images.")
        return

    img_path = image_files[image_index]
    print("Running inference on:", img_path)

    image = load_image_for_model(img_path)
    image = image.to(device)

    with torch.no_grad():
        predictions = model([image])

    pred = predictions[0]
    boxes = pred["boxes"].cpu()
    labels = pred["labels"].cpu()
    scores = pred["scores"].cpu()

    score_threshold = 0.5
    num_kept = (scores >= score_threshold).sum().item()

    print(f"Total predicted boxes: {len(boxes)}")
    print(f"Boxes with score >= {score_threshold}: {num_kept}")

    output_image = draw_predictions_on_image(
        img_path,
        boxes,
        labels,
        scores,
        score_threshold=score_threshold
    )

    output_path = Path("faster_rcnn_predictions.png")
    output_image.save(output_path)

    print(f"Saved prediction image to: {output_path.resolve()}")


if __name__ == "__main__":
    main()