import os
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from rtdetr.model import build_rtdetr
from data.dota_dataset import DOTA_CLASSES
from data.transforms import get_val_transforms

def load_model(checkpoint_path, num_classes=15, device='cuda'):
    """Loads the RT-DETR model from the checkpoint."""
    model = build_rtdetr(num_classes=num_classes)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()
    return model

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    checkpoint_path = r'outputs\checkpoints\best.pth' 
    
    img_dir = Path(r'DOTA_IMGs_SPLIT/images/test')
    output_dir = Path(r'RTDETR_Task1_Outputs')
    output_dir.mkdir(exist_ok=True)

    # Load the model and image transforms
    print("Loading model...")
    model = load_model(checkpoint_path, device=device)
    transforms = get_val_transforms(img_size=640)
    
    # We use a low confidence threshold for mAP evaluation
    conf_threshold = 0.25

    # Dictionary to hold the predicted text lines for each class
    predictions = {cls: [] for cls in DOTA_CLASSES}

    image_paths = list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg'))
    if not image_paths:
        print(f"No images found in {img_dir}!")
        return

    # Run inference loop
    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="Generating DOTA Predictions"):
            img_name = img_path.stem
            
            image = Image.open(img_path).convert('RGB')
            orig_w, orig_h = image.size

            # Apply RT-DETR transforms
            tensor, _ = transforms(image, {'boxes': torch.zeros(0, 4)})
            tensor = tensor.unsqueeze(0).to(device)

            # Forward pass
            outputs = model(tensor)

            # Extract predictions
            pred_logits = outputs['pred_logits'][-1][0]
            pred_boxes  = outputs['pred_boxes'][-1][0]

            scores = pred_logits.softmax(-1)
            scores_max, labels = scores.max(-1)

            # Filter by confidence
            keep = scores_max > conf_threshold
            boxes  = pred_boxes[keep].cpu().numpy()
            labels = labels[keep].cpu().numpy()
            scores = scores_max[keep].cpu().numpy()

            # Format boxes into DOTA Task 1 format
            for box, label, score in zip(boxes, labels, scores):
                if label >= len(DOTA_CLASSES):
                    continue
                class_name = DOTA_CLASSES[label]

                # Convert normalized cx, cy, w, h -> absolute xmin, ymin, xmax, ymax
                cx, cy, w, h = box
                xmin = (cx - w/2) * orig_w
                ymin = (cy - h/2) * orig_h
                xmax = (cx + w/2) * orig_w
                ymax = (cy + h/2) * orig_h

                # Convert Horizontal Box to 4-Corner Polygon (OBB format)
                # (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
                x1, y1 = xmin, ymin
                x2, y2 = xmax, ymin
                x3, y3 = xmax, ymax
                x4, y4 = xmin, ymax

                # Format: image_name confidence x1 y1 x2 y2 x3 y3 x4 y4
                line = f"{img_name} {score:.4f} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f} {x3:.1f} {y3:.1f} {x4:.1f} {y4:.1f}\n"
                predictions[class_name].append(line)

    # Save to text files
    print("Saving to text files...")
    for class_name, lines in predictions.items():
        out_file = output_dir / f"Task1_{class_name}.txt"
        with open(out_file, 'w') as f:
            if lines:
                f.writelines(lines)
    
    print(f"Export complete! Your files are ready in '{output_dir.resolve()}'")

if __name__ == '__main__':
    main()