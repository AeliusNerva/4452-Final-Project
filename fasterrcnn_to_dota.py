import torch
from torchvision.transforms import functional as F
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path

# --- 1. Import from your existing files! ---
from predict_faster_rcnn import get_model
from parse_dota import ID_TO_CLASS

# ── Configuration ────────────────────────────────────────────────────────────
WEIGHTS_PATH = Path('checkpoints/faster_rcnn_dota_final.pth')
TEST_IMAGES_DIR = Path('DOTA_IMGs_SPLIT/images/test')
OUTPUT_DIR = Path('FasterRCNN_Task1_Outputs')

# 5% confidence threshold 
CONF_THRESHOLD = 0.05  
NUM_CLASSES = 16  # 15 classes + background

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Load the model using your exact native function
    model = get_model(NUM_CLASSES)
    
    print(f"Loading weights from {WEIGHTS_PATH}...")
    checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
    
    # Your train script saves it under "model_state_dict"
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()

    predictions = defaultdict(list)
    
    # 3. Run Inference on Test Images
    image_files = list(TEST_IMAGES_DIR.glob('*.png'))
    print(f"Running inference on {len(image_files)} test images...")
    
    for img_path in tqdm(image_files, desc="Exporting"):
        img_id = img_path.stem

        img = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)[0]

        boxes = output['boxes'].cpu().numpy()
        scores = output['scores'].cpu().numpy()
        labels = output['labels'].cpu().numpy()

        for box, score, label in zip(boxes, scores, labels):
            if score < CONF_THRESHOLD:
                continue

            # 4. Use your custom dictionary from parse_dota.py
            class_name = ID_TO_CLASS[int(label)] 
            xmin, ymin, xmax, ymax = box

            # Turn the 4-point rectangle into an 8-point polygon
            poly_str = f"{xmin:.1f} {ymin:.1f} {xmax:.1f} {ymin:.1f} {xmax:.1f} {ymax:.1f} {xmin:.1f} {ymax:.1f}"
            
            line = f"{img_id} {score:.4f} {poly_str}\n"
            predictions[class_name].append(line)

    # 5. Save to Task1 Text Files (with Blank File Guarantee)
    print("\nSaving to Task1 text files...")
    
    # We loop through 1 to 15 to ensure we only export the valid DOTA classes
    for i in range(1, 16):
        class_name = ID_TO_CLASS[i]
        out_file = OUTPUT_DIR / f"Task1_{class_name}.txt"
        
        with open(out_file, 'w') as f:
            if class_name in predictions:
                f.writelines(predictions[class_name])
            
    print(f"Done! Evaluator-ready files saved to '{OUTPUT_DIR}'")

if __name__ == '__main__':
    main()