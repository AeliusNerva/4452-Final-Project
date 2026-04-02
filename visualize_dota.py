from pathlib import Path
from PIL import Image, ImageDraw
from parse_dota import parse_dota_label_file, ID_TO_CLASS


'''
    This file visualizes the bounding boxes on the corresponding image and saves the result.
    It uses parse_dota to get bounding boxes that work with faster rcnn.
'''

def main():
    dataset_root = Path("DOTA_IMGS")

    # Change these if your actual folder names differ
    image_dir = dataset_root / "images"
    label_dir = dataset_root / "labelTxt"

    image_files = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg"))

    if not image_files:
        print("No image files found.")
        return

    img_path = image_files[0]
    label_path = label_dir / f"{img_path.stem}.txt"

    print("Image:", img_path)
    print("Label:", label_path)

    if not label_path.exists():
        print("Matching label file not found.")
        return

    boxes, labels = parse_dota_label_file(label_path)

    print(f"Found {len(boxes)} boxes")

    image = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for box, label_id in zip(boxes, labels):
        xmin, ymin, xmax, ymax = box
        class_name = ID_TO_CLASS[label_id]

        draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=2)
        draw.text((xmin, ymin), class_name, fill="red")

    output_path = Path("boxed_examples/boxed_example.png")
    image.save(output_path)

    print(f"Saved visualization to: {output_path.resolve()}")


if __name__ == "__main__":
    main()