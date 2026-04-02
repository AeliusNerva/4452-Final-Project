from pathlib import Path

''' 
    This file inspects the DOTA dataset files. It prints out the contents 
    of one label file and checks that it matches the corresponding image file.
'''

dataset_root = Path("DOTA_IMGs")

image_dir = dataset_root / "images"
label_dir = dataset_root / "labelTxt"

image_files = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))

print(f"Found {len(image_files)} image files")

if image_files:
    img_path = image_files[0]
    label_path = label_dir / f"{img_path.stem}.txt"

    print("Image:", img_path)
    print("Label:", label_path)

    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        print("\nRaw label file contents:")
        for line in lines[:3]:

            # ignore any imagesource or gsd lines at the top of the label file
            if line[:12] == "imagesource:" or line[:4] == "gsd:":
                continue

            parts = line.split()
            coords = list(map(float, parts[:8]))
            class_name = parts[8]
            difficulty = int(parts[9])

            print(coords)
            print(class_name)
            print(difficulty)

    else:
        print("Matching label file not found.")