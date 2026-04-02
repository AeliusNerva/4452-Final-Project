from pathlib import Path


'''
    This file parses the DOTA label files and converts them into 
    a format that can be used for training faster rcnn.
'''



CLASS_TO_ID = {
    "plane": 1,
    "ship": 2,
    "storage-tank": 3,
    "baseball-diamond": 4,
    "tennis-court": 5,
    "basketball-court": 6,
    "ground-track-field": 7,
    "harbor": 8,
    "bridge": 9,
    "large-vehicle": 10,
    "small-vehicle": 11,
    "helicopter": 12,
    "roundabout": 13,
    "soccer-ball-field": 14,
    "swimming-pool": 15,
    "container-crane": 16,
    "airport": 17,
    "helipad": 18,
}

ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


def parse_dota_label_file(label_path: Path):
    boxes = []
    labels = []

    with open(label_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("imagesource:") or line.startswith("gsd:"):
                continue

            parts = line.split()
            if len(parts) < 10:
                continue

            coords = list(map(float, parts[:8]))
            class_name = parts[8]
            difficulty = int(parts[9])

            # optional: skip difficult objects
            # if difficulty == 1:
            #     continue

            xs = coords[0::2]
            ys = coords[1::2]

            xmin = min(xs)
            ymin = min(ys)
            xmax = max(xs)
            ymax = max(ys)

            if xmax <= xmin or ymax <= ymin:
                continue

            if class_name not in CLASS_TO_ID:
                print(f"Warning: unknown class '{class_name}' in {label_path.name}")
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_ID[class_name])

    return boxes, labels


# if __name__ == "__main__":
#     label_path = Path("DOTA_IMGs/labelTxt/P0000.txt")
#     boxes, labels = parse_dota_label_file(label_path)

#     print("Number of boxes:", len(boxes))
#     print("First 5 boxes:", boxes[:5])
#     print("First 5 labels:", labels[:5])