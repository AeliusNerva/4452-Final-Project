from faster_rcnn_dataset import DOTADataset

'''
    this file tests that the DOTADataset class correctly loads images and 
    labels from the DOTA dataset and converts them into the format expected 
    by faster rcnn.

    NOTE: to run this file, use "run python file" from the run dropdown.
'''

dataset = DOTADataset("DOTA_IMGs")

print("Dataset size:", len(dataset))

image, target = dataset[0]

print("Image shape:", image.shape)
print("Boxes shape:", target["boxes"].shape)
print("Labels shape:", target["labels"].shape)
print("First few boxes:", target["boxes"][:5])
print("First few labels:", target["labels"][:5])