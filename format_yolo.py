import os
from pathlib import Path
from ultralytics import YOLO


model_path = r'runs\obb\train\weights\best.pt'  
images_dir = r'DOTA_IMGs_SPLIT\images\test'       
output_dir = r'DOTA_Task1_Outputs'              
os.makedirs(output_dir, exist_ok=True)

model = YOLO(model_path)
model.model.names = {
    0: 'plane',
    1: 'ship',
    2: 'storage-tank',
    3: 'baseball-diamond',
    4: 'tennis-court',
    5: 'basketball-court',
    6: 'ground-track-field',
    7: 'harbor',
    8: 'bridge',
    9: 'large-vehicle',
    10: 'small-vehicle',
    11: 'helicopter',
    12: 'roundabout',
    13: 'soccer-ball-field',
    14: 'swimming-pool'
}
for cls_name in model.names.values():
    with open(os.path.join(output_dir, f'Task1_{cls_name}.txt'), 'w') as f:
        pass 

print("generating DOTA Task files")
results = model.predict(source=images_dir, imgsz=640, stream=True, verbose=False)


for result in results:
    img_name = Path(result.path).stem 
    if result.obb is None:
        continue 
        

    obbs = result.obb.xyxyxyxy.cpu().numpy()  
    confs = result.obb.conf.cpu().numpy()     
    cls_indices = result.obb.cls.cpu().numpy() 
    

    for obb, conf, cls_idx in zip(obbs, confs, cls_indices):
        cls_name = model.names[int(cls_idx)]
        coords = obb.flatten() 
        coords_str = ' '.join([f"{c:.2f}" for c in coords])
        line = f"{img_name} {conf:.4f} {coords_str}\n"
        with open(os.path.join(output_dir, f'Task1_{cls_name}.txt'), 'a') as f:
            f.write(line)

print(f"\nDone file in: {output_dir}")