import json
import random
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

image_dir = Path("/home/chaima/ocr_arabic/detection/train/images")  # Dossier des images
json_path = Path("/home/chaima/ocr_arabic/detection/train/labels.json")  # Fichier JSON
output_dir = Path("/home/chaima/ocr_arabic/output_with_boxes")  

output_dir.mkdir(parents=True, exist_ok=True)

with open(json_path, 'r', encoding='utf-8') as f:
    labels_data = json.load(f)

num_images = 10
selected_keys = random.sample(list(labels_data.keys()), min(num_images, len(labels_data)))

fig, axes = plt.subplots(1, num_images, figsize=(15, 5))

for idx, key in enumerate(selected_keys):
    data = labels_data[key]
    image_name = key  
    image_path = image_dir / image_name
    polygons = data.get('polygons', []) 

    image = Image.open(image_path).convert("RGB")
    
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        points = [(point[0], point[1]) for point in polygon]
        draw.polygon(points, outline='red', width=2)
    
    output_path = output_dir / f"output_{image_name}"
    image.save(output_path)
    