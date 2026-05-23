import os
import rasterio
import numpy as np

def list_satellite_images(folder='datasets/satellite'):
    images = []
    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        return images

    # loop through files directly in folder
    for file in os.listdir(folder):
        if file.lower().endswith('.tif'):
            images.append(os.path.join(folder, file))

    if not images:
        print("No TIF images found in folder:", folder)
    return sorted(images)

def detect_water(image_path):
    with rasterio.open(image_path) as src:
        # Read bands (example: B4=Red, B3=Green, B8=NIR)
        red = src.read(3).astype(float)
        green = src.read(2).astype(float)  # fixed: green band
        nir = src.read(4).astype(float)

        # NDWI-like water detection
        ndwi = (green - nir) / (green + nir + 1e-6)
        water_mask = ndwi > 0.0  # True where water exists

    return water_mask, src.transform