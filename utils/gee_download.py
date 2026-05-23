# utils/gee_download.py

import ee
import datetime
import math

# ------------------------
# Step 1: Initialize GEE
# ------------------------
PROJECT_ID = "hale-music-494908-r5"  # replace with your GEE project
ee.Initialize(project=PROJECT_ID)

# ------------------------
# Step 2: Define flood-prone regions (smaller area)
# Format: [minLon, minLat, maxLon, maxLat]
flood_prone_regions = [
    [68.5, 24.5, 71.0, 28.0],   # Sindh lowlands
    [70.5, 28.0, 73.0, 31.0],   # Southern Punjab rivers
    [71.0, 31.0, 73.5, 34.0],   # Northern Punjab & KPK
]

# ------------------------
# Step 3: Split regions into tiles (~90 km per tile)
# ------------------------
TILE_SIZE_DEG = 0.9  # larger tiles → fewer total tiles

def get_tiles(bounds):
    minLon, minLat, maxLon, maxLat = bounds
    tiles = []
    lon_steps = math.ceil((maxLon - minLon) / TILE_SIZE_DEG)
    lat_steps = math.ceil((maxLat - minLat) / TILE_SIZE_DEG)
    for i in range(lon_steps):
        for j in range(lat_steps):
            lon1 = minLon + i * TILE_SIZE_DEG
            lon2 = min(lon1 + TILE_SIZE_DEG, maxLon)
            lat1 = minLat + j * TILE_SIZE_DEG
            lat2 = min(lat1 + TILE_SIZE_DEG, maxLat)
            tiles.append(ee.Geometry.Rectangle([lon1, lat1, lon2, lat2]))
    return tiles

# Create tiles for all regions
all_tiles = []
for region in flood_prone_regions:
    all_tiles += get_tiles(region)

print(f"Total tiles to export: {len(all_tiles)}")  # Expect ~9 tiles

# ------------------------
# Step 4: Select Sentinel-2 bands
# ------------------------
def select_bands(image):
    return image.select(['B2', 'B3', 'B4', 'B8'])  # Blue, Green, Red, NIR

# ------------------------
# Step 5: Export function
# ------------------------
def export_image(image, tile, folder='Pakistan_Flood_Images'):
    date = image.date().format('YYYY-MM-dd').getInfo()
    task = ee.batch.Export.image.toDrive(
        image=image.clip(tile),
        description=f'Sentinel_{date}',
        folder=folder,
        fileNamePrefix=f'Sentinel_{date}',
        scale=10,           # 10m per pixel
        region=tile,
        maxPixels=1e10      # allow large export
    )
    task.start()
    print(f"Started export: {date}")

# ------------------------
# Step 6: Download Sentinel images in batches
# ------------------------
def download_sentinel(start_year=2022, end_year=2025, batch_months=12, max_images=3):
    for year in range(start_year, end_year + 1):
        for month_start in range(1, 13, batch_months):
            month_end = month_start + batch_months - 1
            if month_end > 12:
                month_end = 12

            start_date = datetime.date(year, month_start, 1).strftime("%Y-%m-%d")
            end_date = datetime.date(year, month_end, 28).strftime("%Y-%m-%d")  # safe default

            print(f"Processing batch: {start_date} -> {end_date}")

            # Filter Sentinel-2 images
            sentinel = ee.ImageCollection('COPERNICUS/S2_HARMONIZED') \
                .filterDate(start_date, end_date) \
                .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)) \
                .map(select_bands) \
                .limit(max_images)

            num_images = sentinel.size().getInfo()
            print(f"Found {num_images} images in this batch.")

            sentinel_list = sentinel.toList(num_images)
            for i in range(num_images):
                image = ee.Image(sentinel_list.get(i))
                for idx, tile in enumerate(all_tiles):
                    export_image(image, tile)
                    print(f"Exporting image {i+1}/{num_images}, tile {idx+1}/{len(all_tiles)}")

# ------------------------
# Step 7: Run download
# ------------------------
if __name__ == "__main__":
    download_sentinel()