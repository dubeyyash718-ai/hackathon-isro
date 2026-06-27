import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.plot import show
import os

# ── CHANGE THIS PATH ──────────────────────────────────────────
sp_tif = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_SP.tif"   #south pole
np_tif = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_NP.tif"   # north pole


# ── READ SOUTH POLE ICE MAP ───────────────────────────────────
print("=== READING SOUTH POLE ICE MAP ===")
with rasterio.open(sp_tif) as src:
    sp_data = src.read(1).astype(float)
    sp_transform = src.transform
    sp_crs = src.crs
    sp_bounds = src.bounds
    sp_res = src.res

    print(f"Image size       : {src.width} x {src.height} pixels")
    print(f"Pixel resolution : {sp_res[0]:.1f} m")
    print(f"Coordinate system: {sp_crs}")
    print(f"Bounds           : {sp_bounds}")
    print(f"Total pixels     : {src.width * src.height:,}")

print(f"\nUnique values    : {np.unique(sp_data)}")
print(f"Ice pixels (1)   : {np.sum(sp_data == 1):,}")
print(f"No ice pixels(0) : {np.sum(sp_data == 0):,}")
ice_percent = (np.sum(sp_data == 1) / sp_data.size) * 100
print(f"Ice coverage     : {ice_percent:.3f}%")

# ── CALCULATE ICE AREA ────────────────────────────────────────
pixel_area_m2  = sp_res[0] * sp_res[1]         # 25m x 25m
ice_pixels     = np.sum(sp_data == 1)
ice_area_m2    = ice_pixels * pixel_area_m2
ice_area_km2   = ice_area_m2 / 1e6
print(f"\nIce area         : {ice_area_km2:.2f} km²")

# ── ESTIMATE ICE VOLUME ───────────────────────────────────────
depth_m        = 5.0      # top 5 meters as per problem statement
concentration  = 0.3      # 30% ice concentration assumption
volume_m3      = ice_area_m2 * depth_m * concentration
water_tonnes   = (volume_m3 * 917) / 1000   # ice density 917 kg/m³
print(f"Ice volume est.  : {volume_m3:,.0f} m³")
print(f"Water equivalent : {water_tonnes:,.0f} tonnes")

# ── VISUALIZE ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.patch.set_facecolor('#0a0a1a')
fig.suptitle('Chandrayaan-2 DFSAR — Lunar South Pole Ice Detection\n'
             'Based on Putrevu et al., 2023',
             color='white', fontsize=14)

# full map
axes[0].imshow(sp_data, cmap='Blues', origin='upper')
axes[0].set_title('Full South Pole Ice Map (85°-90°)',
                  color='white', fontsize=11)
axes[0].set_xlabel('Pixels (East-West)', color='white')
axes[0].set_ylabel('Pixels (North-South)', color='white')
axes[0].tick_params(colors='white')

# zoom into densest ice region
ice_rows = np.where(np.sum(sp_data, axis=1) > 0)[0]
ice_cols = np.where(np.sum(sp_data, axis=0) > 0)[0]
if len(ice_rows) > 0 and len(ice_cols) > 0:
    row_center = (ice_rows.min() + ice_rows.max()) // 2
    col_center = (ice_cols.min() + ice_cols.max()) // 2
    zoom = 500   # zoom window in pixels
    r1 = max(0, row_center - zoom)
    r2 = min(sp_data.shape[0], row_center + zoom)
    c1 = max(0, col_center - zoom)
    c2 = min(sp_data.shape[1], col_center + zoom)
    zoom_data = sp_data[r1:r2, c1:c2]
    axes[1].imshow(zoom_data, cmap='Blues', origin='upper')
    axes[1].set_title('Zoomed — Densest Ice Region',
                      color='white', fontsize=11)
    axes[1].tick_params(colors='white')

for ax in axes:
    ax.set_facecolor('#0a0a1a')

plt.tight_layout()
plt.savefig(r"D:\isro hackathon\outputs\dfsar_ice_map.png",
            dpi=200, facecolor='#0a0a1a')
plt.show()
print("\nSaved: dfsar_ice_map.png")

# ── FIND DENSEST ICE CLUSTERS ─────────────────────────────────
print("\n=== FINDING ICE CLUSTERS ===")
from scipy.ndimage import label, center_of_mass

labeled, num_features = label(sp_data == 1)
print(f"Total ice clusters found: {num_features}")

# get size of each cluster
cluster_sizes = []
for i in range(1, min(num_features+1, 1000)):
    size = np.sum(labeled == i)
    cluster_sizes.append((i, size))

cluster_sizes.sort(key=lambda x: x[1], reverse=True)

print("\nTop 10 largest ice clusters:")
print(f"{'Rank':>4} {'Pixels':>10} {'Area km²':>10}")
for rank, (cluster_id, size) in enumerate(cluster_sizes[:10], 1):
    area = size * pixel_area_m2 / 1e6
    print(f"{rank:>4} {size:>10,} {area:>10.3f}")