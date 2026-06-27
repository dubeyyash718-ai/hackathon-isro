import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import label, center_of_mass, gaussian_filter
import pandas as pd

# ── LOAD ICE MAP ───────────────────────────────────────────────
sp_tif = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_SP.tif"

print("=== LOADING ICE MAP ===")
with rasterio.open(sp_tif) as src:
    ice_data      = src.read(1).astype(float)
    transform     = src.transform
    pixel_size_m  = src.res[0]
    bounds        = src.bounds

print(f"Ice map loaded: {ice_data.shape}")
print(f"Pixel size    : {pixel_size_m}m")

# ── FIND ALL 7 ICE CLUSTERS ───────────────────────────────────
print("\n=== ANALYSING ICE CLUSTERS ===")
labeled, num_clusters = label(ice_data == 1)
print(f"Total clusters: {num_clusters}")

pixel_area_m2 = pixel_size_m ** 2

clusters = []
for i in range(1, num_clusters + 1):
    mask        = labeled == i
    size        = np.sum(mask)
    area_km2    = (size * pixel_area_m2) / 1e6
    centroid    = center_of_mass(mask)
    
    # density = how concentrated the ice is
    region_rows = np.where(np.any(mask, axis=1))[0]
    region_cols = np.where(np.any(mask, axis=0))[0]
    if len(region_rows) > 0 and len(region_cols) > 0:
        height = region_rows[-1] - region_rows[0] + 1
        width  = region_cols[-1] - region_cols[0] + 1
        density = size / (height * width)
    else:
        density = 0

    clusters.append({
        'cluster_id'  : i,
        'pixels'      : size,
        'area_km2'    : round(area_km2, 3),
        'centroid_row': int(centroid[0]),
        'centroid_col': int(centroid[1]),
        'density'     : round(density, 3)
    })

clusters.sort(key=lambda x: x['area_km2'], reverse=True)

print(f"\n{'Rank':>4} {'Area km²':>10} {'Density':>10} {'Center Row':>12} {'Center Col':>12}")
for rank, c in enumerate(clusters, 1):
    print(f"{rank:>4} {c['area_km2']:>10.3f} {c['density']:>10.3f} "
          f"{c['centroid_row']:>12} {c['centroid_col']:>12}")

# ── FIND SAFE LANDING ZONES ───────────────────────────────────
print("\n=== FINDING SAFE LANDING ZONES ===")

# safe zone = NOT on ice (avoid unstable ground)
#           + close to ice (within 5km = 200 pixels at 25m)
#           + away from cluster edges (stable terrain)

from scipy.ndimage import distance_transform_edt, binary_dilation

# distance from ice in pixels
dist_from_ice = distance_transform_edt(ice_data == 0)

# safe distance: 4-200 pixels from ice edge (100m to 5km)
near_ice  = (dist_from_ice >= 4) & (dist_from_ice <= 200)

# avoid ice itself (unstable)
not_on_ice = ice_data == 0

# combine conditions
landing_zone = near_ice & not_on_ice

print(f"Valid landing pixels : {np.sum(landing_zone):,}")
print(f"Landing area         : {np.sum(landing_zone) * pixel_area_m2 / 1e6:.2f} km²")

# ── FIND BEST LANDING SITE FOR EACH CLUSTER ───────────────────
print("\n=== BEST LANDING SITE PER CLUSTER ===")
landing_sites = []

for rank, c in enumerate(clusters, 1):
    # get this cluster's mask
    cluster_mask = labeled == c['cluster_id']
    
    # find landing pixels near this specific cluster
    cluster_dist = distance_transform_edt(~cluster_mask)
    near_this    = (cluster_dist >= 4) & (cluster_dist <= 200) & not_on_ice
    
    if np.sum(near_this) == 0:
        near_this = (cluster_dist >= 4) & (cluster_dist <= 500) & not_on_ice
    
    if np.sum(near_this) > 0:
        # pick center of landing zone near this cluster
        landing_pixels = np.argwhere(near_this)
        center_idx     = len(landing_pixels) // 2
        landing_row    = int(landing_pixels[center_idx][0])
        landing_col    = int(landing_pixels[center_idx][1])

        # distance to ice edge in km
        dist_km = cluster_dist[landing_row, landing_col] * pixel_size_m / 1000

        landing_sites.append({
            'cluster_rank' : rank,
            'area_km2'     : c['area_km2'],
            'landing_row'  : landing_row,
            'landing_col'  : landing_col,
            'dist_to_ice_km': round(dist_km, 3),
            'priority'     : 'HIGH' if rank <= 2 else 'MEDIUM'
        })

        print(f"Cluster {rank} ({c['area_km2']:.1f} km²) → "
              f"Landing at row={landing_row}, col={landing_col}, "
              f"dist={dist_km:.2f}km, priority={landing_sites[-1]['priority']}")

# ── VISUALIZE ALL CLUSTERS + LANDING SITES ────────────────────
print("\n=== CREATING MISSION MAP ===")

fig, axes = plt.subplots(1, 2, figsize=(18, 9))
fig.patch.set_facecolor('#0a0a1a')
fig.suptitle('Chandrayaan-2 DFSAR — Ice Clusters & Landing Sites\n'
             'Lunar South Pole (85°-90°)',
             color='white', fontsize=14)

# ── Panel 1: full map with all clusters ───────────────────────
axes[0].imshow(ice_data, cmap='Blues', origin='upper', alpha=0.8)
axes[0].imshow(landing_zone,
               cmap='Greens', origin='upper', alpha=0.3)

colors = ['red','orange','yellow','cyan','magenta','lime','white']
for rank, c in enumerate(clusters, 1):
    color = colors[rank-1] if rank <= len(colors) else 'white'
    axes[0].plot(c['centroid_col'], c['centroid_row'],
                 'o', color=color, markersize=10,
                 label=f"Cluster {rank} ({c['area_km2']:.1f} km²)")
    axes[0].annotate(f" C{rank}",
                     xy=(c['centroid_col'], c['centroid_row']),
                     color=color, fontsize=9, fontweight='bold')

for site in landing_sites:
    axes[0].plot(site['landing_col'], site['landing_row'],
                 '^', color='white', markersize=8, zorder=10)

axes[0].set_title('All Ice Clusters + Landing Zones\n'
                  '(circles=ice centers, triangles=landing sites)',
                  color='white')
axes[0].legend(facecolor='#1a1a2e', labelcolor='white',
               fontsize=7, loc='upper right')
axes[0].tick_params(colors='white')
axes[0].set_facecolor('#0a0a1a')

# ── Panel 2: zoom into largest cluster ────────────────────────
c1          = clusters[0]
zoom_size   = 800
r1 = max(0, c1['centroid_row'] - zoom_size)
r2 = min(ice_data.shape[0], c1['centroid_row'] + zoom_size)
c_1 = max(0, c1['centroid_col'] - zoom_size)
c_2 = min(ice_data.shape[1], c1['centroid_col'] + zoom_size)

zoom_ice  = ice_data[r1:r2, c_1:c_2]
zoom_land = landing_zone[r1:r2, c_1:c_2]

axes[1].imshow(zoom_ice,  cmap='Blues',  origin='upper', alpha=0.9)
axes[1].imshow(zoom_land, cmap='Greens', origin='upper', alpha=0.4)

# mark landing site for cluster 1
if landing_sites:
    s = landing_sites[0]
    axes[1].plot(s['landing_col'] - c_1,
                 s['landing_row'] - r1,
                 '^', color='lime', markersize=15,
                 label='Best landing site', zorder=10)
    axes[1].plot(c1['centroid_col'] - c_1,
                 c1['centroid_row'] - r1,
                 '*', color='red', markersize=15,
                 label='Ice cluster center', zorder=10)

    # draw line between landing and ice
    axes[1].plot([s['landing_col'] - c_1, c1['centroid_col'] - c_1],
                 [s['landing_row'] - r1,  c1['centroid_row'] - r1],
                 'yellow', linewidth=2, linestyle='--',
                 label='Rover traverse')

axes[1].set_title(f'Zoom: Cluster 1 ({c1["area_km2"]:.1f} km²) — Primary Target',
                  color='white')
axes[1].legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
axes[1].tick_params(colors='white')
axes[1].set_facecolor('#0a0a1a')

plt.tight_layout()
plt.savefig(r"D:\isro hackathon\outputs\landing_sites.png",
            dpi=200, facecolor='#0a0a1a')
plt.show()
print("Saved: landing_sites.png")

# ── SAVE RESULTS ──────────────────────────────────────────────
df_clusters = pd.DataFrame(clusters)
df_landing  = pd.DataFrame(landing_sites)
df_clusters.to_csv(r"D:\isro hackathon\outputs\ice_clusters.csv",   index=False)
df_landing.to_csv( r"D:\isro hackathon\outputs\landing_sites.csv",  index=False)
print("Saved: ice_clusters.csv and landing_sites.csv")

print("\n=== PHASE 2 COMPLETE ===")
print(f"Found {num_clusters} ice clusters")
print(f"Best landing site: Cluster 1 ({clusters[0]['area_km2']:.1f} km²)")
print("Next: Run 03_rover_path_planner.py")