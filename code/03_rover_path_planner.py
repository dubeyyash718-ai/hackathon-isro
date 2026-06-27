import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import label, center_of_mass, distance_transform_edt
import pandas as pd

# ── LOAD DATA ─────────────────────────────────────────────────
sp_tif = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_SP.tif"

print("=== LOADING ICE MAP ===")
with rasterio.open(sp_tif) as src:
    ice_data     = src.read(1).astype(float)
    pixel_size_m = src.res[0]

landing_df  = pd.read_csv(r"D:\isro hackathon\outputs\landing_sites.csv")
clusters_df = pd.read_csv(r"D:\isro hackathon\outputs\ice_clusters.csv")

# ── IMPROVED PATH PLANNER ─────────────────────────────────────
def plan_safe_path(ice_map, start, end, pixel_size_m=25.0):
    """
    Plans path that goes AROUND ice not through it
    Uses distance transform to find safe corridor
    """
    # safe terrain = NOT ice
    safe_terrain = (ice_map == 0).astype(float)

    # distance from ice — higher = safer
    dist_from_ice = distance_transform_edt(safe_terrain)

    # cost = inverse of safety
    # pixels far from ice = low cost (preferred)
    # pixels on ice = very high cost (avoid)
    cost = np.ones_like(ice_map)
    cost[ice_map == 1] = 10000   # impassable ice

    # prefer paths far from ice edges
    safe_bonus = np.clip(dist_from_ice, 0, 20)
    cost = cost - safe_bonus * 0.5
    cost = np.clip(cost, 0.1, 10000)

    # simple gradient path following safe terrain
    r0, c0 = start
    r1, c1 = end

    path = [(r0, c0)]
    curr_r, curr_c = r0, c0

    max_steps = 2000
    visited   = set()
    visited.add((r0, c0))

    directions = [(-1,-1),(-1,0),(-1,1),
                  (0,-1),        (0,1),
                  (1,-1), (1,0), (1,1)]

    for step in range(max_steps):
        if abs(curr_r - r1) <= 2 and abs(curr_c - c1) <= 2:
            break

        best_next  = None
        best_score = float('inf')

        for dr, dc in directions:
            nr, nc = curr_r + dr, curr_c + dc
            if not (0 <= nr < ice_map.shape[0] and
                    0 <= nc < ice_map.shape[1]):
                continue
            if (nr, nc) in visited:
                continue
            if ice_map[nr, nc] == 1:
                continue  # skip ice pixels

            # score = terrain cost + distance to goal
            remaining = np.sqrt((nr-r1)**2 + (nc-c1)**2)
            score     = cost[nr, nc] + remaining * 0.8

            if score < best_score:
                best_score = score
                best_next  = (nr, nc)

        if best_next is None:
            # stuck — allow crossing ice as last resort
            for dr, dc in directions:
                nr, nc = curr_r + dr, curr_c + dc
                if not (0 <= nr < ice_map.shape[0] and
                        0 <= nc < ice_map.shape[1]):
                    continue
                if (nr, nc) in visited:
                    continue
                remaining = np.sqrt((nr-r1)**2 + (nc-c1)**2)
                score     = remaining
                if score < best_score:
                    best_score = score
                    best_next  = (nr, nc)

        if best_next is None:
            break

        visited.add(best_next)
        path.append(best_next)
        curr_r, curr_c = best_next

    path.append(end)
    path_array = np.array(path)

    # stats
    path_km      = len(path_array) * pixel_size_m / 1000
    ice_crossings = sum(1 for r, c in path
                        if 0 <= r < ice_map.shape[0]
                        and 0 <= c < ice_map.shape[1]
                        and ice_map[r, c] == 1)
    safety = round((1 - ice_crossings / max(len(path), 1)) * 100, 1)

    return path_array, path_km, ice_crossings, safety


# ── PLAN PATHS FOR ALL CLUSTERS ───────────────────────────────
print("\n=== PLANNING IMPROVED ROVER PATHS ===")

paths      = []
path_stats = []

for idx, site in landing_df.iterrows():
    rank = int(site['cluster_rank'])
    if rank > 3:
        continue

    cluster = clusters_df.iloc[rank-1]
    start   = (int(site['landing_row']),   int(site['landing_col']))
    end     = (int(cluster['centroid_row']), int(cluster['centroid_col']))

    print(f"\nCluster {rank} — planning path...")
    print(f"  Start: {start}  End: {end}")
    print(f"  Straight distance: "
          f"{np.sqrt((end[0]-start[0])**2+(end[1]-start[1])**2)*pixel_size_m/1000:.2f}km")

    # work on local region for speed
    margin  = 300
    r_min   = max(0, min(start[0],end[0]) - margin)
    r_max   = min(ice_data.shape[0], max(start[0],end[0]) + margin)
    c_min   = max(0, min(start[1],end[1]) - margin)
    c_max   = min(ice_data.shape[1], max(start[1],end[1]) + margin)

    local_ice   = ice_data[r_min:r_max, c_min:c_max]
    local_start = (start[0]-r_min, start[1]-c_min)
    local_end   = (end[0]-r_min,   end[1]-c_min)

    path_local, path_km, ice_cross, safety = plan_safe_path(
        local_ice, local_start, local_end, pixel_size_m)

    # global coords
    path_global = path_local + np.array([r_min, c_min])
    paths.append(path_global)

    stats = {
        'cluster_rank'  : rank,
        'area_km2'      : site['area_km2'],
        'path_length_km': round(path_km, 2),
        'ice_crossings' : ice_cross,
        'safety_score'  : safety,
        'priority'      : site['priority'],
        'straight_km'   : round(np.sqrt((end[0]-start[0])**2 +
                                        (end[1]-start[1])**2)
                                 * pixel_size_m / 1000, 2)
    }
    path_stats.append(stats)

    print(f"  Path length  : {path_km:.2f} km")
    print(f"  Straight dist: {stats['straight_km']} km")
    print(f"  Ice crossings: {ice_cross}")
    print(f"  Safety score : {safety}%")

# ── VISUALIZE ─────────────────────────────────────────────────
print("\n=== CREATING MISSION MAPS ===")
path_colors = ['lime', 'orange', 'cyan']

fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.patch.set_facecolor('#0a0a1a')
fig.suptitle('Chandrayaan-2 DFSAR — Rover Traverse Planning\n'
             'Lunar South Pole Ice Access Mission',
             color='white', fontsize=13)

for i, (path, stats) in enumerate(zip(paths, path_stats)):
    color  = path_colors[i]
    margin = 200

    r_min = max(0, path[:,0].min() - margin)
    r_max = min(ice_data.shape[0], path[:,0].max() + margin)
    c_min = max(0, path[:,1].min() - margin)
    c_max = min(ice_data.shape[1], path[:,1].max() + margin)

    zoom_ice = ice_data[r_min:r_max, c_min:c_max]
    axes[i].imshow(zoom_ice, cmap='Blues', origin='upper', alpha=0.9)
    axes[i].set_facecolor('#0a0a1a')

    # path
    axes[i].plot(path[:,1]-c_min, path[:,0]-r_min,
                 color=color, linewidth=2, label='Rover path')

    # waypoints
    step = max(1, len(path)//8)
    for wp_i, wp in enumerate(path[::step]):
        axes[i].plot(wp[1]-c_min, wp[0]-r_min,
                     'o', color='yellow', markersize=4, zorder=6)

    # start and end markers
    axes[i].plot(path[0,1]-c_min,  path[0,0]-r_min,
                 '^', color='lime', markersize=14,
                 zorder=10, label='Landing site')
    axes[i].plot(path[-1,1]-c_min, path[-1,0]-r_min,
                 '*', color='red', markersize=14,
                 zorder=10, label='Ice target')

    axes[i].set_title(
        f'Cluster {stats["cluster_rank"]} '
        f'({stats["area_km2"]:.1f} km²)\n'
        f'Path: {stats["path_length_km"]}km  '
        f'Safety: {stats["safety_score"]}%',
        color='white', fontsize=10)
    axes[i].legend(facecolor='#1a1a2e', labelcolor='white', fontsize=7)
    axes[i].tick_params(colors='white')

plt.tight_layout()
plt.savefig(r"D:\isro hackathon\outputs\rover_paths_improved.png",
            dpi=200, facecolor='#0a0a1a')
plt.show()
print("Saved: rover_paths_improved.png")

# ── SAVE + SUMMARY ────────────────────────────────────────────
df_stats = pd.DataFrame(path_stats)
df_stats.to_csv(r"D:\isro hackathon\outputs\rover_path_stats.csv",
                index=False)

print("\n=== FINAL ROVER PATH SUMMARY ===")
print(f"{'Cluster':>8} {'Area km²':>10} {'Path km':>10} "
      f"{'Safety%':>10} {'Priority':>10}")
for s in path_stats:
    print(f"{s['cluster_rank']:>8} {s['area_km2']:>10.1f} "
          f"{s['path_length_km']:>10.2f} "
          f"{s['safety_score']:>10.1f} {s['priority']:>10}")

print("\n=== PHASE 3 COMPLETE ===")
print("Best route: Cluster 1 — largest ice target")
print("Next: Run 04_ice_volume_estimate.py")