import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import label, center_of_mass
import pandas as pd

# ── LOAD DATA ─────────────────────────────────────────────────
sp_tif = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_SP.tif"

print("=== LOADING ICE MAP ===")
with rasterio.open(sp_tif) as src:
    ice_data     = src.read(1).astype(float)
    pixel_size_m = src.res[0]

pixel_area_m2 = pixel_size_m ** 2   # 25 x 25 = 625 m²

# ── CLUSTER ANALYSIS ──────────────────────────────────────────
labeled, num_clusters = label(ice_data == 1)
print(f"Total ice clusters : {num_clusters}")

# ── ICE VOLUME ESTIMATION ─────────────────────────────────────
print("\n=== ICE VOLUME ESTIMATES ===")
print("Based on radar backscatter model and dielectric assumptions")
print("Depth assumption: top 5 meters of lunar regolith\n")

# scientific assumptions from literature
depth_m           = 5.0    # problem statement says top 5 meters
ice_concentration = 0.30   # 30% ice in regolith (Putrevu et al 2023)
ice_density_kg_m3 = 917    # kg/m³
water_density     = 1000   # kg/m³
regolith_porosity = 0.45   # lunar regolith porosity

results = []

for i in range(1, num_clusters + 1):
    mask       = labeled == i
    pixels     = np.sum(mask)
    area_m2    = pixels * pixel_area_m2
    area_km2   = area_m2 / 1e6

    # volume calculations
    total_volume_m3  = area_m2 * depth_m
    ice_volume_m3    = total_volume_m3 * ice_concentration
    ice_mass_kg      = ice_volume_m3 * ice_density_kg_m3
    water_equiv_m3   = ice_volume_m3 * (ice_density_kg_m3/water_density)
    water_litres     = water_equiv_m3 * 1000
    water_tonnes     = ice_mass_kg / 1000

    # centroid
    centroid = center_of_mass(mask)

    results.append({
        'cluster'         : i,
        'pixels'          : pixels,
        'area_km2'        : round(area_km2, 3),
        'total_vol_m3'    : round(total_volume_m3, 0),
        'ice_vol_m3'      : round(ice_volume_m3, 0),
        'ice_mass_tonnes' : round(water_tonnes, 1),
        'water_litres'    : round(water_litres, 0),
        'centroid_row'    : int(centroid[0]),
        'centroid_col'    : int(centroid[1]),
    })

    print(f"Cluster {i}:")
    print(f"  Area              : {area_km2:.3f} km²")
    print(f"  Total volume      : {total_volume_m3:,.0f} m³")
    print(f"  Ice volume (30%)  : {ice_volume_m3:,.0f} m³")
    print(f"  Ice mass          : {water_tonnes:,.1f} tonnes")
    print(f"  Water equivalent  : {water_litres:,.0f} litres")
    print()

# ── TOTAL ACROSS ALL CLUSTERS ──────────────────────────────────
df = pd.DataFrame(results)
total_area    = df['area_km2'].sum()
total_ice_m3  = df['ice_vol_m3'].sum()
total_tonnes  = df['ice_mass_tonnes'].sum()
total_litres  = df['water_litres'].sum()

print("=" * 50)
print("TOTAL ICE ESTIMATES — LUNAR SOUTH POLE")
print("=" * 50)
print(f"Total ice area       : {total_area:.3f} km²")
print(f"Total ice volume     : {total_ice_m3:,.0f} m³")
print(f"Total ice mass       : {total_tonnes:,.1f} tonnes")
print(f"Total water equiv    : {total_litres:,.0f} litres")
print(f"People supplied/year : "
      f"{total_litres//(365*2):,.0f} "
      f"(at 2L/day per person)")
print("=" * 50)

# ── SENSITIVITY ANALYSIS ──────────────────────────────────────
print("\n=== SENSITIVITY ANALYSIS ===")
print("How ice volume changes with different assumptions:\n")

scenarios = [
    ("Conservative (10% ice)", 0.10),
    ("Moderate (20% ice)",     0.20),
    ("Best estimate (30% ice)",0.30),
    ("Optimistic (40% ice)",   0.40),
    ("Maximum (50% ice)",      0.50),
]

total_area_m2 = total_area * 1e6
print(f"{'Scenario':35s} {'Ice Vol m³':>15} {'Tonnes':>12}")
for name, conc in scenarios:
    vol    = total_area_m2 * depth_m * conc
    tonnes = vol * ice_density_kg_m3 / 1000
    marker = " ← used" if conc == 0.30 else ""
    print(f"{name:35s} {vol:>15,.0f} {tonnes:>12,.0f}{marker}")

# ── VISUALIZE ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.patch.set_facecolor('#0a0a1a')
fig.suptitle('Chandrayaan-2 DFSAR — Ice Volume Analysis\n'
             'Lunar South Pole (85°-90°)',
             color='white', fontsize=13)

# Panel 1 — ice area by cluster
colors = plt.cm.Blues(np.linspace(0.4, 1.0, len(results)))
bars   = axes[0,0].bar([f"C{r['cluster']}" for r in results],
                        [r['area_km2'] for r in results],
                        color=colors)
axes[0,0].set_title('Ice Area by Cluster (km²)', color='white')
axes[0,0].set_ylabel('Area km²', color='white')
axes[0,0].tick_params(colors='white')
axes[0,0].set_facecolor('#1a1a2e')
for bar, r in zip(bars, results):
    axes[0,0].text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + 0.5,
                   f"{r['area_km2']:.1f}",
                   ha='center', color='white', fontsize=8)

# Panel 2 — ice volume by cluster
bars2 = axes[0,1].bar([f"C{r['cluster']}" for r in results],
                       [r['ice_vol_m3']/1e6 for r in results],
                       color=colors)
axes[0,1].set_title('Ice Volume by Cluster (million m³)', color='white')
axes[0,1].set_ylabel('Volume (×10⁶ m³)', color='white')
axes[0,1].tick_params(colors='white')
axes[0,1].set_facecolor('#1a1a2e')
for bar, r in zip(bars2, results):
    axes[0,1].text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + 0.5,
                   f"{r['ice_vol_m3']/1e6:.1f}M",
                   ha='center', color='white', fontsize=8)

# Panel 3 — sensitivity analysis
concs  = [s[1] for s in scenarios]
vols   = [total_area_m2 * depth_m * c / 1e6 for c in concs]
labels = [s[0].split('(')[1].replace(')', '') for s in scenarios]
axes[1,0].bar(labels, vols,
              color=['#e74c3c','#f39c12','#2ecc71','#3498db','#9b59b6'])
axes[1,0].set_title('Sensitivity Analysis\n(total ice volume vs concentration)',
                     color='white')
axes[1,0].set_ylabel('Ice Volume (million m³)', color='white')
axes[1,0].tick_params(colors='white', axis='y')
axes[1,0].tick_params(colors='white', axis='x', labelsize=7)
axes[1,0].set_facecolor('#1a1a2e')
axes[1,0].axhline(vols[2], color='yellow', linestyle='--',
                   linewidth=1.5, label='Best estimate')
axes[1,0].legend(facecolor='#1a1a2e', labelcolor='white')

# Panel 4 — ice map with cluster labels
axes[1,1].imshow(ice_data, cmap='Blues', origin='upper', alpha=0.9)
axes[1,1].set_facecolor('#0a0a1a')
for r in results:
    axes[1,1].plot(r['centroid_col'], r['centroid_row'],
                   'o', color='red', markersize=8, zorder=5)
    axes[1,1].annotate(
        f"C{r['cluster']}\n{r['area_km2']:.1f}km²",
        xy=(r['centroid_col'], r['centroid_row']),
        color='white', fontsize=7, fontweight='bold',
        xytext=(r['centroid_col']+50, r['centroid_row']-50))
axes[1,1].set_title('Ice Cluster Map with Labels', color='white')
axes[1,1].tick_params(colors='white')

plt.tight_layout()
plt.savefig(r"D:\isro hackathon\outputs\ice_volume_analysis.png",
            dpi=200, facecolor='#0a0a1a')
plt.show()
print("\nSaved: ice_volume_analysis.png")

# ── SAVE RESULTS ──────────────────────────────────────────────
df.to_csv(r"D:\isro hackathon\outputs\ice_volume_results.csv", index=False)
print("Saved: ice_volume_results.csv")

print("\n=== PHASE 4 COMPLETE ===")
print(f"Total ice found   : {total_ice_m3:,.0f} m³")
print(f"Total water equiv : {total_tonnes:,.1f} tonnes")
print("Next: Run 05_streamlit_app.py")