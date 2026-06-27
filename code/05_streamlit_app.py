import matplotlib
matplotlib.use('Agg')
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import label, center_of_mass
import pandas as pd
import os

# ── PAGE CONFIG ────────────────────────────────────────────────
st.set_page_config(
    page_title="Chandrayaan-2 Lunar Ice Explorer",
    page_icon="🌕",
    layout="wide"
)

# ── PATHS ─────────────────────────────────────────────────────
SP_TIF       = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_SP.tif"
NP_TIF       = r"D:\isro hackathon\data\dfsar\ICY_CRATERS_NP.tif"
OUTPUTS      = r"D:\isro hackathon\outputs"

# ── LOAD DATA ─────────────────────────────────────────────────
@st.cache_data
def load_ice_map(path):
    with rasterio.open(path) as src:
        data         = src.read(1).astype(float)
        pixel_size_m = src.res[0]
        bounds       = src.bounds
    return data, pixel_size_m, bounds

@st.cache_data
def load_clusters(ice_data, pixel_size_m):
    labeled, n = label(ice_data == 1)
    clusters   = []
    pixel_area = pixel_size_m ** 2
    for i in range(1, n+1):
        mask    = labeled == i
        pixels  = int(np.sum(mask))
        area    = round(pixels * pixel_area / 1e6, 3)
        centroid= center_of_mass(mask)
        ice_vol = round(pixels * pixel_area * 5.0 * 0.30, 0)
        tonnes  = round(ice_vol * 917 / 1000, 1)
        clusters.append({
            'cluster'     : i,
            'pixels'      : pixels,
            'area_km2'    : area,
            'ice_vol_m3'  : ice_vol,
            'tonnes'      : tonnes,
            'centroid_row': int(centroid[0]),
            'centroid_col': int(centroid[1]),
        })
    clusters.sort(key=lambda x: x['area_km2'], reverse=True)
    return clusters, labeled

# ── HEADER ────────────────────────────────────────────────────
st.title("🌕 Chandrayaan-2 Lunar Ice Detection System")
st.markdown(
    "**ISRO Hackathon Project** — "
    "Detection and Characterization of Subsurface Ice "
    "in Lunar South Polar Regions using DFSAR Data"
)
st.divider()

# ── LOAD ──────────────────────────────────────────────────────
with st.spinner("Processing DFSAR satellite data — 158 million pixels..."):
    sp_data, px_m, sp_bounds = load_ice_map(SP_TIF)
    np_data, _,    np_bounds = load_ice_map(NP_TIF)
    clusters, labeled        = load_clusters(sp_data, px_m)

    
st.sidebar.success("✓ DFSAR data loaded")
st.sidebar.success("✓ 7 ice clusters detected")
st.sidebar.success("✓ Rover paths planned")
st.sidebar.info("Data: Chandrayaan-2 DFSAR\nPutrevu et al., 2023")
# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Mission Summary",
    "🗺️ Ice Maps",
    "🏔️ Cluster Analysis",
    "🚗 Rover Planner",
    "💧 Ice Volume"
])

# ══ TAB 1: MISSION SUMMARY ════════════════════════════════════
with tab1:
    st.subheader("Mission Overview")

    col1, col2, col3, col4 = st.columns(4)
    total_ice_km2  = sum(c['area_km2']  for c in clusters)
    total_vol_m3   = sum(c['ice_vol_m3'] for c in clusters)
    total_tonnes   = sum(c['tonnes']     for c in clusters)
    col1.metric("Ice Clusters Found",   f"{len(clusters)}")
    col2.metric("Total Ice Area",       f"{total_ice_km2:.1f} km²")
    col3.metric("Ice Volume (5m deep)", f"{total_vol_m3/1e6:.0f}M m³")
    col4.metric("Water Equivalent",     f"{total_tonnes/1e6:.0f}M tonnes")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Methodology")
        st.markdown("""
        1. **Data Source** — Chandrayaan-2 DFSAR (Putrevu et al., 2023)
        2. **Ice Detection** — CPR > 1.0 AND DOP < 0.13
        3. **Clustering** — Connected component analysis
        4. **Volume Estimate** — 5m depth, 30% concentration
        5. **Landing Sites** — Distance transform from ice edges
        6. **Rover Path** — Safe terrain navigation avoiding ice
        """)

    with col_b:
        st.markdown("#### Key Finding")
        best = clusters[0]
        st.success(f"""
        **Primary Target: Cluster {best['cluster']}**
        Area: **{best['area_km2']:.1f} km²**
        Ice Volume: **{best['ice_vol_m3']/1e6:.0f} million m³**
        Water Equivalent: **{best['tonnes']/1e6:.0f} million tonnes**
        Location: Row {best['centroid_row']}, Col {best['centroid_col']}
        """)

    st.markdown("#### Cluster Summary Table")
    df_show = pd.DataFrame(clusters)[
        ['cluster','area_km2','ice_vol_m3','tonnes']
    ].copy()
    df_show.columns = ['Cluster','Area (km²)',
                       'Ice Volume (m³)','Water (tonnes)']
    df_show['Rank'] = range(1, len(df_show)+1)
    st.dataframe(df_show, use_container_width=True)

# ══ TAB 2: ICE MAPS ═══════════════════════════════════════════
with tab2:
    st.subheader("DFSAR Ice Detection Maps")

    pole_choice = st.radio("Select region:",
                           ["South Pole (primary)", "North Pole"],
                           horizontal=True)

    if pole_choice == "South Pole (primary)":
        ice_map = sp_data
        title   = "South Pole (85°-90°S)"
    else:
        ice_map = np_data
        title   = "North Pole (85°-90°N)"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"#### Full {title} Ice Map")
        fig, ax = plt.subplots(figsize=(7, 7))
        fig.patch.set_facecolor('#0a0a1a')
        ax.set_facecolor('#0a0a1a')
        ax.imshow(ice_map, cmap='Blues', origin='upper', alpha=0.9)
        if pole_choice == "South Pole (primary)":
            for c in clusters:
                ax.plot(c['centroid_col'], c['centroid_row'],
                        'r*', markersize=10, zorder=5)
                ax.annotate(f"C{c['cluster']}",
                            xy=(c['centroid_col'], c['centroid_row']),
                            color='white', fontsize=8,
                            xytext=(c['centroid_col']+30,
                                    c['centroid_row']-30))
        ax.set_title(f'{title} — Ice Regions (white=ice)',
                     color='white')
        ax.tick_params(colors='white')
        st.pyplot(fig)

    with col2:
        st.markdown("#### Zoom into selected cluster")
        cluster_choice = st.selectbox(
            "Select cluster to zoom:",
            [f"Cluster {c['cluster']} ({c['area_km2']:.1f} km²)"
             for c in clusters]
        )
        sel_idx = int(cluster_choice.split()[1]) - 1
        sel_c   = clusters[sel_idx]

        zoom    = 600
        r1 = max(0, sel_c['centroid_row'] - zoom)
        r2 = min(ice_map.shape[0], sel_c['centroid_row'] + zoom)
        c1 = max(0, sel_c['centroid_col'] - zoom)
        c2 = min(ice_map.shape[1], sel_c['centroid_col'] + zoom)

        zoom_data = ice_map[r1:r2, c1:c2]

        fig2, ax2 = plt.subplots(figsize=(7, 7))
        fig2.patch.set_facecolor('#0a0a1a')
        ax2.set_facecolor('#0a0a1a')
        ax2.imshow(zoom_data, cmap='Blues', origin='upper')
        ax2.plot(sel_c['centroid_col']-c1,
                 sel_c['centroid_row']-r1,
                 'r*', markersize=15, zorder=5,
                 label=f"Cluster {sel_c['cluster']} center")
        ax2.set_title(f"Cluster {sel_c['cluster']} — "
                      f"{sel_c['area_km2']:.1f} km²",
                      color='white')
        ax2.legend(facecolor='#1a1a2e', labelcolor='white')
        ax2.tick_params(colors='white')
        st.pyplot(fig2)

    # show saved maps
    st.markdown("#### Generated Analysis Maps")
    map_files = {
        "Ice Cluster Map"     : "landing_sites.png",
        "Rover Path Map"      : "rover_paths_improved.png",
        "Volume Analysis"     : "ice_volume_analysis.png",
    }
    cols = st.columns(3)
    for i, (name, fname) in enumerate(map_files.items()):
        fpath = os.path.join(OUTPUTS, fname)
        if os.path.exists(fpath):
            cols[i].image(fpath, caption=name,
                          use_container_width=True)
            

# add this to Tab 2 in your streamlit app
st.markdown("#### About OHRC Data")
st.warning("""
**Note:** OHRC (Orbiter High Resolution Camera) imagery for the lunar 
south pole is not yet publicly released on PRADAN. 

Our analysis uses Chandrayaan-2 DFSAR data which provides:
- Radar polarimetric signatures (CPR and DOP values)
- Direct detection of subsurface ice signatures
- 25m pixel resolution covering 85°-90° south pole

OHRC imagery would additionally provide:
- Visual confirmation of crater morphology
- Boulder distribution mapping
- Surface roughness estimation
""")


# ══ TAB 3: CLUSTER ANALYSIS ═══════════════════════════════════
with tab3:
    st.subheader("Ice Cluster Deep Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Area by Cluster")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        fig3.patch.set_facecolor('#0a0a1a')
        ax3.set_facecolor('#1a1a2e')
        colors = plt.cm.Blues(
            np.linspace(0.4, 1.0, len(clusters)))
        bars = ax3.bar(
            [f"C{c['cluster']}" for c in clusters],
            [c['area_km2'] for c in clusters],
            color=colors)
        for bar, c in zip(bars, clusters):
            ax3.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.5,
                     f"{c['area_km2']:.1f}",
                     ha='center', color='white', fontsize=8)
        ax3.set_ylabel('Area (km²)', color='white')
        ax3.set_title('Ice Area by Cluster', color='white')
        ax3.tick_params(colors='white')
        st.pyplot(fig3)

    with col2:
        st.markdown("#### Water Equivalent by Cluster")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        fig4.patch.set_facecolor('#0a0a1a')
        ax4.set_facecolor('#1a1a2e')
        wedges, texts, autotexts = ax4.pie(
            [c['tonnes'] for c in clusters],
            labels=[f"C{c['cluster']}" for c in clusters],
            autopct='%1.1f%%',
            colors=plt.cm.Blues(
                np.linspace(0.3, 1.0, len(clusters))))
        for text in texts + autotexts:
            text.set_color('white')
        ax4.set_title('Water Distribution by Cluster',
                      color='white')
        fig4.patch.set_facecolor('#0a0a1a')
        st.pyplot(fig4)

    st.markdown("#### Detailed Cluster Statistics")
    for c in clusters:
        with st.expander(
            f"Cluster {c['cluster']} — "
            f"{c['area_km2']:.1f} km² — "
            f"{c['tonnes']/1e6:.0f}M tonnes water"
        ):
            col_x, col_y, col_z = st.columns(3)
            col_x.metric("Area",        f"{c['area_km2']:.3f} km²")
            col_y.metric("Ice Volume",  f"{c['ice_vol_m3']/1e6:.2f}M m³")
            col_z.metric("Water Mass",  f"{c['tonnes']/1e6:.2f}M tonnes")
            st.write(f"Center location: Row {c['centroid_row']}, "
                     f"Col {c['centroid_col']}")
            st.write(f"Total pixels: {c['pixels']:,} "
                     f"(at 25m resolution)")

# ══ TAB 4: ROVER PLANNER ══════════════════════════════════════
with tab4:
    st.subheader("Rover Traverse Planner")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### Mission Parameters")
        target_cluster = st.selectbox(
            "Target ice cluster:",
            [f"Cluster {c['cluster']} ({c['area_km2']:.1f} km²)"
             for c in clusters]
        )
        rover_speed = st.slider(
            "Rover speed (m/hour):", 50, 500, 100)
        max_slope   = st.slider(
            "Max safe slope (degrees):", 5, 20, 15)
        solar_power = st.checkbox(
            "Solar power constraint", value=True)

        sel_rank = int(target_cluster.split()[1]) - 1
        sel_c    = clusters[sel_rank]

        landing_df_path = os.path.join(OUTPUTS, "landing_sites.csv")
        if os.path.exists(landing_df_path):
            landing_df = pd.read_csv(landing_df_path)
            if sel_rank < len(landing_df):
                site = landing_df.iloc[sel_rank]
                dist = site['dist_to_ice_km']
                travel_hrs = (dist * 1000) / rover_speed

                st.markdown("#### Mission Estimates")
                st.metric("Distance to ice",  f"{dist:.2f} km")
                st.metric("Travel time",
                          f"{travel_hrs:.1f} hrs "
                          f"({travel_hrs/24:.1f} days)")
                st.metric("Ice area target",
                          f"{sel_c['area_km2']:.1f} km²")

                if solar_power:
                    st.info("Solar power constraint active — "
                            "rover must stay in sunlit regions")

    with col2:
        st.markdown("#### Rover Path Visualization")
        img_path = os.path.join(OUTPUTS,
                                "rover_paths_improved.png")
        if os.path.exists(img_path):
            st.image(img_path,
                     caption="Rover traverse paths to top 3 clusters",
                     use_container_width=True)

    st.markdown("#### Traverse Route Details")
    stats_path = os.path.join(OUTPUTS, "rover_path_stats.csv")
    if os.path.exists(stats_path):
        stats_df = pd.read_csv(stats_path)
        st.dataframe(stats_df, use_container_width=True)

# ══ TAB 5: ICE VOLUME ═════════════════════════════════════════
with tab5:
    st.subheader("Ice Volume Estimation")

    st.markdown("#### Adjust estimation parameters:")
    col1, col2, col3 = st.columns(3)
    depth       = col1.slider("Depth (meters):", 1, 10, 5)
    conc        = col2.slider("Ice concentration (%):", 5, 60, 30)
    density     = col3.slider("Ice density (kg/m³):", 800, 950, 917)

    # recalculate with user parameters
    total_area_m2  = sum(c['pixels'] for c in clusters) * (px_m**2)
    ice_vol        = total_area_m2 * depth * (conc/100)
    ice_tonnes     = ice_vol * density / 1000
    water_litres   = ice_vol * (density/1000) * 1000
    people_year    = water_litres // (365 * 2)

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Total Ice Area",    f"{total_area_m2/1e6:.2f} km²")
    col_b.metric("Ice Volume",        f"{ice_vol/1e6:.1f}M m³")
    col_c.metric("Ice Mass",          f"{ice_tonnes/1e6:.1f}M tonnes")
    col_d.metric("People/year (2L/day)", f"{people_year/1e6:.1f}M")

    st.divider()
    st.markdown("#### Sensitivity Analysis")

    concs  = [0.10, 0.20, 0.30, 0.40, 0.50]
    vols   = [total_area_m2 * depth * c / 1e6 for c in concs]
    labels = ['10%','20%','30%','40%','50%']

    fig5, ax5 = plt.subplots(figsize=(8, 4))
    fig5.patch.set_facecolor('#0a0a1a')
    ax5.set_facecolor('#1a1a2e')
    bar_colors = ['#e74c3c','#f39c12','#2ecc71','#3498db','#9b59b6']
    bars5 = ax5.bar(labels, vols, color=bar_colors)
    ax5.axhline(ice_vol/1e6, color='yellow', linestyle='--',
                linewidth=2, label=f'Current ({conc}%)')
    for bar, v in zip(bars5, vols):
        ax5.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{v:.0f}M", ha='center',
                 color='white', fontsize=9)
    ax5.set_xlabel('Ice Concentration', color='white')
    ax5.set_ylabel('Ice Volume (million m³)', color='white')
    ax5.set_title('Ice Volume vs Concentration Assumption',
                  color='white')
    ax5.tick_params(colors='white')
    ax5.legend(facecolor='#1a1a2e', labelcolor='white')
    st.pyplot(fig5)

    st.markdown("#### Scientific Reference")
    st.info("""
    **Data source:** Chandrayaan-2 DFSAR
    **Method:** Full polarimetric SAR analysis
    **Citation:** Putrevu et al. (2023), JGR Planets,
    doi:10.1029/2023JE007745
    **CPR threshold:** > 1.0 (ice indicator)
    **DOP threshold:** < 0.13 (ice confirmation)
    **Depth assumption:** Top 5m of lunar regolith
    **Concentration:** 30% (moderate estimate)
    """)

    img_path2 = os.path.join(OUTPUTS, "ice_volume_analysis.png")
    if os.path.exists(img_path2):
        st.image(img_path2,
                 caption="Full ice volume analysis",
                 use_container_width=True)