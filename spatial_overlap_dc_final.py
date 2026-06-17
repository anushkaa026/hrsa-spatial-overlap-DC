
#Import
import os
import pandas as pd
import geopandas as gpd
from scipy import stats
from libpysal.weights import Queen
import libpysal
from esda.moran import Moran
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

os.makedirs("outputs/maps_dc", exist_ok=True)

UNS_FILE  = "Full Unmet Need Score File (1).xlsx"
GCN_FILE  = "dcData.csv"
SHAPEFILE = "tl_2020_us_zcta520.shp"

DC_STATES = ['DC', 'MD', 'VA']

FIELDS = [
    ("Below 200% FPL",       "Below 200% Federal Poverty Level",           "Pop: Below 200% Federal Poverty Level (%) 2019-2023",                    True),
    ("No HS Diploma",        "No High School Diploma",                     "Pop: No High School Diploma, 25+ (%) 2019-2023",                         True),
    ("Unemployment",         "Unemployment",                               "Pop: Unemployment (%) 2019-2023",                                        False),
    ("Diabetes",             "Diabetes",                                   "Pop: Adults Ever Told Have Diabetes, Est. (%) 2023",                     False),
    ("Obesity",              "Obesity",                                    "Pop: Adults Who Are Obese, Est. (%) 2023",                               False),
    ("Smoking",              "Smoking",                                    "Pop: Adults Who Smoke, Est. (%) 2023",                                   False),
    ("Dental Visit",         "Dental Visit",                               "Pop: Adults With No Dental Visit in Past Year, Est. (%) 2022",          False),
    ("Broadband Access",     "Broadband Access",                           "Pop: Households With No Broadband (%) 2019-2023",                        True),
    ("Low Birthweight",      "Low Birthweight",                            "Pop: Low Birthweight (%) 2024",                                          True),
    ("All-Cause Mortality",  "All-Cause Mortality",                        "Pop: Age-Adjusted Mortality Rate (per 100,000), Est. 2018-2022",         False),
    ("HC Penetration",       "Health Center Penetration",                  "HCP: Penetration of Low-Income (%) 2024",                                True),
    ("HC Penetration Total", "Health Center Penetration Total Population", "HCP: Penetration of Total Population (%) 2024",                          True),
]

# load UNS, filter to DC/MD/VA, one row per ZCTA
uns = (pd.read_excel(UNS_FILE)
       .query("State in @DC_STATES")
       .drop_duplicates(subset='ZIP Code Tabulation Area (ZCTA) Map')
       .rename(columns={'ZIP Code Tabulation Area (ZCTA) Map': 'ZCTA'}))
uns['ZCTA'] = uns['ZCTA'].astype(str).str.zfill(5)
print(f"UNS loaded: {len(uns):,} ZCTAs (DC:{(uns['State']=='DC').sum()} MD:{(uns['State']=='MD').sum()} VA:{(uns['State']=='VA').sum()})")

# load GCN, drop summary row
gcn = pd.read_csv(GCN_FILE)
gcn = gcn[gcn['ZCTA'] != 'Summary'].copy()
gcn['ZCTA'] = gcn['ZCTA'].astype(str).str.zfill(5)
print(f"GCN loaded: {len(gcn):,} ZCTAs")

# right join — keep all GCN rows, bring in UNS fields where ZCTA matches
# 58 UNS-only ZCTAs are dropped (no health center presence in GCN)
df = uns.merge(gcn, on='ZCTA', how='right', suffixes=('_uns', '_gcn'))
print(f"Matched: {df['ZCTA UNS'].notna().sum():,} | GCN only: {df['ZCTA UNS'].isna().sum():,} | UNS only excluded: 58")

# UNS stores some fields as proportions (0-1); GCN stores as percentages (0-100)
# multiply UNS proportion fields by 100 so scales match before correlating
for _, uns_col, _, scale_fix in FIELDS:
    if scale_fix:
        col = uns_col + '_uns' if uns_col + '_uns' in df.columns else uns_col
        if col in df.columns:
            df[col] = df[col] * 100

# pearson and spearman correlation for each overlapping field pair
print("\nCorrelation results:")
corr_rows = []
for concept, uns_col, gcn_col, _ in FIELDS:
    u = uns_col + '_uns' if uns_col + '_uns' in df.columns else uns_col
    g = gcn_col + '_gcn' if gcn_col + '_gcn' in df.columns else gcn_col

    if u not in df.columns or g not in df.columns:
        print(f"  skipping {concept} — column not found")
        continue

    pair = df[[u, g]].dropna()
    if len(pair) < 30:
        print(f"  skipping {concept} — only {len(pair)} valid pairs")
        continue

    pr, pp = stats.pearsonr(pair[u], pair[g])
    sr, sp = stats.spearmanr(pair[u], pair[g])
    agreement = 'Strong' if abs(pr) >= 0.9 else 'Moderate' if abs(pr) >= 0.7 else 'Weak'

    corr_rows.append({
        'Concept':    concept,
        'N':          len(pair),
        'Pearson r':  round(pr, 4),
        'Pearson p':  round(pp, 6),
        'Spearman r': round(sr, 4),
        'Spearman p': round(sp, 6),
        'Agreement':  agreement,
    })
    print(f"  {concept:<25} Pearson={pr:.3f}  Spearman={sr:.3f}  [{agreement}]")

corr_df = pd.DataFrame(corr_rows).sort_values('Pearson r', ascending=False)

# load shapefile, keep DC area ZCTAs only, reproject to Albers Equal Area
print("\nBuilding spatial weights...")
gdf = gpd.read_file(SHAPEFILE)
shape_zcta = next((c for c in gdf.columns if c in ('ZCTA5CE20','GEOID20','ZCTA5','ZCTA')), gdf.columns[0])
gdf = gdf.rename(columns={shape_zcta: 'ZCTA'})
gdf['ZCTA'] = gdf['ZCTA'].astype(str).str.zfill(5)
gdf = gdf[gdf['ZCTA'].isin(gcn['ZCTA'])].copy()
gdf = gdf.to_crs('ESRI:102003')
gdf = gdf.merge(df, on='ZCTA', how='left')

# queen contiguity — ZCTAs sharing any border or corner are considered neighbors
w = Queen.from_dataframe(gdf, silence_warnings=True)
w.transform = 'r'
print(f"Done — {w.n:,} ZCTAs, avg {w.mean_neighbors:.1f} neighbors")

# global moran's I for each field in both tools
print("\nMoran's I results:")
moran_rows = []
for concept, uns_col, gcn_col, _ in FIELDS:
    u = uns_col + '_uns' if uns_col + '_uns' in gdf.columns else uns_col
    g = gcn_col + '_gcn' if gcn_col + '_gcn' in gdf.columns else gcn_col

    for tool, col in [('SANAM', u), ('GCN', g)]:
        if col not in gdf.columns:
            continue
        valid = gdf[col].notna()
        if valid.sum() < 30:
            continue

        vals  = gdf.loc[valid, col].values
        w_sub = libpysal.weights.w_subset(w, gdf.index[valid].tolist())
        w_sub.transform = 'r'
        mi    = Moran(vals, w_sub, permutations=999)
        pattern = ('Clustered' if mi.I > mi.EI and mi.p_sim < 0.05
                   else 'Dispersed' if mi.I < mi.EI and mi.p_sim < 0.05
                   else 'Random')

        moran_rows.append({
            'Concept':   concept,
            'Tool':      tool,
            "Moran's I": round(mi.I, 4),
            'p-value':   round(mi.p_sim, 4),
            'Pattern':   pattern,
        })
        print(f"  {concept:<25} ({tool:<6}) I={mi.I:.4f}  p={mi.p_sim:.4f}  [{pattern}]")

moran_df = pd.DataFrame(moran_rows)

moran_wide = moran_df.pivot(index='Concept', columns='Tool',
                             values=["Moran's I", 'p-value', 'Pattern']).reset_index()
moran_wide.columns = [' '.join(c).strip() for c in moran_wide.columns]
sanam_pat = moran_df[moran_df['Tool']=='SANAM'].set_index('Concept')['Pattern']
gcn_pat   = moran_df[moran_df['Tool']=='GCN'].set_index('Concept')['Pattern']
moran_wide['Patterns Match'] = moran_wide['Concept'].map(
    lambda c: 'Yes' if sanam_pat.get(c) == gcn_pat.get(c) else 'No')

# side-by-side choropleth maps for each field
print("\nGenerating maps...")
for concept, uns_col, gcn_col, _ in FIELDS:
    u = uns_col + '_uns' if uns_col + '_uns' in gdf.columns else uns_col
    g = gcn_col + '_gcn' if gcn_col + '_gcn' in gdf.columns else gcn_col

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, col, label in zip(axes, [u, g], ['SANAM', 'GCN']):
        if col in gdf.columns:
            gdf.plot(column=col, ax=ax, cmap='RdYlGn_r', legend=True,
                     missing_kwds={'color': '#DDDDDD', 'label': 'No data'},
                     legend_kwds={'shrink': 0.6})
        ax.set_title(f'{concept} — {label}', fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.suptitle(f'DC Area (DC/MD/VA): {concept}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    safe = concept.replace(' ', '_').replace('/', '-')
    plt.savefig(f"outputs/maps_dc/{safe}.png", dpi=150, bbox_inches='tight')
    plt.close()

# save all results to excel
with pd.ExcelWriter("outputs/spatial_overlap_dc_results.xlsx", engine='openpyxl') as writer:
    corr_df.to_excel(writer,    sheet_name='Correlation',  index=False)
    moran_df.to_excel(writer,   sheet_name='Morans I',     index=False)
    moran_wide.to_excel(writer, sheet_name='GCN vs SANAM', index=False)

print("Done. Results saved to outputs/spatial_overlap_dc_results.xlsx")