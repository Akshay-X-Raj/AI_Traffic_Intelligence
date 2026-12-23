"""Generate and execute dataset_exploration.ipynb (figures also saved to ./figures for the report).
Usage (from the project root): python notebooks/dataset_exploration/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("# Dataset exploration\nReads only files produced by `scripts/`; nothing here modifies data. "
   "Figures are written to `figures/` and reused in the dataset report.")
code("""import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path.cwd().resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
P = ROOT / 'datasets' / 'processed'; FIG = Path.cwd() / 'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 120, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
J = lambda p: json.loads(Path(p).read_text())""")
md("## 1. Traffic datasets")
code("""for n in ['metr_la', 'pems_bay']:
    s = J(P / n / 'preprocess_summary.json')
    print(n, s['T'], 'steps x', s['N'], 'sensors |', s['start'][:16], '->', s['end'][:16],
          '| missing %.3f%% | gaps', s['missing_zero_pct'], s['gaps'])""")
code("""fig, axes = plt.subplots(2, 1, figsize=(9, 4.6))
for ax, n, title in zip(axes, ['metr_la', 'pems_bay'], ['METR-LA (2012)', 'PeMS-BAY (2017)']):
    sp = np.load(P / n / 'speed.npy'); m = np.load(P / n / 'mask.npy'); ts = pd.DatetimeIndex(np.load(P / n / 'timestamps.npy'))
    daily = pd.Series(np.nanmean(np.where(m, sp, np.nan), 1), index=ts).resample('D').mean()
    miss = pd.Series((~m).mean(1) * 100, index=ts).resample('D').mean()
    ax.plot(daily.index, daily.values, color='#1d4f91', lw=1.2, label='daily mean observed speed (mph)')
    ax2 = ax.twinx(); ax2.fill_between(miss.index, miss.values, color='#d9822b', alpha=.35, lw=0, label='missing %')
    ax2.set_ylabel('missing %'); ax.set_ylabel('mph'); ax.set_title(title, loc='left', fontsize=9)
    sp_ = J(P / n / 'split.json')
    for k, c in [('val', '#999'), ('test', '#333')]:
        ax.axvline(pd.Timestamp(sp_[k]['input_start']), color=c, ls='--', lw=.8)
fig.tight_layout(); fig.savefig(FIG / 'traffic_overview.png', dpi=160); plt.show()""")
md("Dashed lines mark the start of the validation and test splits (chronological 70/10/20).")
md("## 2. US Accidents")
code("""prof = J(P / 'incidents_bay_2017' / 'accidents_profile.json')
print({k: prof[k] for k in ['rows', 'columns', 'start_time_range', 'duplicate_ids', 'duplicate_rows_excluding_id', 'description_missing']})
print('funnel', prof['funnel'])
sev = pd.DataFrame({'All US': prof['severity_all'], 'California': prof['severity_ca'], 'Bay 2017': prof['bay']['severity']}).fillna(0)
(sev / sev.sum() * 100).round(2)""")
code("""ax = (sev / sev.sum() * 100).T.plot.bar(stacked=True, figsize=(6, 3), color=['#9ecae1', '#1d4f91', '#d9822b', '#a50f15'], rot=0)
ax.set_ylabel('% of records'); ax.legend(title='Severity', bbox_to_anchor=(1, 1)); ax.set_title('Severity (traffic impact) distribution', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig(FIG / 'severity_distribution.png', dpi=160); plt.show()""")
md("## 3. Geography: sensors, freeway graph and incidents")
code("""import shapely.wkt
s = pd.read_parquet(P / 'pems_bay' / 'sensors.parquet'); e = pd.read_parquet(P / 'graph' / 'edges.parquet')
bay = pd.read_parquet(P / 'incidents_bay_2017' / 'incidents_bay_2017.parquet')
rep = pd.read_csv(P / 'incidents_bay_2017' / 'incident_mapping_report.csv', low_memory=False)
mapped = set(rep.loc[rep.status == 'mapped', 'ID'])
fig, ax = plt.subplots(figsize=(7.5, 6.2))
for g in e.geometry_wkt:
    x, y = shapely.wkt.loads(g).xy; ax.plot(x, y, color='#c9ced6', lw=.6, zorder=1)
lat, lon = bay.Start_Lat.astype(float), bay.Start_Lng.astype(float); ism = bay.ID.isin(mapped)
ax.scatter(lon[~ism], lat[~ism], s=3, color='#bbbbbb', label='incident, not mapped', zorder=2)
ax.scatter(lon[ism], lat[ism], s=3, color='#d9822b', label='incident, mapped', zorder=3)
ax.scatter(s.longitude, s.latitude, s=9, color='#1d4f91', marker='s', label='PeMS-BAY sensor', zorder=4)
ax.set_aspect(1 / np.cos(np.radians(37.34))); ax.legend(loc='lower left', fontsize=8, markerscale=2)
ax.set_title('PeMS-BAY sensors, OSM freeway graph and Jan-Jun 2017 incidents', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig(FIG / 'geography.png', dpi=160); plt.show()""")
code("""ms = J(P / 'incidents_bay_2017' / 'mapping_summary.json')
pd.DataFrame(ms['radius_sensitivity_unique_incidents']).T""")
code("""pd.Series(ms['rejection_reasons']).sort_values(ascending=False)""")
md("## 4. Does the incident timing line up with the speed data?")
code("""al = J(P / 'incidents_bay_2017' / 'alignment_profile.json')
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(al['offset_min'], al['direction_match_pairs'], color='#d9822b', lw=1.6, label='mapped sensors, direction match')
ax.plot(al['offset_min'], al['primary_pairs'], color='#1d4f91', lw=1.2, label='all mapped pairs')
ax.plot(al['offset_min'], al['placebo_random_times'], color='#888', lw=1.2, ls='--', label='placebo: same sensors, random times')
ax.axvline(0, color='k', lw=.6); ax.set_xlabel('minutes from incident Start_Time (5-min bin)')
ax.set_ylabel('speed minus time-of-week median (mph)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'alignment_profile.png', dpi=160); plt.show()""")
md("## 5. Weather")
code("""h = pd.read_parquet(P / 'weather' / 'hourly_cells.parquet')
fig, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
for c, g in h.groupby('cell_id'):
    axes[0].plot(g.time_local, g.temperature_2m, lw=.5); axes[1].plot(g.time_local, g.precipitation, lw=.5)
axes[0].set_ylabel('temperature (C)'); axes[1].set_ylabel('precipitation (mm/h)')
axes[0].set_title('Open-Meteo hourly series, 6 grid cells', loc='left', fontsize=9)
plt.tight_layout(); plt.savefig(FIG / 'weather.png', dpi=160); plt.show()
print(J(P / 'weather' / 'weather_summary.json')['steps_with_any_precipitation'], 'five-minute steps with precipitation > 0')""")
md("## 6. A model-ready window")
code("""from traffic_common import load_processed, load_window
z = load_processed('pems_bay'); t = int(z['anchors_test'][0])
X, Y, M = load_window(z, t)
print('X', X.shape, '(12 steps, 325 nodes, channels speed+time-of-day)  Y', Y.shape, ' 15-min target = Y[2], 30-min = Y[5]')""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "dataset_exploration.ipynb")
print("written", HERE / "dataset_exploration.ipynb")
