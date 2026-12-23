"""Build kaggle/wx_package.zip for the E6 weather-ablation runs (kaggle_run.py mode wx): source code, the runner,
experiments/E6_weather.yaml, processed PeMS-BAY and the processed weather tensor + scaler. No trained models.
Paths use forward slashes. Usage: python kaggle/make_package_wx.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "kaggle" / "wx_package.zip"
W = ROOT / "datasets" / "processed" / "weather"

files = [p for p in (ROOT / "src").rglob("*.py")]
files += [ROOT / "kaggle" / "kaggle_run.py", ROOT / "experiments" / "E6_weather.yaml"]
files += [p for p in (ROOT / "datasets" / "processed" / "pems_bay").iterdir() if p.is_file()]
files += [W / "weather_5min.npy", W / "weather_scaler.json", W / "weather_summary.json"]
assert all(f.exists() for f in files)

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, "AI_Traffic_Intelligence/" + f.relative_to(ROOT).as_posix())
print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
