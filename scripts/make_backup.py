"""Dated backup of the project into D:\\Major Project\\backups\\ (two zip files):

  AI_Traffic_Intelligence_backup_<date>.zip              everything needed to read, check and re-run the project:
                                                          code, processed data, trained models, results (without the
                                                          prediction files), reports, docs, slides source, archive
  AI_Traffic_Intelligence_predictions_<date>.zip         results/predictions/ (stored, not recompressed: the .npz
                                                          files are already compressed); every reported number is
                                                          computed from these files

Left out because they can be re-created or downloaded again (listed in BACKUP_MANIFEST.txt inside the main zip):
.venv, node_modules, __pycache__, .pytest_cache, datasets/raw/us_accidents (3 GB Kaggle CSV),
datasets/processed/api_cache (rebuilt on the API's first start).
Each zip is re-read and CRC-checked after writing. Usage: python scripts/make_backup.py
"""
from __future__ import annotations

import datetime as dt
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT.parent / "backups"
SKIP_DIRS = {".venv", "node_modules", "__pycache__", ".pytest_cache"}
SKIP_PATHS = [Path("datasets/raw/us_accidents"), Path("datasets/processed/api_cache")]
PRED = Path("results/predictions")

MANIFEST = """AI_Traffic_Intelligence backup, {date}
Main zip: {n_main} files, {mb_main:.0f} MB before compression. Predictions zip: {n_pred} files, {mb_pred:.0f} MB.

Not included (re-create or re-download):
- .venv: recreate as in HANDOVER.md section 3 (Anaconda Python, requirements-*.txt, torch cu126 wheel)
- node_modules (frontend/, docs/pdf_build/, docs/paper_build/): run `npm install` in each folder
- datasets/raw/us_accidents/US_Accidents_March23.csv (3 GB): Kaggle dataset sobhanmoosavi/us-accidents
  (CC BY-NC-SA 4.0); only needed to rebuild the processed incident files, which ARE included
- datasets/processed/api_cache: rebuilt automatically on the API's first start
- results/predictions: in the separate predictions zip; unzip it into the project root

Restore: unzip the main zip into D:\\Major Project\\, then the predictions zip into the same folder.
"""


def files(pred: bool) -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if not p.is_file() or SKIP_DIRS & set(rel.parts) or any(rel.is_relative_to(s) for s in SKIP_PATHS):
            continue
        if rel.is_relative_to(PRED) == pred:
            out.append(p)
    return sorted(out)


def write(zpath: Path, items: list[Path], method: int, extra: dict[str, str] | None = None) -> None:
    with zipfile.ZipFile(zpath, "w", method, compresslevel=6 if method == zipfile.ZIP_DEFLATED else None, allowZip64=True) as z:
        for p in items:
            z.write(p, "AI_Traffic_Intelligence/" + p.relative_to(ROOT).as_posix())
        for name, text in (extra or {}).items():
            z.writestr("AI_Traffic_Intelligence/" + name, text)
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        n = len(z.namelist())
    assert bad is None, f"{zpath.name}: CRC error in {bad}"
    print(f"{zpath}  {n} files  {zpath.stat().st_size / 1e9:.2f} GB  CRC ok")


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    date = dt.date.today().isoformat()
    main_files, pred_files = files(False), files(True)
    mb = lambda fs: sum(f.stat().st_size for f in fs) / 1e6
    man = MANIFEST.format(date=date, n_main=len(main_files) + 1, mb_main=mb(main_files), n_pred=len(pred_files), mb_pred=mb(pred_files))
    write(OUTDIR / f"AI_Traffic_Intelligence_backup_{date}.zip", main_files, zipfile.ZIP_DEFLATED, {"BACKUP_MANIFEST.txt": man})
    write(OUTDIR / f"AI_Traffic_Intelligence_predictions_{date}.zip", pred_files, zipfile.ZIP_STORED)


if __name__ == "__main__":
    main()
