"""Presence z-scores (spreads below good parts) per component on the missing / bent photos, from the cache.
Run from defect-inspection/."""
import pickle
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
HERE = Path(__file__).resolve().parent
from main import load_config                     # noqa: E402
from src.data import load_json                   # noqa: E402

cfg = load_config(str(PROJ / "config.yaml"))
items = load_json(f"{cfg['models_dir']}/splits.json")["test"]
t = np.load(PROJ / "models" / "visa_pcb3" / "template.npz")
names, mu, sd = list(t["presence_names"]), t["presence_mu"], t["presence_sd"]
short = [n.replace("potentiometer", "pot").replace("photodiode", "pdiode").replace("_bottom", "_b")
         .replace("_top", "_t") for n in names]

z_by = {}
for i, it in enumerate(items):
    with open(HERE / "cache" / f"{i:03d}.pkl", "rb") as f:
        pres = pickle.load(f)["prep"]["presence"]
    z_by.setdefault(it["folder"], []).append((Path(it["path"]).stem, (mu - pres) / sd))

print("max z on GOOD test photos per component (k=6 flags, strong_z=10 = gone/bent):")
g = np.array([z for _, z in z_by["good"]])
print("   " + "  ".join(f"{s:>7}" for s in short))
print("   " + "  ".join(f"{v:7.1f}" for v in g.max(0)))
print("   99th pct:  " + "  ".join(f"{v:5.1f}" for v in np.percentile(g, 99, axis=0)))
for folder in ("missing", "bent", "combined"):
    print(f"\n== {folder}: z per component (* = > 6, ** = >= 10)")
    print(f"{'img':>5} " + " ".join(f"{s:>7}" for s in short))
    for stem, z in z_by[folder]:
        cells = [f"{v:5.1f}{'**' if v >= 10 else ('* ' if v > 6 else '  ')}" for v in z]
        print(f"{stem:>5} " + " ".join(cells))
