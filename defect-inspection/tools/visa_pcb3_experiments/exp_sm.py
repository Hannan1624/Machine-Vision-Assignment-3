"""Scratch / missing detection vs false rejects for a few settings (plain 5-fold x 2 CV from the cache).
Run from defect-inspection/."""
import pickle
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
HERE = Path(__file__).resolve().parent
from main import load_config                                   # noqa: E402
from src.crossval import fit_classifier, result                # noqa: E402
from src.data import load_json                                 # noqa: E402
from src.evaluate import Scoreboard                            # noqa: E402
from src.pipeline import Inspector                             # noqa: E402

OLD17 = ["pin_1", "pin_2", "pin_3", "header", "led_top", "led_bottom", "r102_top", "r102_bottom", "lm393",
         "potentiometer", "r101", "r103_a", "r103_b", "cap_1", "cap_2", "ir_led", "photodiode"]
SETTINGS = [
    ("current", {}),
    ("parts checklist k 5", {"presence_k": 5}),
    ("parts checklist k 4", {"presence_k": 4}),
    ("pc 2.45", {"pc_threshold": 2.45}),
    ("pc 2.45, area 40", {"pc_threshold": 2.45, "min_area_px": 40}),
    ("k 4, pc 2.2, area 40", {"pc_threshold": 2.2, "min_area_px": 40, "k_sigma": 4}),
]

cfg = load_config(str(PROJ / "config.yaml"))
insp = Inspector(cfg, "visa_pcb3")
sp = load_json(f"{cfg['models_dir']}/splits.json")
items, folds = sp["test"], sp["folds"]
keep = [OLD17.index(n) for n, _ in insp.components]
cache = []
for n in range(len(items)):
    with open(HERE / "cache" / f"{n:03d}.pkl", "rb") as f:
        c = pickle.load(f)
    c["prep"]["presence"] = c["prep"]["presence"][keep]
    cache.append(c)

for name, over in SETTINGS:
    params = dict(insp.params, **over)
    # strong_z must follow k for the "flag = missing" rule (config: strong_z 6 = k 6)
    if "presence_k" in over:
        insp.cfg = dict(insp.cfg, presence=dict(insp.cfg["presence"], strong_z=over["presence_k"]))
    rows = []
    for i, it in enumerate(items):
        _, _, blobs, missing, checks = insp.detect(cache[i]["prep"], params)
        rows.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=cache[i]["gt"],
                         align=cache[i]["prep"]["align"], ms=0.0))
    if "presence_k" in over:
        insp.cfg = dict(insp.cfg, presence=dict(insp.cfg["presence"], strong_z=6))
    board = Scoreboard(cfg)
    for f in folds:
        te = set(f["test"])
        model, _, _ = fit_classifier(rows, [i for i in range(len(items)) if i not in te], insp.cfg, insp.features)
        for i in f["test"]:
            board.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
    m = board.metrics(name)
    pt, v, vf = m["per_type"], m["verdicts"], m["verdicts_by_folder"]
    print(f"{name:24} scratch {pt['scratch']['detection_rate']*100:5.1f}% ({vf['scratch']['FAIL']}/{vf['scratch']['images']} boards)  "
          f"missing {pt['missing']['detection_rate']*100:5.1f}% ({vf['missing']['FAIL']}/{vf['missing']['images']} boards)  "
          f"PASS/FAIL {v['accuracy']*100:5.1f}%  good wrongly failed {v['false_reject_rate']*100:4.1f}%", flush=True)
