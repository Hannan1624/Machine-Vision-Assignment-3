"""Which missing-part boards flip from FAIL to PASS when PatchCore hysteresis (pc_low 2.2) is on, and why.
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
from src.pipeline import Inspector                             # noqa: E402

OLD17 = ["pin_1", "pin_2", "pin_3", "header", "led_top", "led_bottom", "r102_top", "r102_bottom", "lm393",
         "potentiometer", "r101", "r103_a", "r103_b", "cap_1", "cap_2", "ir_led", "photodiode"]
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


def run(pl):
    params = dict(insp.params, pc_low=pl)
    rows = []
    for i, it in enumerate(items):
        _, _, blobs, missing, checks = insp.detect(cache[i]["prep"], params)
        rows.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=cache[i]["gt"],
                         align=cache[i]["prep"]["align"], ms=0.0))
    out = {}
    for f in [g for g in folds if g["rep"] == 0]:
        te = set(f["test"])
        model, _, _ = fit_classifier(rows, [i for i in range(len(items)) if i not in te], insp.cfg, insp.features)
        for i in f["test"]:
            out[i] = (result(insp, rows[i], model), rows[i])
    return out


a, b = run(None), run(2.2)
for i, it in enumerate(items):
    if it["folder"] != "missing" or a[i][0]["verdict"] == b[i][0]["verdict"]:
        continue
    print(f"\n### {Path(it['path']).name}: off={a[i][0]['verdict']}  pc_low 2.2={b[i][0]['verdict']}")
    for tag, (res, row) in (("OFF", a[i]), ("ON ", b[i])):
        fl = [(c["name"], round(c["z"], 1), c["label"], c.get("on_part", False)) for c in row["checks"] if c["missing"]]
        print(f"  {tag} flagged parts: {fl}")
        print(f"  {tag} missing boxes: {[(m.get('component'), m['name']) for m in row['missing']]}")
        for d in res["candidates"]:
            print(f"  {tag}   blob {d['name']:8} len {d['length_mm']:5.2f} w {d['width_mm']:4.2f} sure {d.get('sure', False)!s:5} "
                  f"on_part {d.get('on_flagged_part', False)!s:5} result {d.get('result', '-')}  bbox {d['bbox']}")
