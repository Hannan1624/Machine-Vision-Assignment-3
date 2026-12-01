"""presence.name_blobs_on_parts off vs on, current config (bank 100, PatchCore 2.7), plain 5-fold x 2 CV with
TRAIN and TEST scores. No settings are chosen here (only the on/off switch is compared).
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
base_pres = dict(insp.cfg["presence"])
for on in (False, True):
    insp.cfg = dict(insp.cfg, presence=dict(base_pres, name_blobs_on_parts=on))
    rows = []
    for i, it in enumerate(items):
        _, _, blobs, missing, checks = insp.detect(cache[i]["prep"])
        rows.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=cache[i]["gt"],
                         align=cache[i]["prep"]["align"], ms=0.0))
    te_b, tr_b = Scoreboard(cfg), Scoreboard(cfg)
    for f in folds:
        te = set(f["test"])
        tr = [i for i in range(len(items)) if i not in te]
        model, _, _ = fit_classifier(rows, tr, insp.cfg, insp.features)
        for i in f["test"]:
            te_b.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
        for i in tr:
            tr_b.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
    mt, mr = te_b.metrics(""), tr_b.metrics("")
    pt, vf = mt["per_type"], mt["verdicts_by_folder"]
    print(f"name_blobs_on_parts={on!s:5}  PASS/FAIL tr {mr['verdicts']['accuracy']:.3f} te {mt['verdicts']['accuracy']:.3f} | "
          f"naming tr {mr['scores']['naming_accuracy']:.3f} te {mt['scores']['naming_accuracy']:.3f} | "
          f"good rej {mt['verdicts']['false_reject_rate']:.3f} | precision {mt['scores']['precision']:.3f} | "
          f"named right: melt {pt['melt']['right_name']}/{pt['melt']['caught']} missing {pt['missing']['right_name']}/{pt['missing']['caught']} "
          f"bent {pt['bent']['right_name']}/{pt['bent']['caught']} scratch {pt['scratch']['right_name']}/{pt['scratch']['caught']} | "
          f"FAIL {dict((k, vf[k]['FAIL']) for k in vf)}", flush=True)
