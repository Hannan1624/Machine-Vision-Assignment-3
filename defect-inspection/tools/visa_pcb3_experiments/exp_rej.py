"""Hysteresis for melt / combined: classical hysteresis_low x PatchCore low threshold, current config otherwise.
Plain 5-fold x 2 CV (TRAIN + TEST). Run from defect-inspection/."""
import itertools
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
HYST = [1.0]
PCLOW = [None, 2.45, 2.2]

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
print(f"base params: {insp.params}  name_blobs_on_parts={insp.cfg['presence'].get('name_blobs_on_parts')}", flush=True)
base_pres = dict(insp.cfg['presence'])
for (h, pl), rej in itertools.product(itertools.product(HYST, PCLOW), [False, True]):
    insp.cfg = dict(insp.cfg, presence=dict(base_pres, reject_on_part=rej))
    params = dict(insp.params, hysteresis_low=h, pc_low=pl)
    rows = []
    for i, it in enumerate(items):
        _, _, blobs, missing, checks = insp.detect(cache[i]["prep"], params)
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
    print(f"pc_low {str(pl):5} reject_on_part {rej!s:5} | PASS/FAIL {mt['verdicts']['accuracy']:.3f} good rej {mt['verdicts']['false_reject_rate']:.3f} "
          f"| melt {pt['melt']['detection_rate']:.3f} combined {pt['combined']['detection_rate']:.3f} "
          f"scratch {pt['scratch']['detection_rate']:.3f} missing {pt['missing']['detection_rate']:.3f} bent {pt['bent']['detection_rate']:.3f} "
          f"| naming tr {mr['scores']['naming_accuracy']:.3f} te {mt['scores']['naming_accuracy']:.3f} prec {mt['scores']['precision']:.3f} "
          f"| FAIL {dict((k, vf[k]['FAIL']) for k in vf)}", flush=True)

