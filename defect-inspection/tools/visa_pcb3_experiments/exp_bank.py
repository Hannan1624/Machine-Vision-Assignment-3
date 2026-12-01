"""PatchCore memory bank 100 vs 200 good boards on PCB3, compared fairly with the same nested CV.

Run from defect-inspection/:
    python exp_bank.py build  config_bank200.yaml              # golden template + PatchCore bank only
    python exp_bank.py cache  config_bank200.yaml cache200     # steps 1-5 for the 200 labelled photos
    python exp_bank.py nested config.yaml         cache        # bank 100 (existing cache)
    python exp_bank.py nested config_bank200.yaml cache200     # bank 200
The nested grid re-tunes the PatchCore threshold and PatchCore/threshold min area (the settings a bigger
bank shifts); k_sigma 5 and closing 11 stay fixed. Selection score = PASS/FAIL accuracy (inner 4-fold CV).
"""
import itertools
import pickle
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
HERE = Path(__file__).resolve().parent
from main import load_config                                   # noqa: E402
from src.crossval import fit_classifier, result                # noqa: E402
from src.data import load_bgr, load_json, load_mask            # noqa: E402
from src.evaluate import Scoreboard                            # noqa: E402
from src.pipeline import Inspector, build_template             # noqa: E402

CAT = "visa_pcb3"
KEEP = ("M", "align", "aligned", "valid", "diff", "pc_map", "presence")
OLD17 = ["pin_1", "pin_2", "pin_3", "header", "led_top", "led_bottom", "r102_top", "r102_bottom", "lm393",
         "potentiometer", "r101", "r103_a", "r103_b", "cap_1", "cap_2", "ir_led", "photodiode"]
GRID = {"pc_threshold": [2.7, 2.2, 2.35, 2.45, 2.55, 2.85, 3.0], "min_area_px": [80, 40]}


def build(cfg):
    build_template(cfg, CAT, print)


def cache(cfg, cdir):
    insp = Inspector(cfg, CAT)
    items = load_json(f"{cfg['models_dir']}/splits.json")["test"]
    cdir.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    for n, it in enumerate(items):
        p = cdir / f"{n:03d}.pkl"
        if p.exists():
            continue
        prep = insp.prepare(load_bgr(it["path"], cfg["image_size"]))
        gt = insp.aligner.warp_mask(load_mask(it["mask"], cfg["image_size"]), prep["M"])
        with open(p, "wb") as f:
            pickle.dump({"prep": {k: prep[k] for k in KEEP if k in prep}, "gt": gt}, f)
        if (n + 1) % 20 == 0:
            print(f"cached {n + 1}/{len(items)} ({time.perf_counter() - t0:.0f} s)", flush=True)


def nested(cfg, cdir):
    insp = Inspector(cfg, CAT)
    sp = load_json(f"{cfg['models_dir']}/splits.json")
    items, folds = sp["test"], sp["folds"]
    names = [n for n, _ in insp.components]
    preps, gts = [], []
    for n in range(len(items)):
        with open(cdir / f"{n:03d}.pkl", "rb") as f:
            c = pickle.load(f)
        p = dict(c["prep"])
        if len(p["presence"]) != len(names):                  # old 17-box cache -> current 11 boxes
            p["presence"] = p["presence"][[OLD17.index(x) for x in names]]
        preps.append(p)
        gts.append(c["gt"])
    truth_fail = [it["true_class"] != "good" for it in items]
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for c in combos:
        params = dict(insp.params, **c)
        r = []
        for i, it in enumerate(items):
            _, _, blobs, missing, checks = insp.detect(preps[i], params)
            r.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=gts[i],
                          align=preps[i]["align"], ms=0.0))
        rows.append(r)

    def acc(ci, train, test):
        model, _, _ = fit_classifier(rows[ci], train, insp.cfg, insp.features)
        return sum((result(insp, rows[ci][i], model)["verdict"] == "FAIL") == truth_fail[i] for i in test), len(test)

    idx = list(range(len(items)))
    print(f"== {cfg['models_dir']}  (bank_images={insp.cfg['patchcore']['bank_images']})", flush=True)
    for ci, c in enumerate(combos):                         # plain CV, full metrics, for the table
        b = Scoreboard(cfg)
        for f in folds:
            te = set(f["test"])
            model, _, _ = fit_classifier(rows[ci], [i for i in idx if i not in te], insp.cfg, insp.features)
            for i in f["test"]:
                b.add(items[i], result(insp, rows[ci][i], model), insp, f"rep{f['rep']}")
        m = b.metrics("")
        pt = m["per_type"]
        print(f"   plain {str(c):42} PASS/FAIL {m['verdicts']['accuracy']:.3f}  good rej {m['verdicts']['false_reject_rate']:.3f}  "
              f"melt {pt['melt']['detection_rate']:.3f}  combined {pt['combined']['detection_rate']:.3f}  "
              f"missing {pt['missing']['detection_rate']:.3f}  naming {m['scores']['naming_accuracy']:.3f}", flush=True)
    board, chosen = Scoreboard(cfg), []
    for f in folds:
        same = [g for g in folds if g["rep"] == f["rep"] and g["fold"] != f["fold"]]
        inner = [i for g in same for i in g["test"]]
        best, best_s = 0, -1.0
        for ci in range(len(combos)):
            s = n = 0
            for g in same:
                gs = set(g["test"])
                a, k = acc(ci, [i for i in inner if i not in gs], g["test"])
                s, n = s + a, n + k
            if s / n > best_s + 1e-12:
                best, best_s = ci, s / n
        chosen.append(combos[best])
        model, _, _ = fit_classifier(rows[best], inner, insp.cfg, insp.features)
        for i in f["test"]:
            board.add(items[i], result(insp, rows[best][i], model), insp, f"rep{f['rep']}")
    m = board.metrics("nested")
    pt, vf = m["per_type"], m["verdicts_by_folder"]
    print(f"   NESTED  PASS/FAIL {m['verdicts']['accuracy']:.3f}  good rej {m['verdicts']['false_reject_rate']:.3f}  "
          f"melt {pt['melt']['detection_rate']:.3f}  combined {pt['combined']['detection_rate']:.3f}  "
          f"naming {m['scores']['naming_accuracy']:.3f}  FAIL {dict((k, vf[k]['FAIL']) for k in vf)}")
    print(f"   chosen per fold: {chosen}", flush=True)


if __name__ == "__main__":
    mode, cfgp = sys.argv[1], sys.argv[2]
    cfg = load_config(str(PROJ / cfgp))
    {"build": lambda: build(cfg), "cache": lambda: cache(cfg, HERE / sys.argv[3]),
     "nested": lambda: nested(cfg, HERE / sys.argv[3])}[mode]()
