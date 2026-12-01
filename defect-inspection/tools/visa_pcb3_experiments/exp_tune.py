"""Tune PCB3 detection settings (steps 6-7) with NESTED cross-validation, from the steps 1-5 cache.

Outer loop = the project's 5-fold x 2 folds (models/splits.json). For each outer test fold, every candidate
setting is scored by an inner 4-fold CV on the other 4 folds of the same repeat only (PASS/FAIL accuracy);
the best one is then trained on those 4 folds and scored once on the outer test fold. The pooled outer
scores are an honest estimate of the WHOLE procedure (selection included).
Also prints the plain (non-nested) CV score of every candidate.

Run from defect-inspection/:  python exp_tune.py
"""
import itertools
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
HERE = Path(__file__).resolve().parent

from main import load_config                                   # noqa: E402
from src.crossval import fit_classifier, result                # noqa: E402
from src.data import load_json                                 # noqa: E402
from src.evaluate import Scoreboard                            # noqa: E402
from src.pipeline import Inspector                             # noqa: E402

# component order the cache was built with (17 boxes); config.yaml now uses a subset
OLD17 = ["pin_1", "pin_2", "pin_3", "header", "led_top", "led_bottom", "r102_top", "r102_bottom", "lm393",
         "potentiometer", "r101", "r103_a", "r103_b", "cap_1", "cap_2", "ir_led", "photodiode"]

GRID = {"k_sigma": [5, 4, 6, 8], "pc_threshold": [2.45, 2.2, 2.7, 3.0],
        "min_area_px": [40, 20, 80], "close_ksize": [5, 11]}          # first value = current setting


def main():
    cfg = load_config(str(PROJ / "config.yaml"))
    insp = Inspector(cfg, "visa_pcb3")
    sp = load_json(f"{cfg['models_dir']}/splits.json")
    items, folds = sp["test"], sp["folds"]
    keep = [OLD17.index(n) for n, _ in insp.components]
    preps, gts = [], []
    for n in range(len(items)):
        with open(HERE / "cache" / f"{n:03d}.pkl", "rb") as f:
            c = pickle.load(f)
        p = dict(c["prep"])
        p["presence"] = p["presence"][keep]
        preps.append(p)
        gts.append(c["gt"])
    truth_fail = [it["true_class"] != "good" for it in items]

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f"{len(combos)} candidate settings, {len(items)} photos", flush=True)
    t0 = time.perf_counter()
    rows = []                                   # rows[c][i]: detected blobs of photo i with setting c
    for c in combos:
        params = dict(insp.params, **c)
        r = []
        for i, it in enumerate(items):
            _, _, blobs, missing, checks = insp.detect(preps[i], params)
            r.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=gts[i],
                          align=preps[i]["align"], ms=0.0))
        rows.append(r)
    print(f"detection for all settings: {time.perf_counter() - t0:.0f} s", flush=True)

    def acc(ci, train, test):
        model, _, _ = fit_classifier(rows[ci], train, insp.cfg, insp.features)
        ok = [(result(insp, rows[ci][i], model)["verdict"] == "FAIL") == truth_fail[i] for i in test]
        return sum(ok), len(ok)

    idx = list(range(len(items)))
    # plain CV of every setting (for the table; NOT used for choosing)
    plain = []
    for ci in range(len(combos)):
        s = n = 0
        for f in folds:
            te = set(f["test"])
            a, b = acc(ci, [i for i in idx if i not in te], f["test"])
            s, n = s + a, n + b
        plain.append(s / n)
    print(f"plain CV for all settings: {time.perf_counter() - t0:.0f} s", flush=True)
    order = sorted(range(len(combos)), key=lambda c: -plain[c])
    print("\nplain CV PASS/FAIL accuracy, top 10 (and the current setting):")
    for c in order[:10] + ([0] if 0 not in order[:10] else []):
        print(f"   {plain[c]:.3f}  {combos[c]}{'   <- current' if c == 0 else ''}")

    # nested CV
    board = Scoreboard(cfg)
    chosen = []
    for f in folds:
        same_rep = [g for g in folds if g["rep"] == f["rep"] and g["fold"] != f["fold"]]
        inner_idx = [i for g in same_rep for i in g["test"]]
        best, best_s = 0, -1.0
        for ci in range(len(combos)):
            s = n = 0
            for g in same_rep:
                gt_ = set(g["test"])
                a, b = acc(ci, [i for i in inner_idx if i not in gt_], g["test"])
                s, n = s + a, n + b
            if s / n > best_s + 1e-12:              # ties keep the earlier candidate (current setting first)
                best, best_s = ci, s / n
        chosen.append(best)
        model, _, _ = fit_classifier(rows[best], inner_idx, insp.cfg, insp.features)
        for i in f["test"]:
            board.add(items[i], result(insp, rows[best][i], model), insp, f"rep{f['rep']}")
        print(f"  outer rep{f['rep']} fold{f['fold']}: chose {combos[best]} (inner acc {best_s:.3f})", flush=True)
    m = board.metrics("nested")
    v, s, vf = m["verdicts"], m["scores"], m["verdicts_by_folder"]
    bad = v["correct_reject"] / max(v["correct_reject"] + v["escaped"], 1)
    print("\nNESTED CV (honest estimate incl. setting selection):")
    print(f"   PASS/FAIL acc {v['accuracy']:.3f} | bad rejected {bad:.3f} | good wrongly rejected "
          f"{v['false_reject_rate']:.3f} | detection {s['detection_rate']:.3f} | precision {s['precision']:.3f} | "
          f"naming {s['naming_accuracy']:.3f}")
    print("   FAIL by folder:", {k: f"{vf[k]['FAIL']}/{vf[k]['images']}" for k in vf})
    cnt = Counter(chosen)
    print("\nhow often each setting was chosen:")
    for ci, k in cnt.most_common():
        print(f"   {k:2d}x  {combos[ci]}   plain CV {plain[ci]:.3f}")
    with open(HERE / "exp_tune_results.pkl", "wb") as fh:
        pickle.dump({"combos": combos, "plain": plain, "chosen": chosen, "nested": m}, fh)


if __name__ == "__main__":
    main()
