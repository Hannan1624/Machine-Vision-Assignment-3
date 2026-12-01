"""Tune the step-9 classifier (defect-or-noise gate + which-defect namer) for PCB3 with NESTED CV.

Detection (steps 1-8) is fixed at the current config.yaml, so it runs once per photo from the cache. For each
candidate classifier setting: plain 5-fold x 2 CV (TRAIN and TEST scores, to see the naming gap), then nested
selection: in every outer fold the setting is chosen on that fold's 4 training folds only (inner CV score =
PASS/FAIL accuracy + naming accuracy), and scored once on the outer test fold.

Run from defect-inspection/:  python exp_classifier.py
"""
import copy
import itertools
import pickle
import sys
import time
from collections import Counter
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
GRID = {"gate_C": [1.0, 0.3, 3.0],
        "namer_C": [10.0, 0.3, 1.0, 3.0],
        "namer_features": ["shape+strength+location", "shape", "shape+strength"]}   # first = current


def main():
    cfg = load_config(str(PROJ / "config.yaml"))
    base = Inspector(cfg, "visa_pcb3")
    sp = load_json(f"{cfg['models_dir']}/splits.json")
    items, folds = sp["test"], sp["folds"]
    keep = [OLD17.index(n) for n, _ in base.components]
    rows = []
    t0 = time.perf_counter()
    for n, it in enumerate(items):
        with open(HERE / "cache" / f"{n:03d}.pkl", "rb") as f:
            c = pickle.load(f)
        c["prep"]["presence"] = c["prep"]["presence"][keep]
        _, _, blobs, missing, checks = base.detect(c["prep"])
        rows.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=c["gt"],
                         align=c["prep"]["align"], ms=0.0))
    print(f"detection (current settings) on 200 photos: {time.perf_counter() - t0:.0f} s", flush=True)

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]

    def inspector_for(c):
        insp = copy.copy(base)
        insp.cfg = dict(base.cfg)
        cl = dict(base.cfg["classifier"])
        cl["C"] = c["gate_C"]
        cl["namer"] = dict(cl["namer"], C=c["namer_C"], features=c["namer_features"])
        insp.cfg["classifier"] = cl
        return insp

    def score(insp, train, test, split="x"):
        model, _, _ = fit_classifier(rows, train, insp.cfg, insp.features)
        b = Scoreboard(cfg)
        for i in test:
            b.add(items[i], result(insp, rows[i], model), insp, split)
        m = b.metrics("")
        return m

    idx = list(range(len(items)))
    plain = []
    for c in combos:
        insp = inspector_for(c)
        te_b, tr_b = Scoreboard(cfg), Scoreboard(cfg)
        for f in folds:
            te = set(f["test"])
            tr = [i for i in idx if i not in te]
            model, _, _ = fit_classifier(rows, tr, insp.cfg, insp.features)
            for i in f["test"]:
                te_b.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
            for i in tr:
                tr_b.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
        mt, mr = te_b.metrics(""), tr_b.metrics("")
        r = {"c": c, "test_acc": mt["verdicts"]["accuracy"], "test_name": mt["scores"]["naming_accuracy"],
             "train_name": mr["scores"]["naming_accuracy"], "train_acc": mr["verdicts"]["accuracy"],
             "test_prec": mt["scores"]["precision"], "good_rej": mt["verdicts"]["false_reject_rate"],
             "test_fn": mt["scores"]["found_and_named"]}
        plain.append(r)
        print(f"  {str(c):82} PASS/FAIL tr {r['train_acc']:.3f} te {r['test_acc']:.3f} | naming tr {r['train_name']:.3f} "
              f"te {r['test_name']:.3f} | prec {r['test_prec']:.3f} | good rej {r['good_rej']:.3f}", flush=True)
    print(f"plain CV done: {time.perf_counter() - t0:.0f} s", flush=True)

    # nested selection
    board, chosen = Scoreboard(cfg), []
    for f in folds:
        same = [g for g in folds if g["rep"] == f["rep"] and g["fold"] != f["fold"]]
        inner = [i for g in same for i in g["test"]]
        best, best_s = 0, -1.0
        for ci, c in enumerate(combos):
            insp = inspector_for(c)
            b = Scoreboard(cfg)
            for g in same:
                gt_ = set(g["test"])
                model, _, _ = fit_classifier(rows, [i for i in inner if i not in gt_], insp.cfg, insp.features)
                for i in g["test"]:
                    b.add(items[i], result(insp, rows[i], model), insp, "inner")
            m = b.metrics("")
            s = m["verdicts"]["accuracy"] + (m["scores"]["naming_accuracy"] or 0.0)
            if s > best_s + 1e-12:
                best, best_s = ci, s
        chosen.append(best)
        insp = inspector_for(combos[best])
        model, _, _ = fit_classifier(rows, inner, insp.cfg, insp.features)
        for i in f["test"]:
            board.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
        print(f"  outer rep{f['rep']} fold{f['fold']}: chose {combos[best]}", flush=True)
    m = board.metrics("nested")
    print(f"\nNESTED: PASS/FAIL {m['verdicts']['accuracy']:.3f} | naming {m['scores']['naming_accuracy']:.3f} | "
          f"precision {m['scores']['precision']:.3f} | good rej {m['verdicts']['false_reject_rate']:.3f} | "
          f"found+named {m['scores']['found_and_named']:.3f}")
    for ci, k in Counter(chosen).most_common():
        r = plain[ci]
        print(f"   {k:2d}x {combos[ci]}  plain: acc {r['test_acc']:.3f} naming tr {r['train_name']:.3f} te {r['test_name']:.3f}")
    with open(HERE / "exp_classifier_results.pkl", "wb") as fh:
        pickle.dump({"combos": combos, "plain": plain, "chosen": chosen, "nested": m}, fh)


if __name__ == "__main__":
    main()
