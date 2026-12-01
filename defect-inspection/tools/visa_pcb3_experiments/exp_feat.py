"""Fair 2x2: PatchCore bank (100 / 200 good boards) x step-9 gate features (shape / shape+strength).
For one bank (config + cache): plain CV of every (PatchCore threshold, gate features) pair and a nested CV that
re-chooses BOTH inside every fold (inner 4-fold CV, PASS/FAIL accuracy). min area 80, k 5, closing 11 fixed.

Run from defect-inspection/:   python exp_feat.py config.yaml cache       (bank 100)
                               python exp_feat.py config.yaml cache200    (bank 200; same config, other cache)
"""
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
PCS = [2.2, 2.35, 2.45, 2.55, 2.7, 2.85]
FEATS = ["shape+strength", "shape"]

cfg = load_config(str(PROJ / sys.argv[1]))
cdir = HERE / sys.argv[2]
insp = Inspector(cfg, "visa_pcb3")          # models/: tuned.json present -> params / namer as in the real run
sp = load_json(f"{cfg['models_dir']}/splits.json")
items, folds = sp["test"], sp["folds"]
names = [n for n, _ in insp.components]
preps, gts = [], []
for n in range(len(items)):
    with open(cdir / f"{n:03d}.pkl", "rb") as f:
        c = pickle.load(f)
    p = dict(c["prep"])
    if len(p["presence"]) != len(names):
        p["presence"] = p["presence"][[OLD17.index(x) for x in names]]
    preps.append(p)
    gts.append(c["gt"])
truth_fail = [it["true_class"] != "good" for it in items]

rows_by_pc = {}
for pc in PCS:
    params = dict(insp.params, pc_threshold=pc, min_area_px=80, close_ksize=11, k_sigma=5)
    r = []
    for i, it in enumerate(items):
        _, _, blobs, missing, checks = insp.detect(preps[i], params)
        r.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=gts[i],
                      align=preps[i]["align"], ms=0.0))
    rows_by_pc[pc] = r
combos = list(itertools.product(PCS, FEATS))


def run(pc, feat, train, test, board=None, split="x"):
    insp.features = feat
    rows = rows_by_pc[pc]
    model, _, _ = fit_classifier(rows, train, insp.cfg, feat)
    ok = 0
    for i in test:
        res = result(insp, rows[i], model)
        ok += (res["verdict"] == "FAIL") == truth_fail[i]
        if board is not None:
            board.add(items[i], res, insp, split)
    return ok, len(test)


idx = list(range(len(items)))
print(f"== cache {cdir.name}", flush=True)
for pc, feat in combos:
    b = Scoreboard(cfg)
    for f in folds:
        te = set(f["test"])
        run(pc, feat, [i for i in idx if i not in te], f["test"], b, f"rep{f['rep']}")
    m = b.metrics("")
    vf = m["verdicts_by_folder"]
    print(f"   plain pc {pc:<4} {feat:15} PASS/FAIL {m['verdicts']['accuracy']:.3f}  good rej {m['verdicts']['false_reject_rate']:.3f}  "
          f"naming {m['scores']['naming_accuracy']:.3f}  FAIL {dict((k, vf[k]['FAIL']) for k in vf)}", flush=True)
board, chosen = Scoreboard(cfg), []
for f in folds:
    same = [g for g in folds if g["rep"] == f["rep"] and g["fold"] != f["fold"]]
    inner = [i for g in same for i in g["test"]]
    best, best_s = None, -1.0
    for pc, feat in combos:
        s = n = 0
        for g in same:
            gs = set(g["test"])
            a, k = run(pc, feat, [i for i in inner if i not in gs], g["test"])
            s, n = s + a, n + k
        if s / n > best_s + 1e-12:
            best, best_s = (pc, feat), s / n
    chosen.append(best)
    run(best[0], best[1], inner, f["test"], board, f"rep{f['rep']}")
m = board.metrics("nested")
vf = m["verdicts_by_folder"]
print(f"   NESTED PASS/FAIL {m['verdicts']['accuracy']:.3f}  good rej {m['verdicts']['false_reject_rate']:.3f}  "
      f"naming {m['scores']['naming_accuracy']:.3f}  FAIL {dict((k, vf[k]['FAIL']) for k in vf)}")
print(f"   chosen: {chosen}", flush=True)
