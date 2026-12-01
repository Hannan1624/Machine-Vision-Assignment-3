"""Compare presence-check variants on PCB3 with the project's own cross-validation scoring.

Run from defect-inspection/:
    python exp_presence.py cache        # steps 1-5 once per labelled photo -> cache/ (slow, ~8 min)
    python exp_presence.py run          # every variant: steps 6-10 + 5-fold x 2 CV from the cache (fast)

Uses config.yaml as it is now (17 PCB3 components); variants switch components / rules on and off in memory.
"""
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"

from main import load_config                                   # noqa: E402
from src.crossval import fit_classifier, result                # noqa: E402
from src.data import load_bgr, load_json, load_mask            # noqa: E402
from src.evaluate import Scoreboard                            # noqa: E402
from src.pipeline import Inspector                             # noqa: E402

KEEP = ("M", "align", "aligned", "valid", "diff", "pc_map", "presence")
BENDABLE = ["pin_1", "pin_2", "pin_3", "ir_led", "photodiode"]


def setup():
    cfg = load_config(str(PROJ / "config.yaml"))
    insp = Inspector(cfg, "visa_pcb3")
    splits = load_json(f"{cfg['models_dir']}/splits.json")
    return cfg, insp, splits["test"], splits["folds"]


def build_cache():
    cfg, insp, items, _ = setup()
    CACHE.mkdir(exist_ok=True)
    size, t0 = cfg["image_size"], time.perf_counter()
    for n, it in enumerate(items):
        p = CACHE / f"{n:03d}.pkl"
        if p.exists():
            continue
        prep = insp.prepare(load_bgr(it["path"], size))
        gt = insp.aligner.warp_mask(load_mask(it["mask"], size), prep["M"])
        with open(p, "wb") as f:
            pickle.dump({"prep": {k: prep[k] for k in KEEP if k in prep}, "gt": gt}, f)
        if (n + 1) % 20 == 0:
            print(f"cached {n + 1}/{len(items)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    print("cache done", flush=True)


def run_variant(cfg, base_insp, items, folds, cached, v):
    insp = copy.copy(base_insp)
    insp.cfg = dict(base_insp.cfg)
    insp.cfg["presence"] = dict(base_insp.cfg["presence"], **v.get("presence", {}))
    insp.params = dict(base_insp.params, **v.get("params", {}))
    names = [n for n, _ in base_insp.components]
    keep = [i for i, n in enumerate(names) if n in v.get("components", names)]
    insp.components = [base_insp.components[i] for i in keep]
    if keep:
        insp.p_mu, insp.p_sd = base_insp.p_mu[keep], base_insp.p_sd[keep]
    rows = {}
    for i, it in enumerate(items):
        prep = dict(cached[i]["prep"])
        if "presence" in prep:
            prep["presence"] = prep["presence"][keep]
        _, _, blobs, missing, checks = insp.detect(prep)
        rows[i] = dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=cached[i]["gt"],
                       align=prep["align"], ms=0.0)
    board = Scoreboard(cfg)
    idx = list(range(len(items)))
    for f in folds:
        test = set(f["test"])
        model, _, _ = fit_classifier(rows, [i for i in idx if i not in test], insp.cfg, insp.features)
        for i in f["test"]:
            board.add(items[i], result(insp, rows[i], model), insp, f"rep{f['rep']}")
    m = board.metrics(v["name"])
    s, vd, pt, vf, sb = m["scores"], m["verdicts"], m["per_type"], m["verdicts_by_folder"], m["scoreboard"]
    bad = vd["correct_reject"] / max(vd["correct_reject"] + vd["escaped"], 1)
    return {
        "variant": v["name"], "detected": s["detection_rate"], "found+named": s["found_and_named"],
        "naming": s["naming_accuracy"], "precision": s["precision"], "verdict_acc": vd["accuracy"],
        "bad_rejected": bad, "good_wrong_rej": vd["false_reject_rate"], "false_alarms": sb["false_alarms"],
        "missing_FAIL": f"{vf['missing']['FAIL']}/{vf['missing']['images']}",
        "combined_FAIL": f"{vf['combined']['FAIL']}/{vf['combined']['images']}",
        "bent_named": f"{pt['bent']['right_name']}/{pt['bent']['real']}",
        "missing_named": f"{pt['missing']['right_name']}/{pt['missing']['real']}",
        "missing_caught": f"{pt['missing']['caught']}/{pt['missing']['real']}",
        "melt_named": f"{pt['melt']['right_name']}/{pt['melt']['real']}",
        "scratch_named": f"{pt['scratch']['right_name']}/{pt['scratch']['real']}",
        "fail_by_folder": {k: vf[k]["FAIL"] for k in vf},
    }


FIXED = ["header", "led_top", "led_bottom", "r102_top", "r102_bottom", "lm393", "potentiometer",
         "r101", "r103_a", "r103_b", "cap_1", "cap_2"]
NO_POT = [c for c in FIXED if c != "potentiometer"]
NOWEAK = {"bendable": [], "weak_sure": False}
VARIANTS2 = [
    {"name": "A  presence off (= v1)", "components": []},
    {"name": "G  fixed 12, no weak-sure", "components": FIXED, "presence": NOWEAK},
    {"name": "M  fixed 12, strong_z 6 (=k)", "components": FIXED, "presence": dict(NOWEAK, strong_z=6)},
    {"name": "N  fixed 12, strong_z 7", "components": FIXED, "presence": dict(NOWEAK, strong_z=7)},
    {"name": "O  fixed 12, strong_z 8", "components": FIXED, "presence": dict(NOWEAK, strong_z=8)},
    {"name": "P  fixed no pot, strong_z 6", "components": NO_POT, "presence": dict(NOWEAK, strong_z=6)},
    {"name": "Q  M + weak-sure", "components": FIXED, "presence": {"bendable": [], "strong_z": 6}},
]
VARIANTS = [
    {"name": "A  presence off (= v1)", "components": []},
    {"name": "B  17 boxes, base rule (= v2)"},
    {"name": "C  17 boxes, outside rule", "presence": {"bent_rule": "outside"}},
    {"name": "D  C + no weak-sure", "presence": {"bent_rule": "outside", "weak_sure": False}},
    {"name": "E  17 boxes, outside, min 80px", "presence": {"bent_rule": "outside", "bent_min_outside_px": 80}},
    {"name": "F  fixed parts only (12)", "components": FIXED, "presence": {"bendable": []}},
    {"name": "G  F + no weak-sure", "components": FIXED, "presence": {"bendable": [], "weak_sure": False}},
    {"name": "H  17, no bendable", "presence": {"bendable": []}},
    {"name": "I  D with k=8", "presence": {"bent_rule": "outside", "weak_sure": False}, "params": {"presence_k": 8}},
    {"name": "J  D with k=5", "presence": {"bent_rule": "outside", "weak_sure": False}, "params": {"presence_k": 5}},
    {"name": "K  D with strong_z=8", "presence": {"bent_rule": "outside", "weak_sure": False, "strong_z": 8}},
    {"name": "L  D with strong_z=12", "presence": {"bent_rule": "outside", "weak_sure": False, "strong_z": 12}},
]


def run_all():
    cfg, insp, items, folds = setup()
    cached = []
    for n in range(len(items)):
        with open(CACHE / f"{n:03d}.pkl", "rb") as f:
            cached.append(pickle.load(f))
    out = []
    for v in (VARIANTS2 if "2" in sys.argv[2:] else VARIANTS):
        t0 = time.perf_counter()
        r = run_variant(cfg, insp, items, folds, cached, v)
        out.append(r)
        print(f"{r['variant']:34} det {r['detected']:.3f}  f+n {r['found+named']:.3f}  name {r['naming']:.3f}  "
              f"prec {r['precision']:.3f}  acc {r['verdict_acc']:.3f}  bad {r['bad_rejected']:.3f}  "
              f"goodrej {r['good_wrong_rej']:.3f}  FA {r['false_alarms']:3d}  missFAIL {r['missing_FAIL']}  "
              f"combFAIL {r['combined_FAIL']}  bentN {r['bent_named']}  missN {r['missing_named']}  "
              f"missC {r['missing_caught']}  meltN {r['melt_named']}  scrN {r['scratch_named']}  "
              f"FAIL {r['fail_by_folder']}   ({time.perf_counter() - t0:.0f}s)", flush=True)
    with open(HERE / "exp_presence_results.pkl", "wb") as f:
        pickle.dump(out, f)


if __name__ == "__main__":
    {"cache": build_cache, "run": run_all}[sys.argv[1]]()
