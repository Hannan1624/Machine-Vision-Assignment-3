"""`python main.py --ladder`: the same part-based inspection under four testing rules, on the same folds.

  1. UNSEEN          rules only; normal ranges from GOOD training photos, tolerance 20% (no defect photo used)
  2. SEEN            an SVM trained on the LABELLED photos of the other folds decides good / which defect
                     (C = 1, the shared pipeline's setting, not tuned)
  3. TUNED on test   the tolerance (rules) or C (SVM) that gives the best score on the very photos it is scored on
                     -> optimistic: this is how a number looks when settings are picked by looking at the result
  4. TUNED, nested   the setting is picked inside every fold using only that fold's TRAINING photos (rules: best
                     PASS/FAIL there; SVM: an inner 4-fold cross-validation), then scored on the held-out fold
                     -> the honest version of 3

The gap between 3 and 4 is how much "tuning on the test" inflates a score.
"""
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .crossval import collect, result
from .data import load_bgr, load_splits, save_json, scan_category
from .evaluate import Scoreboard
from .parts import ImageClassifier


def _pf(truth_bad, said_fail):
    t, s = np.array(truth_bad), np.array(said_fail)
    return float((t == s).mean()) if len(t) else 0.0


def run_ladder(cfg, log=print, category="transistor"):
    from .pipeline import Inspector
    lc = cfg.get("ladder", {})
    tols = [float(t) for t in lc.get("tolerances", [0.0, 0.1, 0.2, 0.3, 0.5])]
    Cs = [float(c) for c in lc.get("C", [0.1, 1.0, 10.0, 100.0])]
    splits = load_splits(cfg)
    if not splits or splits.get("method") != "cv":
        raise SystemExit("--ladder needs the cross-validation split: run `python main.py --train` first")
    items = splits["test"]
    idx = [i for i, it in enumerate(items) if it["category"] == category]
    # the photo list holds every object: keep only this object's photos in each fold
    mine = set(idx)
    folds = [dict(f, test=[i for i in f["test"] if i in mine]) for f in splits["folds"]]
    insp = Inspector(cfg, category)
    if insp.parts is None:
        raise SystemExit(f"--ladder is for the part-based method: set parts.enabled for '{category}'")
    insp.cfg["parts"] = dict(insp.cfg["parts"], supervised=True)     # keep the per-photo measurements
    insp.model = None                                                  # rules decide while collecting
    pm, p = insp.parts, insp.cfg["parts"]
    tol0, kmin = float(p["tolerance"]), float(p["k_min"])

    # exact furthest good value of every measurement (to rebuild the tolerance bands for any tolerance)
    good, _ = scan_category(cfg["data_root"], category, cfg["categories"][category])
    if not good:
        raise SystemExit(f"--ladder needs the good training photos of '{category}' in {cfg['data_root']} "
                         "(the full dataset, see README section 2); the cached test photos are not enough")
    log(f"Ladder [{category}]: measuring {len(good)} good training photos ...")
    vecs = [v for v in (pm._vector(pm.features(load_bgr(g, cfg["image_size"]))) for g in good)
            if len(v) == len(pm.stats)]
    worst = {n: max(abs(pm._z(n, v[n])) for v in vecs) for n in pm.stats}
    surf_raw = pm.surface_area_max / (1 + tol0)

    rows = {}
    for t in tols:
        pm.limit = {n: max(worst[n] * (1 + t), kmin) for n in pm.stats}
        pm.surface_area_max = surf_raw * (1 + t)
        log(f"  tolerance {t:.0%}: inspecting {len(idx)} labelled photos ...")
        rows[t] = dict(zip(idx, collect(insp, [items[i] for i in idx], insp.cfg, log=lambda *_: None)))
    bad = {i: items[i]["true_class"] != "good" for i in idx}

    def fit(t, C, train):
        X = np.stack([rows[t][i]["parts"]["x"] for i in train])
        y = np.array([items[i]["true_class"] for i in train])
        return ImageClassifier(C).fit(X, y)

    def board(pick, note):
        """pick(fold) -> (tolerance, model or None) used for that fold's test photos."""
        b = Scoreboard(cfg)
        for f in folds:
            t, model = pick(f)
            for i in f["test"]:
                if i in rows[t]:
                    b.add(items[i], result(insp, rows[t][i], model), insp, f"rep{f['rep']}")
        return b.metrics(note)

    def train_of(f):
        test = set(f["test"])
        return [i for i in idx if i not in test]

    near = lambda t: -abs(t - tol0)                    # ties: closest to the default tolerance
    nearC = lambda C: -abs(math.log10(C))              # ties: closest to C = 1
    out = {}

    # 1. unseen
    out["1_unseen_rules"] = board(lambda f: (tol0, None), "rules, tolerance from good photos")
    # 2. seen
    out["2_seen_svm"] = board(lambda f: (tol0, fit(tol0, 1.0, train_of(f))), "SVM C=1 per fold")
    # 3. tuned on test (optimistic)
    acc_t = {t: _pf([bad[i] for i in idx], [len(rows[t][i]["missing"]) > 0 for i in idx]) for t in tols}
    t_best = max(tols, key=lambda t: (acc_t[t], near(t)))
    out["3_tuned_on_test_rules"] = board(lambda f: (t_best, None), f"rules, tolerance {t_best} picked on test")
    acc_C = {}
    for C in Cs:
        said, truth = [], []
        for f in folds:
            m = fit(tol0, C, train_of(f))
            said += [m.predict_one(rows[tol0][i]["parts"]) != "good" for i in f["test"]]
            truth += [bad[i] for i in f["test"]]
        acc_C[C] = _pf(truth, said)
    C_best = max(Cs, key=lambda C: (acc_C[C], nearC(C)))
    out["3_tuned_on_test_svm"] = board(lambda f: (tol0, fit(tol0, C_best, train_of(f))),
                                       f"SVM C={C_best} picked on test")

    # 4. tuned, nested (honest)
    chosen_t, chosen_C = [], []

    def nested_rules(f):
        tr = train_of(f)
        t = max(tols, key=lambda t: (_pf([bad[i] for i in tr], [len(rows[t][i]["missing"]) > 0 for i in tr]), near(t)))
        chosen_t.append(t)
        return t, None

    def nested_svm(f):
        tr = np.array(train_of(f))
        y = np.array([items[i]["true_class"] for i in tr])
        inner = StratifiedKFold(4, shuffle=True, random_state=cfg["seed"] + 100 * f["rep"] + f["fold"])
        score = {}
        for C in Cs:
            said, truth = [], []
            for a, b in inner.split(tr, y):
                m = fit(tol0, C, tr[a])
                said += [m.predict_one(rows[tol0][i]["parts"]) != "good" for i in tr[b]]
                truth += [bad[i] for i in tr[b]]
            score[C] = _pf(truth, said)
        C = max(Cs, key=lambda C: (score[C], nearC(C)))
        chosen_C.append(C)
        return tol0, fit(tol0, C, list(tr))

    out["4_tuned_nested_rules"] = board(nested_rules, "rules, tolerance picked on each fold's training photos")
    out["4_tuned_nested_svm"] = board(nested_svm, "SVM, C picked by inner CV on each fold's training photos")

    info = {"category": category, "tolerances": tols, "C": Cs,
            "pf_by_tolerance_on_test": acc_t, "pf_by_C_on_test": acc_C,
            "tuned_on_test": {"tolerance": t_best, "C": C_best},
            "nested_choices": {"tolerance": chosen_t, "C": chosen_C}}
    res = {"info": info, "results": out}
    path = Path(cfg["results_dir"]) / f"ladder_{category}.json"
    save_json(res, path)
    _print(res, log)
    log(f"Saved {path}")
    return res


ROWS = [("1_unseen_rules", "1 Unseen: rules from good photos", "no", "-"),
        ("2_seen_svm", "2 Seen: SVM on labelled photos", "yes", "fixed (C=1)"),
        ("3_tuned_on_test_rules", "3 Tuned on test: rules", "no", "test photos (!)"),
        ("3_tuned_on_test_svm", "3 Tuned on test: SVM", "yes", "test photos (!)"),
        ("4_tuned_nested_rules", "4 Tuned, nested: rules", "no", "training folds"),
        ("4_tuned_nested_svm", "4 Tuned, nested: SVM", "yes", "training folds")]


def _print(res, log):
    pct = lambda x: "  -  " if x is None else f"{x * 100:5.1f}%"
    r, info = res["results"], res["info"]
    log("")
    log(f"{'approach':36} {'labels':6} {'settings from':16} {'PASS/FAIL':>9} {'bad rej.':>8} {'good ok':>8} "
        f"{'precision':>9} {'named ok':>8}")
    for key, name, labels, chosen in ROWS:
        m = r[key]
        v = m["verdicts"]
        nb, ng = v["correct_reject"] + v["escaped"], v["correct_pass"] + v["wrongly_rejected"]
        log(f"{name:36} {labels:6} {chosen:16} {pct(v['accuracy']):>9} {v['correct_reject']:>4}/{nb:<3} "
            f"{v['correct_pass']:>4}/{ng:<3} {pct(m['scores']['precision']):>9} "
            f"{pct(m['scores']['found_and_named']):>8}")
    log("")
    by_tol = info["pf_by_tolerance_on_test"]
    log("PASS/FAIL on test by tolerance: " + ", ".join(f"{t:.0%} -> {a:.1%}" for t, a in by_tol.items()))
    log("PASS/FAIL on test by SVM C:     " + ", ".join(f"{c:g} -> {a:.1%}" for c, a in info["pf_by_C_on_test"].items()))
    log(f"Nested choices per fold: tolerance {info['nested_choices']['tolerance']}, C {info['nested_choices']['C']}")
