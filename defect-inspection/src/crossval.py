"""k-fold cross-validation over ALL labelled images (split.method: cv, Lecture 13).

Why: with only 100 bad photos, one fixed test split holds ~15 of them, so one photo moves a score by ~7%.
In k-fold cross-validation every photo is a TEST photo once per repeat: the step-9 classifier is trained on
the other folds and then names the blobs of the held-out fold, which it has never seen. The same classifier is
also scored on the folds it was trained on (TRAIN), so the two can be compared: a big gap = overfitting.

Steps 1-8 (alignment, difference, PatchCore, threshold, clean-up, presence check, measuring) learn nothing from
the labelled photos - the golden template and the PatchCore memory bank come from train/good only - so they
are run once per photo and reused by every fold. Only step 9 (the classifier) is refitted per fold.
"""
import copy
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .classify import NOT_FOR_KNN, TwoStage, feature_vector, make_classifier
from .data import load_bgr, load_json, load_mask, load_splits, save_json, scan_category
from .matching import overlap_fraction
from .pipeline import Inspector, category_dir


def all_items(cfg):
    items = []
    for cat, cat_cfg in cfg["categories"].items():
        _, its = scan_category(cfg["data_root"], cat, cat_cfg)
        items += sorted(its, key=lambda d: d["path"])
    return items


def make_folds(items, cfg):
    """[{rep, fold, test: [item indices]}], stratified by defect folder so every fold has every defect type.
    Each object is split on its own (same seed), so adding or removing an object never changes another
    object's folds: the combined program gives every object the same folds as when it was run alone."""
    s = cfg["split"]
    n_folds, n_rep = int(s.get("folds", 5)), int(s.get("repeats", 1))
    tests = {(rep, k): [] for rep in range(n_rep) for k in range(n_folds)}
    for cat in dict.fromkeys(it["category"] for it in items):
        idx = [i for i, it in enumerate(items) if it["category"] == cat]
        strat = [items[i]["folder"] for i in idx]
        for rep in range(n_rep):
            skf = StratifiedKFold(n_folds, shuffle=True, random_state=cfg["seed"] + rep)
            for k, (_, te) in enumerate(skf.split(np.zeros(len(idx)), strat)):
                tests[(rep, k)] += [idx[i] for i in te]
    return [{"rep": rep, "fold": k, "test": sorted(t)} for (rep, k), t in tests.items()]


def collect(insp, items, cfg, log=print):
    """Steps 1-8 on every image once: blobs (with features), presence boxes, aligned answer key."""
    rows, size, t_all = [], cfg["image_size"], time.perf_counter()
    for n, it in enumerate(items, 1):
        t0 = time.perf_counter()
        prep = insp.prepare(load_bgr(it["path"], size))
        _, _, blobs, missing, checks = insp.detect(prep)
        gt = insp.aligner.warp_mask(load_mask(it["mask"], size), prep["M"])
        rows.append(dict(it=it, blobs=blobs, missing=missing, checks=checks, gt=gt, align=prep["align"],
                         parts=prep.get("parts_info"), ms=(time.perf_counter() - t0) * 1000.0))
        if n % 20 == 0 or n == len(items):
            log(f"    steps 1-8: {n}/{len(items)} images  ({time.perf_counter() - t_all:.0f} s)")
    return rows


def labelled(rows, idx, cfg, features):
    """Classifier examples from these images: a blob mostly on the answer key gets the photo's defect class,
    any other blob is 'noise'. 'combined' photos are left out (their masks do not say which type is where)."""
    m = cfg["match"]
    X, y = [], []
    for i in idx:
        r = rows[i]
        c = r["it"]["true_class"]
        if c in NOT_FOR_KNN:
            continue
        for b in r["blobs"]:
            on = c != "good" and overlap_fraction(b, r["gt"], m["tolerance_px"]) >= m["label_overlap"]
            X.append(feature_vector(b, features))
            y.append(c if on else "noise")
    return np.array(X, float), np.array(y)


def fit_classifier(rows, idx, cfg, features):
    """The step-9 model. With classifier.namer set: a TwoStage model (gate = defect or noise with `features`,
    namer = which defect, trained on the defect blobs only, with namer.features)."""
    p = cfg.get("parts", {})
    if p.get("enabled") and p.get("supervised"):    # part-based, supervised: one SVM decision per PHOTO
        from .parts import ImageClassifier
        X = np.stack([rows[i]["parts"]["x"] for i in idx])
        y = np.array([rows[i]["it"]["true_class"] for i in idx])
        if len(set(y)) < 2:
            return None, X, y
        return ImageClassifier(float(p.get("supervised_C", 1.0))).fit(X, y), X, y
    c = cfg["classifier"]
    X, y = labelled(rows, idx, cfg, features)
    if len(set(y)) < 2:
        return None, X, y
    k = min(int(c.get("k", 5)), len(y))
    model = make_classifier(c.get("model", "knn"), k, float(c.get("C", 1.0))).fit(X, y)
    nm = c.get("namer")
    if nm:
        Xn, yn = labelled(rows, idx, cfg, nm["features"])
        keep = yn != "noise"
        namer = None
        if len(set(yn[keep])) >= 2:
            kn = min(int(nm.get("k", 5)), int(keep.sum()))
            namer = make_classifier(nm.get("model", "svm"), kn, float(nm.get("C", 1.0))).fit(Xn[keep], yn[keep])
        model = TwoStage(model, features, namer, nm["features"])
    return model, X, y


def result(insp, row, model):
    """Steps 9-10 for one pre-detected image -> the same dict Inspector.inspect returns (without stages)."""
    blobs, missing = copy.deepcopy(row["blobs"]), copy.deepcopy(row["missing"])
    if row.get("parts") is not None:                 # supervised part-based: this fold's classifier decides
        clf = insp.model if isinstance(model, str) else model
        if clf is not None:
            missing = clf.report(row["parts"], insp.mm)
    blobs, defects, verdict = insp.finish(blobs, missing, model)
    return {"path": row["it"]["path"], "verdict": verdict, "defects": defects, "candidates": blobs,
            "time_ms": row["ms"], "align": row["align"], "gt_mask": row["gt"]}


def run_crossval(cfg, log=print):
    from pathlib import Path

    from .evaluate import Scoreboard, _print_summary, _write_csv, make_figures
    splits = load_splits(cfg)
    items, folds = splits["test"], splits["folds"]
    out = Path(cfg["results_dir"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    test_b, train_b, final_b = Scoreboard(cfg), Scoreboard(cfg), Scoreboard(cfg)
    per_obj = {}                               # the same three scoreboards for each object on its own
    kept = []                                  # objects whose photos / models are not on this computer
    n_rep = len({f["rep"] for f in folds})
    log(f"Cross-validation: {len(items)} images, {len(folds) // max(n_rep, 1)} folds x {n_rep} repeat(s)")
    for cat in cfg["categories"]:
        idx_cat = [i for i, it in enumerate(items) if it["category"] == cat]
        if not idx_cat:
            continue
        # Each of us only has our own object's photos: an object whose photos or trained model are not on this
        # computer is skipped, and its results from the last run are kept (see below) instead of crashing.
        gone = [items[i]["path"] for i in idx_cat if not Path(items[i]["path"]).exists()]
        try:
            if gone:
                raise RuntimeError(f"{len(gone)} of its {len(idx_cat)} photos are not under {cfg['data_root']}")
            if not (category_dir(cfg, cat) / "template.npz").exists():
                raise RuntimeError("not trained (run `python main.py --train`)")
            insp = Inspector(cfg, cat)
        except RuntimeError as e:
            log(f"  [{cat}] skipped, previous results kept: {e}")
            kept.append(cat)
            continue
        ob = per_obj[cat] = (Scoreboard(cfg), Scoreboard(cfg), Scoreboard(cfg), insp)
        log(f"  [{cat}] " + ("part-based inspection (rules, nothing trained on labels)" if insp.parts is not None
                             else "pipeline steps 1-10 with the step-9 classifier"))
        rows = dict(zip(idx_cat, collect(insp, [items[i] for i in idx_cat], cfg, log)))
        for f in folds:
            test = [i for i in f["test"] if i in rows]
            train = [i for i in idx_cat if i not in set(test)]
            model, _, _ = fit_classifier(rows, train, insp.cfg, insp.features)
            for i in test:
                r = result(insp, rows[i], model)
                test_b.add(items[i], r, insp, f"rep{f['rep']}")
                ob[0].add(items[i], r, insp, f"rep{f['rep']}")
            for i in train:
                r = result(insp, rows[i], model)
                train_b.add(items[i], r, insp, f"rep{f['rep']}")
                ob[1].add(items[i], r, insp, f"rep{f['rep']}")
        for i in idx_cat:                      # the final model (trained on every image) on every image
            r = result(insp, rows[i], "saved")
            final_b.add(items[i], r, insp, "all")
            ob[2].add(items[i], r, insp, "all")

    if not per_obj:
        raise SystemExit("No object could be evaluated on this computer (photos or trained models missing).")
    prev = load_json(out / "metrics.json", None) or {}
    prev_rows = {}
    for name in ("per_image.csv", "defects.csv"):
        p = out / name
        old = list(csv.DictReader(open(p, newline=""))) if p.exists() and p.stat().st_size else []
        prev_rows[name] = [r for r in old if r.get("image", "").split("/")[0] in kept]
    note = (f"{len(items)} images; every image scored as TEST once per repeat ({n_rep} repeats), by a classifier "
            "trained on the other folds")
    metrics = test_b.metrics(note)
    metrics["method"] = "cross-validation"
    metrics["train"] = train_b.metrics("the same folds' TRAINING images, classifier fitted on them")
    metrics["final_model_all_images"] = final_b.metrics("final model (trained on all images) on all images")
    metrics["per_object"] = {}
    for cat, (te, tr, fi, insp) in per_obj.items():
        mo = te.metrics(f"{cat}: every image scored as TEST once per repeat")
        mo["train"] = tr.metrics(f"{cat}: the same folds' TRAINING images")
        mo["final_model_all_images"] = fi.metrics(f"{cat}: final model on all images")
        mo["method"] = "parts" if insp.parts is not None else "classifier"
        metrics["per_object"][cat] = mo
    for cat in kept:                           # carried over from the last run that had this object's photos
        if cat in prev.get("per_object", {}):
            metrics["per_object"][cat] = prev["per_object"][cat]
    if kept:
        metrics["per_object"] = {c: metrics["per_object"][c] for c in cfg["categories"] if c in metrics["per_object"]}
        metrics["note_per_object"] = (f"{', '.join(kept)}: photos not on this computer, results kept from the "
                                      "last run that had them; the top-level pooled numbers cover the other objects")
    save_json(metrics, out / "metrics.json")
    _write_csv(out / "per_image.csv",
               [r for r in test_b.per_image if r["split"] == "rep0"] + prev_rows["per_image.csv"])
    _write_csv(out / "defects.csv",
               [r for r in test_b.defect_rows if r["split"] == "rep0"] + prev_rows["defects.csv"])
    # With objects skipped (photos not on this computer), the pooled charts cover only the objects run here, so
    # they go in results/figures/<object>/ and the top-level charts of the full run are left alone.
    fig_dir = out / "figures" / "_".join(per_obj) if kept else out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_figures(metrics, test_b.size_pairs, test_b.cand_true, test_b.cand_pred, fig_dir)
    if len(per_obj) > 1:                       # several objects: each one's own test result first
        for cat, mo in metrics["per_object"].items():
            log(f"\n=== {cat.upper()} - TEST ===")
            _print_summary(mo, log, out)
    log("\n=== TRAIN (images the classifier was fitted on, pooled over folds) ===")
    _print_summary(metrics["train"], log, out)
    log("\n=== TEST (held-out folds, never seen by the classifier) ===")
    _print_summary(metrics, log, out)
    _print_gap(metrics, log)
    return metrics


def _print_gap(m, log):
    pct = lambda x: "n/a" if x is None else f"{x * 100:5.1f}%"
    rows = [("Defects detected", "detection_rate"), ("Found AND named right", "found_and_named"),
            ("Detected (nameable types)", "detection_rate_nameable"), ("Precision", "precision"),
            ("Detected - every speck", "detection_rate_fragments")]
    log("\n                              TRAIN     TEST")
    for label, k in rows:
        log(f"  {label:27} {pct(m['train']['scores'][k])}   {pct(m['scores'][k])}")
    for label, k in [("Bad boards rejected", None), ("Good boards wrongly rejected", "false_reject_rate")]:
        tr, te = m["train"]["verdicts"], m["verdicts"]
        if k is None:
            f = lambda v: v["correct_reject"] / max(v["correct_reject"] + v["escaped"], 1)
            log(f"  {label:27} {pct(f(tr))}   {pct(f(te))}")
        else:
            log(f"  {label:27} {pct(tr[k])}   {pct(te[k])}")
