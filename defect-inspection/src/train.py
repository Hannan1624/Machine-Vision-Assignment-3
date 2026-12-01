"""`python main.py --train`

Phase A + choosing the frozen settings:
  1. split the images 60/20/20 (stratified, by image)
  2. build the golden template for each category from train/good
  3. tune the detection settings on VALIDATION (best defect-finding F1)
  4. build labelled feature vectors from TRAIN blobs, choose k on VALIDATION, save kNN
Everything chosen is written to models/<category>/tuned.json and never changed afterwards.
"""
import itertools
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .classify import FEATURES, NOT_FOR_KNN, feature_vector, make_knn
from .data import load_bgr, load_mask, load_splits, make_splits, save_json
from .matching import match_cfg, overlap_fraction
from .pipeline import Inspector, build_template, category_dir, save_tuned


def _prepare_items(insp, items, cfg):
    out = []
    size = cfg["image_size"]
    for it in items:
        prep = insp.prepare(load_bgr(it["path"], size))
        gt = insp.aligner.warp_mask(load_mask(it["mask"], size), prep["M"])
        out.append((it, prep, gt, insp.gt_blobs(gt)))
    return out


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def tune_presence(insp, cache, cfg, log=print):
    """Step 5c: pick k (how many good-part spreads below normal counts as 'missing').

    Scored per image: 'missing' photos should have a component flagged, good photos should not
    (balanced over the two groups). Ties go to the middle of the tied candidates.
    """
    if not insp.components:
        return None, []
    p = cfg["presence"]
    table = []
    for k in p["k_candidates"]:
        miss_n = miss_hit = good_n = good_ok = 0
        for it, prep, _gt, _gts in cache:
            flagged = any(c["missing"] for c in insp.presence_check(prep, k))
            if it["true_class"] == "missing":
                miss_n += 1
                miss_hit += flagged
            elif it["true_class"] == "good":
                good_n += 1
                good_ok += not flagged
        rates = [x / n for x, n in ((miss_hit, miss_n), (good_ok, good_n)) if n]
        table.append({"presence_k": k, "acc": round(sum(rates) / len(rates), 4) if rates else 0.0,
                      "missing_found": f"{miss_hit}/{miss_n}", "good_passed": f"{good_ok}/{good_n}"})
    top = max(r["acc"] for r in table)
    tied = [r for r in table if r["acc"] == top]
    row = tied[len(tied) // 2]
    log(f"  [{insp.category}] presence check tuned: k={row['presence_k']}  "
        f"(missing photos flagged {row['missing_found']}, good photos passed {row['good_passed']})")
    return row["presence_k"], table


def tune_detection(insp, cache, cfg, log=print):
    """Try every combination of candidate settings on the tuning images; keep the best one.

    tune_for: verdict -> best PASS/FAIL accuracy, averaged over defective and good photos so the bigger group
                         does not dominate (a photo counts as FAIL if any blob survives step 7 or a component
                         is missing; ties go to the looser setting so fewer defects slip through)
              f1      -> best blob-level match with the answer key (ties go to the stricter setting)
    The step-6 threshold is computed once per (k_sigma, low) and reused for every clean-up setting.
    """
    d, m = cfg["detect"], cfg["match"]
    by_verdict = d.get("tune_for", "f1") == "verdict"
    pc_cands = cfg["patchcore"]["threshold_candidates"] if insp.pc is not None else [None]
    thresholds = list(itertools.product(d["k_sigma_candidates"],
                                        d.get("hysteresis_low_candidates", [d.get("hysteresis_low", 1.0)]),
                                        pc_cands))
    cleanups = list(itertools.product(d["open_ksize_candidates"], d["min_area_px_candidates"],
                                      d.get("close_ksize_candidates", [d["close_ksize"]])))
    table, best = [], None
    log(f"  [{insp.category}] tuning detection: {len(thresholds) * len(cleanups)} combinations x {len(cache)} images")
    for i, (k_sigma, low, pc_t) in enumerate(thresholds, 1):
        log(f"    threshold {i}/{len(thresholds)}  (k_sigma={k_sigma}, low={low}"
            + (f", patchcore={pc_t})" if pc_t is not None else ")"))
        base = dict(insp.params, k_sigma=k_sigma, hysteresis_low=low)
        if pc_t is not None:
            base["pc_threshold"] = pc_t
        raws = [insp.threshold_raw(prep, base) for _it, prep, _gt, _gts in cache]
        for open_k, min_area, close_k in cleanups:
            params = dict(base, open_ksize=open_k, min_area_px=min_area, close_ksize=close_k)
            tp = fp = fn = 0
            bad_n = bad_fail = good_n = good_pass = 0
            for (it, prep, _gt, gts), raw in zip(cache, raws):
                _, _, blobs, missing, _ = insp.detect(prep, params, raw)
                preds = missing + blobs
                if it["true_class"] == "good":
                    good_n += 1
                    good_pass += not preds
                else:
                    bad_n += 1
                    bad_fail += bool(preds)
                if len(preds) > 300:                     # hopeless setting; don't waste time matching
                    fp += len(preds)
                    fn += len(gts)
                    continue
                pairs, up, ug = match_cfg(preds, gts, m)
                tp += len(pairs)
                fp += len(up)
                fn += len(ug)
            f1, p, r = _f1(tp, fp, fn)
            rates = [x / n for x, n in ((bad_fail, bad_n), (good_pass, good_n)) if n]
            verdict_acc = sum(rates) / len(rates) if rates else 0.0
            row = {"open_ksize": open_k, "k_sigma": k_sigma, "min_area_px": min_area, "close_ksize": close_k,
                   "hysteresis_low": low, "pc_threshold": pc_t, "verdict_acc": round(verdict_acc, 4),
                   "f1": round(f1, 4), "precision": round(p, 4), "recall": round(r, 4)}
            table.append(row)
            pc_key = pc_t if pc_t is not None else 0.0
            if by_verdict:   # ties -> looser setting; plain threshold if no gain
                key = (verdict_acc, f1, -k_sigma, -min_area, -pc_key, low)
            else:            # ties -> stricter setting (fewer false alarms)
                key = (f1, k_sigma, min_area, pc_key, low)
            if best is None or key > best[0]:
                best = (key, row)
    row = best[1]
    log(f"  [{insp.category}] detection tuned on {len(cache)} images: open={row['open_ksize']} "
        f"k_sigma={row['k_sigma']} low={row['hysteresis_low']} min_area={row['min_area_px']} close={row['close_ksize']}"
        + (f" patchcore={row['pc_threshold']}" if row["pc_threshold"] is not None else "")
        + f"  (PASS/FAIL {row['verdict_acc']:.0%}, F1={row['f1']:.2f}, recall={row['recall']:.0%})")
    chosen = {"open_ksize": row["open_ksize"], "k_sigma": row["k_sigma"], "hysteresis_low": row["hysteresis_low"],
              "min_area_px": row["min_area_px"], "close_ksize": row["close_ksize"]}
    if row["pc_threshold"] is not None:
        chosen["pc_threshold"] = row["pc_threshold"]
    return chosen, table


def labelled_blobs(insp, cache, cfg):
    """Feature vectors X and labels y. Labels come from the answer key:
    a blob mostly on a ground-truth region gets that folder's class, otherwise 'noise'.
    'combined' photos are left out: their masks do not say which region is which defect type.
    Components the presence check calls missing are named by it, so they are not kNN examples."""
    m = cfg["match"]
    X, y = [], []
    for it, prep, gt, _gts in cache:
        if it["true_class"] in NOT_FOR_KNN:
            continue
        _, _, blobs, _, _ = insp.detect(prep)
        for b in blobs:
            on_gt = it["true_class"] != "good" and \
                overlap_fraction(b, gt, m["tolerance_px"]) >= m["label_overlap"]
            X.append(feature_vector(b))
            y.append(it["true_class"] if on_gt else "noise")
    return np.array(X, float).reshape(-1, len(FEATURES)), np.array(y)


def train_knn(insp, train_cache, val_cache, cfg, log=print):
    X_tr, y_tr = labelled_blobs(insp, train_cache, cfg)
    X_va, y_va = labelled_blobs(insp, val_cache, cfg)
    counts = {str(c): int((y_tr == c).sum()) for c in sorted(set(y_tr))}
    log(f"  [{insp.category}] training blobs: {len(y_tr)} {counts}")
    if len(y_tr) == 0:
        log(f"  [{insp.category}] no training blobs -> falling back to simple shape rules")
        return None, {"train_blobs": 0}

    table, best = [], None
    for k in cfg["classifier"]["k_candidates"]:
        if k > len(y_tr):
            continue
        model = make_knn(k).fit(X_tr, y_tr)
        train_acc = accuracy_score(y_tr, model.predict(X_tr))
        if len(y_va):
            pred = model.predict(X_va)
            val_f1 = f1_score(y_va, pred, average="macro", zero_division=0)
            val_acc = accuracy_score(y_va, pred)
        else:
            val_f1 = val_acc = float("nan")
        row = {"k": k, "train_acc": round(train_acc, 4), "val_acc": round(val_acc, 4),
               "val_macro_f1": round(val_f1, 4)}
        table.append(row)
        score = val_f1 if len(y_va) else train_acc
        if best is None or score > best[0]:
            best = (score, k)
    k = best[1]
    model = make_knn(k).fit(X_tr, y_tr)            # final model: train split only
    log(f"  [{insp.category}] kNN: chose k={k} on validation")
    return model, {"k": k, "k_table": table, "train_blob_counts": counts,
                   "val_blobs": int(len(y_va))}


def run_train_cv(cfg, log=print, only=None):
    """split.method cv: the settings of steps 1-8 are fixed in config.yaml (chosen by the cross-validation
    study, see the comments there); the final step-9 classifier is trained on EVERY labelled image.
    How well that generalises is measured by `--evaluate` (k-fold cross-validation)."""
    from .crossval import all_items, collect, fit_classifier, make_folds
    found = all_items(cfg)
    here = {it["category"] for it in found}
    # Objects whose photos are not on this computer keep their photo list from the existing splits.json, so
    # training one object never removes the others (each of us only has our own object's photos).
    old = load_splits(cfg) if (Path(cfg["models_dir"]) / "splits.json").exists() else {}
    items = []
    for cat in cfg["categories"]:
        items += [it for it in (found if cat in here else old.get("test", [])) if it["category"] == cat]
        if cat not in here and any(it["category"] == cat for it in items):
            log(f"  [{cat}] photos not on this computer: kept its photo list from models/splits.json")
    folds = make_folds(items, cfg)                 # per object, so the kept objects' folds do not change
    save_json({"method": "cv", "data_root": cfg["data_root"], "train": [], "val": [], "test": items,
               "folds": folds}, f"{cfg['models_dir']}/splits.json")
    s = cfg["split"]
    log(f"Cross-validation: {len(items)} labelled images, {s.get('folds', 5)} folds x {s.get('repeats', 1)} repeats")
    for cat in ([only] if only else cfg["categories"]):
        its = [it for it in items if it["category"] == cat]
        if cat not in here:
            log(f"  [{cat}] no images found under {cfg['data_root']}/{cat} - skipped")
            continue
        build_template(cfg, cat, log)
        for f in ("knn.joblib", "tuned.json"):
            p = category_dir(cfg, cat) / f
            if p.exists():
                p.unlink()
        insp = Inspector(cfg, cat)
        c = insp.cfg["classifier"]
        features = c.get("features", "shape")
        insp.features = features
        chosen = dict(insp.params)
        log(f"  [{cat}] settings (fixed in config.yaml): " + ", ".join(f"{k}={v}" for k, v in chosen.items()))
        rows = collect(insp, its, cfg, log)
        model, X, y = fit_classifier(rows, list(range(len(rows))), insp.cfg, features)
        counts = {str(k): int((y == k).sum()) for k in sorted(set(y))}
        info = {"model": c.get("model", "knn"), "k": c.get("k"), "C": c.get("C"), "features": features,
                "train_blobs": counts}
        if c.get("namer"):
            info["namer"] = c["namer"]
        if model is not None:
            joblib.dump(model, category_dir(cfg, cat) / "knn.joblib")
            if hasattr(model, "predict_one"):          # supervised part-based: one decision per photo
                info["model"] = "svm (per photo, part measurements)"
                info["train_photo_accuracy"] = round(accuracy_score(y, model.model.predict(X)), 4)
            else:
                gate = getattr(model, "gate", model)
                info["train_blob_accuracy_defect_or_noise"] = round(accuracy_score(
                    y == "noise", gate.predict(X) == "noise"), 4)
        log(f"  [{cat}] classifier: {info['model']} ({features}) trained on {len(y)} "
            f"{'photos' if hasattr(model, 'predict_one') else 'blobs'} {counts}")
        save_tuned(cfg, cat, {"chosen": chosen, "classifier": info,
                              "knn": {"k": c.get("k"), "k_table": []}})
    log("Training finished. Run `python main.py --evaluate` for the cross-validated scores.")


def run_train(cfg, log=print, only=None):
    """only: train just this one category (the split is still made for all, so it stays the same)."""
    if cfg["split"].get("method") == "cv":
        return run_train_cv(cfg, log, only)
    splits = make_splits(cfg, cfg["data_root"])
    save_json(splits, f"{cfg['models_dir']}/splits.json")
    log(f"Split: {len(splits['train'])} train / {len(splits['val'])} val / "
        f"{len(splits['test'])} test images")

    if only and only not in cfg["categories"]:
        raise SystemExit(f"Unknown category '{only}' (one of: {', '.join(cfg['categories'])})")
    for cat in ([only] if only else cfg["categories"]):
        train_items = [it for it in splits["train"] if it["category"] == cat]
        val_items = [it for it in splits["val"] if it["category"] == cat]
        if not train_items and not val_items:
            log(f"  [{cat}] no images found under {cfg['data_root']}/{cat} - skipped")
            continue
        build_template(cfg, cat, log)
        insp = Inspector(cfg, cat)
        # stale models from an older run must not influence tuning
        for f in ("knn.joblib", "tuned.json"):
            p = category_dir(cfg, cat) / f
            if p.exists():
                p.unlink()
        insp = Inspector(cfg, cat)

        val_cache = _prepare_items(insp, val_items, cfg)
        train_cache = _prepare_items(insp, train_items, cfg)
        # detection has only a handful of thresholds to pick, and validation alone holds just a few
        # defective images per category, so tune on train + val together (the test set stays untouched)
        tune_cache = train_cache + val_cache if cfg["detect"].get("tune_on", "val") == "train+val" else val_cache
        presence_k, presence_table = tune_presence(insp, tune_cache, insp.cfg, log)
        if presence_k is not None:
            insp.params["presence_k"] = presence_k
        chosen, det_table = tune_detection(insp, tune_cache, insp.cfg, log)   # insp.cfg has per-category overrides
        if presence_k is not None:
            chosen["presence_k"] = presence_k
        insp.params.update(chosen)

        model, knn_info = train_knn(insp, train_cache, val_cache, cfg, log)
        if model is not None:
            joblib.dump(model, category_dir(cfg, cat) / "knn.joblib")
            chosen["k"] = knn_info["k"]
        save_tuned(cfg, cat, {"chosen": chosen, "detection_table": det_table, "presence_table": presence_table,
                              "knn": knn_info})
    log("Training finished. Settings are frozen in models/<category>/tuned.json")
