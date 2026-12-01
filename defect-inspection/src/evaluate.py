"""`python main.py --evaluate`  (Phase C: test set only, touched once)

For every test image: run steps 1-10, lay our blobs over MVTec's answer key, and put
every defect in a bucket: caught / missed / false alarm (+ wrong name).
Writes results/metrics.json, results/per_image.csv, results/defects.csv and results/figures/*.png
"""
import csv
from pathlib import Path

import numpy as np

from .classify import CLASS_ORDER, NOT_FOR_KNN
from .data import load_json, load_splits, save_json
from .matching import match, match_cfg, overlap_fraction
from .pipeline import Inspector, category_dir

# colours shared with the GUI
COLORS = {"scratch": "#3d8bff", "crack": "#ff8c1a", "missing": "#b06cff", "bent": "#ff6fb5",
          "melt": "#ffb020", "combined": "#e8eef5", "noise": "#7b8794",
          "good": "#2ecc71", "caught": "#2ecc71", "missed": "#ff5a5f", "false": "#ffb020"}


def score_result(res, cfg, insp):
    """Compare one inspection result with its answer key."""
    m = cfg["match"]
    gts = insp.gt_blobs(res["gt_mask"])
    pairs, up, ug = match_cfg(res["defects"], gts, m)
    iou_pairs, _, _ = match(res["defects"], gts, m["iou_threshold"], m["tolerance_px"])   # second opinion
    # fragment level: every separately drawn speck of the answer key counts as its own defect
    frag = insp.gt_blobs(res["gt_mask"], gap_px=0) if m.get("merge_gap_px", 0) else gts
    fpairs, _, _ = match_cfg(res["defects"], frag, m) if frag is not gts else (pairs, None, None)
    return {"gts": gts, "pairs": pairs, "unmatched_pred": up, "unmatched_gt": ug, "iou_caught": len(iou_pairs),
            "frag_real": len(frag), "frag_caught": len(fpairs)}


def _rate(a, b):
    return round(a / b, 4) if b else None


class Scoreboard:
    """Adds up the scores of many inspected images (see run_evaluate for what each number means)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.tot = dict(real=0, caught=0, missed=0, false_alarms=0, false_alarms_on_good=0, wrong_name=0,
                        caught_iou=0, fragments=0, fragments_caught=0)
        types = sorted({c for cat in cfg["categories"].values() for c in cat["defects"].values()},
                       key=lambda c: CLASS_ORDER.index(c) if c in CLASS_ORDER else len(CLASS_ORDER))
        self.per_type = {c: dict(real=0, caught=0, missed=0, right_name=0, length_err=[], area_err=[])
                         for c in types}
        self.named = 0
        self.img = dict(correct_reject=0, escaped=0, wrongly_rejected=0, correct_pass=0)
        self.right_reason = 0
        self.size_pairs, self.cand_true, self.cand_pred = [], [], []
        self.times, self.align_fail = [], 0
        self.per_image, self.defect_rows = [], []
        self.by_split, self.folder = {}, {}

    def add(self, it, res, insp, split="test"):
        cfg = self.cfg
        sc = score_result(res, cfg, insp)
        pairs, up, ug, gts = sc["pairs"], sc["unmatched_pred"], sc["unmatched_gt"], sc["gts"]
        self.times.append(res["time_ms"])
        self.align_fail += not res["align"]["ok"]
        wrong, matched_pred = 0, {}
        nameable = it["true_class"] not in NOT_FOR_KNN
        t = self.per_type.get(it["true_class"])
        for i, j, _v in pairs:
            d, g = res["defects"][i], gts[j]
            matched_pred[i] = g
            ok_name = d["name"] == it["true_class"]
            if nameable:
                self.named += 1
                wrong += not ok_name
            if t is not None:
                t["right_name"] += ok_name if nameable else 0
                t["length_err"].append(abs(d["length_mm"] - g["length_mm"]))
                t["area_err"].append(abs(d["area_mm2"] - g["area_mm2"]) / max(g["area_mm2"], 1e-9))
            self.size_pairs.append((g["length_mm"], d["length_mm"], it["true_class"]))
        bad = it["true_class"] != "good"
        T = self.tot
        T["real"] += len(gts)
        T["caught"] += len(pairs)
        T["missed"] += len(ug)
        T["false_alarms"] += len(up)
        T["false_alarms_on_good"] += 0 if bad else len(up)
        T["wrong_name"] += wrong
        T["caught_iou"] += sc["iou_caught"]
        T["fragments"] += sc["frag_real"]
        T["fragments_caught"] += sc["frag_caught"]
        if t is not None:
            t["real"] += len(gts)
            t["caught"] += len(pairs)
            t["missed"] += len(ug)
        fail = res["verdict"] == "FAIL"
        key = ("correct_reject" if fail else "escaped") if bad else ("wrongly_rejected" if fail else "correct_pass")
        self.img[key] += 1
        self.by_split.setdefault(split, dict(correct_reject=0, escaped=0, wrongly_rejected=0, correct_pass=0))[key] += 1
        f = self.folder.setdefault(it["folder"], dict(images=0, FAIL=0, PASS=0))
        f["images"] += 1
        f[res["verdict"]] += 1
        self.right_reason += bad and fail and len(pairs) > 0      # rejected AND a real defect found where it is
        for b in res["candidates"]:                               # classifier check on every candidate blob
            on_gt = bad and overlap_fraction(b, res["gt_mask"], cfg["match"]["tolerance_px"]) \
                >= cfg["match"]["label_overlap"]
            self.cand_true.append(it["true_class"] if on_gt else "noise")
            self.cand_pred.append(b["name"])
        cat = it["category"]
        name = f"{cat}/{it['folder']}/{Path(it['path']).name}"
        self.per_image.append({
            "image": name, "split": split, "category": cat, "folder": it["folder"], "true_class": it["true_class"],
            "verdict": res["verdict"], "verdict_correct": (bad == fail),
            "real_defects": len(gts), "caught": len(pairs), "missed": len(ug),
            "false_alarms": len(up), "wrong_name": wrong, "time_ms": round(res["time_ms"], 1),
            "align_ok": res["align"]["ok"], "align_inliers": res["align"]["inliers"], "path": it["path"]})
        mm = insp.mm
        for i, d in enumerate(res["defects"]):
            g = matched_pred.get(i)
            self.defect_rows.append({
                "image": name, "split": split, "type": d["name"], "confidence": round(d["confidence"], 2),
                "length_mm": round(d["length_mm"], 3), "width_mm": round(d["width_mm"], 3),
                "area_mm2": round(d["area_mm2"], 4),
                "x_mm": round(d["centroid"][1] * mm, 2), "y_mm": round(d["centroid"][0] * mm, 2),
                "result": d["result"],
                "outcome": "caught" if g is not None else ("false alarm" if i in up else "extra on real defect"),
                "true_type": it["true_class"] if g is not None else "",
                "true_length_mm": round(g["length_mm"], 3) if g is not None else "",
                "why": d.get("why", "")})

    def metrics(self, images_note):
        T, img, pt = self.tot, self.img, self.per_type
        c, ms, fa = T["caught"], T["missed"], T["false_alarms"]
        recall, precision = _rate(c, c + ms), _rate(c, c + fa)
        f1 = round(2 * recall * precision / (recall + precision), 4) if recall and precision else 0.0
        all_len = [abs(t - m) for t, m, _ in self.size_pairs]
        all_pct = [abs(t - m) / t for t, m, _ in self.size_pairs if t > 0]
        n_bad = img["correct_reject"] + img["escaped"]
        n_good = img["wrongly_rejected"] + img["correct_pass"]
        nameable_real = sum(v["real"] for k, v in pt.items() if k not in NOT_FOR_KNN)
        nameable_caught = sum(v["caught"] for k, v in pt.items() if k not in NOT_FOR_KNN)
        right = sum(v["right_name"] for k, v in pt.items() if k not in NOT_FOR_KNN)
        return {
            "images": images_note,
            "match_rule": self.cfg["match"].get("rule", "iou"),
            "merge_gap_px": self.cfg["match"].get("merge_gap_px", 0),
            "test_images": len(self.per_image),
            "scoreboard": T,
            "scores": {
                "detection_rate": recall, "precision": precision, "f1": f1,
                "naming_accuracy": _rate(self.named - T["wrong_name"], self.named),   # 'combined' not counted
                "found_and_named": _rate(right, nameable_real),
                "detection_rate_nameable": _rate(nameable_caught, nameable_real),
                "detection_rate_iou": _rate(T["caught_iou"], T["real"]),
                "detection_rate_fragments": _rate(T["fragments_caught"], T["fragments"]),
                "false_alarms_per_good_board": _rate(T["false_alarms_on_good"], n_good),
                "false_alarms_per_board": _rate(fa, n_bad + n_good),
                "length_error_mm": round(float(np.mean(all_len)), 3) if all_len else None,
                "length_error_pct": round(float(np.mean(all_pct)) * 100, 1) if all_pct else None,
                "ms_per_image": round(float(np.mean(self.times)), 1),
                "alignment_failures": self.align_fail,
            },
            "per_type": {k: {"real": v["real"], "caught": v["caught"], "missed": v["missed"],
                             "right_name": v["right_name"],
                             "detection_rate": _rate(v["caught"], v["real"]),
                             "found_and_named": _rate(v["right_name"], v["real"]) if k not in NOT_FOR_KNN else None,
                             "length_error_mm": round(float(np.mean(v["length_err"])), 3) if v["length_err"] else None,
                             "area_error_pct": round(float(np.mean(v["area_err"])) * 100, 1) if v["area_err"] else None}
                         for k, v in pt.items() if v["real"]},
            "verdicts": dict(img,
                             accuracy=_rate(img["correct_reject"] + img["correct_pass"], n_bad + n_good),
                             escape_rate=_rate(img["escaped"], n_bad),
                             right_reason_rejects=self.right_reason,
                             right_reason_rate=_rate(self.right_reason, n_bad),
                             false_reject_rate=_rate(img["wrongly_rejected"], n_good)),
            "verdicts_by_split": self.by_split,
            "verdicts_by_folder": self.folder,
            "classifier": {"blob_accuracy": _rate(sum(a == b for a, b in zip(self.cand_true, self.cand_pred)),
                                                  len(self.cand_true))},
        }


def run_evaluate(cfg, log=print, use_all=False):
    splits = load_splits(cfg)
    if splits and splits.get("method") == "cv":
        from .crossval import run_crossval
        return run_crossval(cfg, log)
    return _run_split_evaluate(cfg, log, use_all)


def _run_split_evaluate(cfg, log=print, use_all=False):
    """use_all=False: the test split only (the honest score) -> results/.
    use_all=True: every image in test/ (train + val + test splits, e.g. all 100 bad VisA photos) -> results/all/.
    Train and val images were used to tune the settings, so their scores are optimistic; the
    per-split verdicts in metrics.json keep them apart."""
    splits = load_splits(cfg)
    if not splits:
        raise SystemExit("No split found. Run `python main.py --train` first.")
    out = Path(cfg["results_dir"]) / ("all" if use_all else "")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    inspectors = {}
    board = Scoreboard(cfg)
    parts = ("train", "val", "test") if use_all else ("test",)
    test = [dict(it, split=s) for s in parts for it in splits[s]]
    n_bad_all = sum(it["true_class"] != "good" for it in test)
    log(f"Evaluating {len(test)} images ({n_bad_all} bad) from the {' + '.join(parts)} split(s) ...")
    for it in test:
        cat = it["category"]
        if cat not in inspectors:
            if not (category_dir(cfg, cat) / "template.npz").exists():
                continue
            inspectors[cat] = Inspector(cfg, cat)
        insp = inspectors[cat]
        res = insp.inspect(it["path"], it["mask"], keep_stages=False)
        board.add(it, res, insp, it["split"])
    if not board.per_image:
        raise SystemExit("Nothing evaluated - are the models built and the data present?")
    metrics = board.metrics("train+val+test splits (train/val were used for tuning)" if use_all else "test split")
    save_json(metrics, out / "metrics.json")
    _write_csv(out / "per_image.csv", board.per_image)
    _write_csv(out / "defects.csv", board.defect_rows)
    make_figures(metrics, board.size_pairs, board.cand_true, board.cand_pred, out / "figures")
    _print_summary(metrics, log, out)
    return metrics


def _write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))     # every column any row has, first-seen order
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def _print_summary(m, log, out):
    s, sc, v = m["scoreboard"], m["scores"], m["verdicts"]
    pct = lambda x: "n/a" if x is None else f"{x * 100:.1f}%"
    log("")
    log(f"  Real defects {s['real']} | caught {s['caught']} | missed {s['missed']} | "
        f"false alarms {s['false_alarms']} | wrong name {s['wrong_name']}")
    log(f"  Detection rate {pct(sc['detection_rate'])} ({m['match_rule']}; IoU rule "
        f"{pct(sc['detection_rate_iou'])}) | precision {pct(sc['precision'])} | F1 {pct(sc['f1'])}")
    log(f"  Naming {pct(sc['naming_accuracy'])} of the found defects | found AND named right "
        f"{pct(sc['found_and_named'])} of all real defects (combined photos not counted)")
    log(f"  Length error {sc['length_error_mm']} mm ({sc['length_error_pct']}%) | "
        f"{sc['ms_per_image']} ms/image")
    log(f"  Verdicts: accuracy {pct(v['accuracy'])} | escapes {v['escaped']} | "
        f"wrong rejects {v['wrongly_rejected']}")
    log(f"  Bad parts rejected for the right reason (a real defect found where it is): "
        f"{v['right_reason_rejects']}/{v['correct_reject'] + v['escaped']} ({pct(v['right_reason_rate'])})"
        f"   [match rule: {m['match_rule']}]")
    if len(m["verdicts_by_split"]) > 1:
        for name, b in m["verdicts_by_split"].items():
            log(f"    {name:5}: bad caught {b['correct_reject']}/{b['correct_reject'] + b['escaped']} | "
                f"good passed {b['correct_pass']}/{b['correct_pass'] + b['wrongly_rejected']}")
    log("  By folder: " + " | ".join(f"{k} {f['FAIL']}/{f['images']} FAIL"
                                     for k, f in m["verdicts_by_folder"].items()))
    log(f"  Saved {out}/metrics.json, per_image.csv, defects.csv and figures/")


# ---------------------------------------------------------------- figures
def make_figures(metrics, size_pairs, cand_true, cand_pred, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, fg, grid = "#162230", "#e8eef5", "#2a3a4d"
    plt.rcParams.update({"figure.facecolor": bg, "axes.facecolor": bg, "axes.edgecolor": grid,
                         "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
                         "text.color": fg, "font.size": 11})

    # 1. scoreboard
    s = metrics["scoreboard"]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    labels = ["Caught", "Missed", "False alarms", "Wrong name"]
    vals = [s["caught"], s["missed"], s["false_alarms"], s["wrong_name"]]
    cols = [COLORS["caught"], COLORS["missed"], COLORS["false"], "#ffd23f"]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v}", va="center", color=fg, fontweight="bold")
    ax.set_title(f"Scoreboard ({s['real']} real defects)", color=fg, fontweight="bold")
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(folder / "scoreboard.png", dpi=130)
    plt.close(fig)

    # 2. per type caught vs missed
    pt = metrics["per_type"]
    if pt:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        types = list(pt)
        x = np.arange(len(types))
        ax.bar(x - 0.2, [pt[t]["caught"] for t in types], 0.4, color=[COLORS.get(t, "#3d8bff") for t in types], label="caught")
        ax.bar(x + 0.2, [pt[t]["missed"] for t in types], 0.4, color=COLORS["missed"], label="missed")
        ax.set_xticks(x, types)
        ax.set_title("Caught vs missed, by defect type", color=fg, fontweight="bold")
        ax.legend(facecolor=bg, edgecolor=grid)
        ax.grid(axis="y", color=grid)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(folder / "per_type.png", dpi=130)
        plt.close(fig)

    # 3. kNN confusion matrix (every candidate blob)
    seen = set(cand_true) | set(cand_pred)                  # known classes in CLASS_ORDER first, new ones after
    classes = [c for c in CLASS_ORDER if c in seen] + sorted(c for c in seen if c not in CLASS_ORDER)
    if classes:
        idx = {c: i for i, c in enumerate(classes)}
        cm = np.zeros((len(classes), len(classes)), int)
        for t, p in zip(cand_true, cand_pred):
            cm[idx[t], idx[p]] += 1
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.imshow(cm, cmap="plasma")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("kNN said")
        ax.set_ylabel("answer key")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                        color="black" if cm[i, j] > cm.max() * 0.6 else "white")
        ax.set_title("kNN naming (test blobs)", color=fg, fontweight="bold")
        fig.tight_layout()
        fig.savefig(folder / "knn_confusion.png", dpi=130)
        plt.close(fig)

    # 4. measured vs true length
    fig, ax = plt.subplots(figsize=(5, 4.2))
    if size_pairs:
        tl = np.array([p[0] for p in size_pairs])
        ml = np.array([p[1] for p in size_pairs])
        ax.scatter(tl, ml, c=[COLORS.get(p[2], "#ffffff") for p in size_pairs], s=36,
                   edgecolors="white", linewidths=0.5)
        hi = max(tl.max(), ml.max()) * 1.1
        ax.plot([0, hi], [0, hi], "--", color="#ffd23f", lw=1.5, label="perfect (y = x)")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.legend(facecolor=bg, edgecolor=grid)
    ax.set_xlabel("true length (mm)")
    ax.set_ylabel("measured length (mm)")
    ax.set_title("Size accuracy", color=fg, fontweight="bold")
    ax.grid(color=grid)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(folder / "length_accuracy.png", dpi=130)
    plt.close(fig)
