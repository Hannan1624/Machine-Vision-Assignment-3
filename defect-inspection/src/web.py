"""Web app: a live inspection feed in the browser.   `python main.py --gui`

A small Flask server runs the same pipeline as everything else (steps 1-10 with the frozen settings)
and the page in src/webui/index.html shows the test photos going through it one by one, like a
production line: big PASS/FAIL, whether that matched the answer key, and a running tally.
"""
import base64
import csv
import random
import tempfile
import threading
import webbrowser

import yaml
from collections import OrderedDict
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, request, send_from_directory

from .data import available_categories, category_root, list_images, load_json, load_splits
from .draw import PARTS_STEPS, STEPS, render_result, render_step
from .evaluate import score_result
from .pipeline import Inspector, category_dir

UI_DIR = Path(__file__).parent / "webui"


def _jpeg(img, quality=88):
    """JPEG bytes of a BGR image."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def _data_url(img):
    """Image as a data: URL, so the page can show it without a second request."""
    return "data:image/jpeg;base64," + base64.b64encode(_jpeg(img)).decode()


class Engine:
    """Holds the inspectors and a small cache of inspection results (full results are big: every step image)."""

    def __init__(self, cfg, cache_size=40, use_all=False):
        """cfg: the main config. Reads the test photo list and the optional versions (Method menu)."""
        self.cfg = cfg
        self.lock = threading.Lock()
        self.inspectors = {}
        self.results = OrderedDict()
        self.cache_size = cache_size
        self.uploads = 0
        splits = load_splits(cfg) or {}
        self.tests = {}
        parts = ("train", "val", "test") if use_all else ("test",)   # --all: every photo in test/
        for it in (it for s in parts for it in splits.get(s, [])):
            self.tests.setdefault(it["category"], []).append(it)
        for cat, items in self.tests.items():          # mixed order, like parts coming down a line
            items.sort(key=lambda d: d["path"])
            random.Random(cfg["seed"]).shuffle(items)
        # Optional "Method" menu: saved versions of an object's method (categories.<cat>.versions in config.yaml).
        # A version is addressed as "<cat>@<name>" and uses its own config, saved model and results; the same
        # photos are used for every version, so they can be compared photo by photo.
        self.version_cfgs = {}
        root = Path(__file__).resolve().parents[1]
        for cat, cc in cfg["categories"].items():
            for v in cc.get("versions") or []:
                if not v.get("config"):
                    continue
                try:
                    with open(root / v["config"]) as f:
                        c = yaml.safe_load(f)
                except OSError:
                    continue
                for k in ("models_dir", "results_dir"):
                    p = Path(c[k])
                    c[k] = str(p if p.is_absolute() else root / p)
                c["data_root"] = cfg["data_root"]
                c["cache_dir"] = cfg.get("cache_dir")
                self.version_cfgs[f"{cat}@{v['name']}"] = c

    def resolve(self, key):
        """'transistor@v1_parts' -> ('transistor', that version's config); 'transistor' -> (it, main config)."""
        cat, _, ver = key.partition("@")
        if not ver:
            return cat, self.cfg
        if key not in self.version_cfgs:
            abort(404, f"unknown version '{key}'")
        return cat, self.version_cfgs[key]

    # ------------------------------------------------------------ objects
    def objects(self):
        """Every object for the menu: title, whether it is trained, its photos are here, its steps and versions."""
        root = self.cfg["data_root"]
        configured = list(self.cfg["categories"])
        out = []
        for cat in configured + [c for c in available_categories(root) if c not in configured]:
            usable = cat in self.cfg["categories"]
            trained = usable and (category_dir(self.cfg, cat) / "template.npz").exists()
            if usable:
                types = sorted(set(self.cfg["categories"][cat]["defects"].values()))
            else:
                test = category_root(root, cat) / "test"
                types = sorted(p.name for p in test.iterdir() if p.is_dir() and p.name != "good") \
                    if test.is_dir() else []
            parts = usable and bool((self.cfg["categories"][cat].get("parts") or {}).get("enabled"))
            versions = []
            for v in (self.cfg["categories"].get(cat) or {}).get("versions") or []:
                key = f"{cat}@{v['name']}" if v.get("config") else cat
                if v.get("config") and key not in self.version_cfgs:
                    continue
                vc = self.version_cfgs.get(key, self.cfg)
                vparts = bool((vc["categories"][cat].get("parts") or {}).get("enabled"))
                versions.append({"key": key, "title": v.get("title", v["name"]), "default": key == cat,
                                 "steps": [{"name": n, "text": t} for n, t in (PARTS_STEPS if vparts else STEPS)]})
            title = (self.cfg["categories"].get(cat) or {}).get("title") or cat.replace("_", " ").title()
            out.append({"name": cat, "title": title, "usable": usable,
                        "versions": versions,
                        "local": any(Path(it["path"]).exists() for it in self.tests.get(cat, [])[:5]),
                        "trained": trained, "types": types, "n_test": len(self.tests.get(cat, [])),
                        "steps": [{"name": n, "text": t} for n, t in (PARTS_STEPS if parts else STEPS)]})
        return out

    def thumbnail(self, cat):
        """Small picture of a good part, for the object list."""
        sample = next(iter(list_images(category_root(self.cfg["data_root"], cat) / "train" / "good")), None)
        if sample is None:
            abort(404)
        img = cv2.imread(sample)
        h, w = img.shape[:2]
        s = 320 / max(h, w)
        return _jpeg(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), 80)

    # ------------------------------------------------------------ inspection
    def _inspector(self, key):
        """The Inspector for an object or one of its versions ("transistor@v1_parts"), loaded once."""
        cat, cfg = self.resolve(key)
        if cat not in cfg["categories"]:
            abort(404, f"unknown object '{cat}'")
        if key not in self.inspectors:
            if not (category_dir(cfg, cat) / "template.npz").exists():
                abort(409, f"'{key}' is not trained yet - run: python main.py --train")
            self.inspectors[key] = Inspector(cfg, cat)
        return self.inspectors[key]

    def _run(self, key, cat, it):
        """Inspect one photo and score it against its answer key. Results are cached (newest kept)."""
        with self.lock:
            if key in self.results:
                self.results.move_to_end(key)
                return self.results[key]
            insp = self._inspector(cat)
            res = insp.inspect(it["path"], it.get("mask"))
            score = score_result(res, self.resolve(cat)[1], insp) if it.get("true_class") is not None else None
            self.results[key] = (it, res, score)
            while len(self.results) > self.cache_size:
                self.results.popitem(last=False)
            return self.results[key]

    def photo(self, cat, i):
        """Inspect test photo number i of an object."""
        items = self.tests.get(cat.partition("@")[0], [])
        if not 0 <= i < len(items):
            abort(404)
        return self._run((cat, f"t{i}"), cat, items[i])

    def upload(self, cat, data, filename):
        """Inspect a photo uploaded from the page (no answer key)."""
        self.uploads += 1
        suffix = Path(filename or "image.png").suffix or ".png"
        path = Path(tempfile.gettempdir()) / f"defect_inspector_upload_{self.uploads}{suffix}"
        path.write_bytes(data)
        pid = f"u{self.uploads}"
        it = {"category": cat, "path": str(path), "folder": "your photo", "true_class": None, "mask": None}
        return pid, self._run((cat, pid), cat, it)

    def cached(self, cat, pid):
        """A result that was already computed (for the step images), or compute it again."""
        key = (cat, pid)
        if key not in self.results:
            if pid.startswith("t") and pid[1:].isdigit():
                return self.photo(cat, int(pid[1:]))
            abort(404)
        return self.results[key]

    @staticmethod
    def describe(pid, it, res, score, show_key=False):
        """Everything the page shows for one result: verdict, answer key, defect table and the image."""
        truth = it.get("true_class")
        should = None if truth is None else ("PASS" if truth == "good" else "FAIL")
        false_alarm = set(score["unmatched_pred"]) if score else set()     # same rule as the metrics
        return {
            "id": pid,
            "name": Path(it["path"]).stem,
            "folder": it["folder"].replace("_", " "),
            "truth": truth,
            "verdict": res["verdict"],
            "should": should,
            "correct": None if should is None else res["verdict"] == should,
            "defects": [{"name": d["name"], "length_mm": round(d["length_mm"], 2),
                         "width_mm": round(d["width_mm"], 2), "area_mm2": round(d["area_mm2"], 3),
                         "result": d.get("result"), "why": d.get("why", ""),
                         "real": (i not in false_alarm) if score else None} for i, d in enumerate(res["defects"])],
            "n_real": len(score["gts"]) if score else None,
            "n_found": len(score["pairs"]) if score else None,
            "time_ms": round(res["time_ms"]),
            "image": _data_url(render_result(res, score if show_key else None)),
        }

    # ------------------------------------------------------------ results table
    def summary(self):
        """PASS/FAIL counts per object from the last --evaluate."""
        p = Path(self.cfg["results_dir"]) / "per_image.csv"
        if not (p.exists() and p.stat().st_size):
            return {"rows": []}
        with open(p) as f:
            rows = list(csv.DictReader(f))

        def stats(rs):
            """Count right / wrong verdicts in a list of per_image rows."""
            bad = [r for r in rs if r["true_class"] != "good"]
            good = [r for r in rs if r["true_class"] == "good"]
            ok = lambda r: r["verdict_correct"] == "True"
            return {"n": len(rs), "right": sum(map(ok, rs)), "bad": len(bad), "bad_caught": sum(map(ok, bad)),
                    "good": len(good), "good_passed": sum(map(ok, good))}

        cats = [c for c in self.cfg["categories"] if any(r["category"] == c for r in rows)]
        return {"rows": [dict(stats([r for r in rows if r["category"] == c]), name=c,
                              title=c.replace("_", " ").title()) for c in cats],
                "total": stats(rows)}


    # ------------------------------------------------------------ metrics tab
    def metrics(self, cat=None):
        """Train vs test numbers from the last `python main.py --evaluate` (results/metrics.json),
        for one object (cat) when the results have a per-object section."""
        key = cat
        cat, vcfg = self.resolve(cat) if cat else (None, self.cfg)
        out_dir = Path(vcfg["results_dir"])
        m = load_json(out_dir / "metrics.json", None)
        if not m or "train" not in m:
            abort(404, "no cross-validation results yet - run: python main.py --evaluate")
        objs = m.get("per_object") or {}
        if cat is None or cat not in objs:
            cat = next(iter(objs), None)
        method = "classifier"
        if cat in objs:
            m, method = objs[cat], objs[cat].get("method", "classifier")

        def rows(part):
            """The numbers shown in the train vs test table for one part of metrics.json."""
            s, v, sb = part["scores"], part["verdicts"], part["scoreboard"]
            bad = v["correct_reject"] + v["escaped"]
            return {
                "pf_accuracy": v["accuracy"],
                "bad_rejected": v["correct_reject"] / bad if bad else None,
                "good_wrongly_rejected": v["false_reject_rate"],
                "detection_rate": s["detection_rate"],
                "precision": s["precision"],
                "f1": s["f1"],
                "found_and_named": s["found_and_named"],
                "naming_accuracy": s["naming_accuracy"],
                "blob_accuracy": part.get("classifier", {}).get("blob_accuracy"),
                "verdicts": v, "scoreboard": sb,
                "per_type": {t: {"real": p["real"], "caught": p["caught"], "right_name": p["right_name"],
                                 "detection_rate": p["detection_rate"], "found_and_named": p["found_and_named"]}
                             for t, p in part["per_type"].items()},
            }

        # naming confusion matrix (test, repeat 0) from results/defects.csv: what we called each reported blob
        cats = [cat] if cat in self.cfg["categories"] else list(self.cfg["categories"])
        types = list(dict.fromkeys(t for c in cats for t in self.cfg["categories"][c]["defects"].values()))
        conf = {t: {p: 0 for p in types} for t in types + ["false alarm"]}
        p = out_dir / "defects.csv"
        if p.exists():
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r["outcome"] not in ("caught", "false alarm"):
                        continue                    # extra box on an already-found defect: not scored
                    if cat and not r["image"].startswith(cat + "/"):
                        continue
                    true = r["true_type"] or "false alarm"
                    if true in conf and r["type"] in conf[true]:
                        conf[true][r["type"]] += 1
        n_photos = len({r["image"] for r in self._per_image() if not cat or r["category"] == cat})
        label = cat
        for v in (self.cfg["categories"].get(cat) or {}).get("versions") or []:
            if (f"{cat}@{v['name']}" if v.get("config") else cat) == key:
                label = f"{cat} {v['name']}"
        return {"object": cat, "label": label, "method": method, "n_photos": n_photos,
                "test": rows(m), "train": rows(m["train"]), "n_test": m["test_images"],
                "n_train": m["train"]["test_images"], "types": types,
                "confusion": [[t, conf[t]] for t in types + ["false alarm"]],     # list keeps the row order
                "folds": self.cfg["split"].get("folds"), "repeats": self.cfg["split"].get("repeats")}

    def _per_image(self):
        """Rows of results/per_image.csv (one per test photo) from the last --evaluate."""
        p = Path(self.cfg["results_dir"]) / "per_image.csv"
        if not (p.exists() and p.stat().st_size):
            return []
        with open(p) as f:
            return list(csv.DictReader(f))

    def chart(self, name, cat=None):
        """Plain matplotlib bar charts for the metrics tab."""
        import io

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        m = self.metrics(cat)
        tr, te = m["train"], m["test"]
        if name == "traintest":
            keys = [("pf_accuracy", "PASS/FAIL\naccuracy"), ("detection_rate", "Detection\nrate"),
                    ("precision", "Precision"), ("f1", "F1"), ("found_and_named", "Found +\nnamed"),
                    ("naming_accuracy", "Naming\naccuracy")]
            a = [(tr[k] or 0) * 100 for k, _ in keys]
            b = [(te[k] or 0) * 100 for k, _ in keys]
            labels, title = [l for _, l in keys], f"{m['label']}: training vs test (5-fold CV x 2)"
        elif name == "pertype":
            types = list(te["per_type"])
            a = [tr["per_type"][t]["detection_rate"] * 100 for t in types]
            b = [te["per_type"][t]["detection_rate"] * 100 for t in types]
            labels, title = types, f"{m['label']}: detection rate by defect type"
        else:
            abort(404)
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=100)
        b1 = ax.bar(x - 0.2, a, 0.4, label="Train")
        b2 = ax.bar(x + 0.2, b, 0.4, label="Test")
        ax.bar_label(b1, fmt="%.1f", fontsize=8)
        ax.bar_label(b2, fmt="%.1f", fontsize=8)
        ax.set_xticks(x, labels)
        ax.set_ylabel("%")
        ax.set_ylim(0, 120)
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=2)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return buf.getvalue()


def create_app(cfg, use_all=False):
    """The Flask app: the web page and the JSON endpoints it calls."""
    eng = Engine(cfg, use_all=use_all)
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def index():
        """The web page."""
        return send_from_directory(UI_DIR, "index.html")

    @app.get("/api/objects")
    def objects():
        """GET /api/objects"""
        return jsonify({"objects": eng.objects(), "steps": [{"name": n, "text": t} for n, t in STEPS]})

    @app.get("/api/thumb/<cat>")
    def thumb(cat):
        """GET /api/thumb/<object>"""
        return Response(eng.thumbnail(cat), mimetype="image/jpeg")

    @app.get("/api/photos/<cat>")
    def photos(cat):
        """GET /api/photos/<object>: the labelled test photos of an object."""
        return jsonify([{"i": i, "folder": it["folder"].replace("_", " "), "truth": it["true_class"],
                         "name": Path(it["path"]).stem}
                        for i, it in enumerate(eng.tests.get(cat.partition("@")[0], []))])

    @app.get("/api/inspect/<cat>/<int:i>")
    def inspect(cat, i):
        # ?key=1 draws the answer key (solid green boxes); the default image shows only what the program found
        # Each of us only has our own object's photos and PatchCore bank: say so instead of crashing.
        """GET /api/inspect/<object>/<i>: run photo i (?key=1 draws the answer key)."""
        items = eng.tests.get(cat.partition("@")[0], [])
        if 0 <= i < len(items) and not Path(items[i]["path"]).exists():
            return jsonify({"error": f"{cat}: this photo is not on this computer ({items[i]['path']}). "
                                     "Put the dataset under data/ (see README). The Metrics tab still works."})
        try:
            return jsonify(eng.describe(f"t{i}", *eng.photo(cat, i), show_key=request.args.get("key") == "1"))
        except RuntimeError as e:                  # e.g. models/<object>/patchcore.pt not built on this computer
            return jsonify({"error": f"{cat}: {e}"})
        except Exception as e:                     # anything else: show it on the page (full traceback in the terminal)
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"{cat}: {type(e).__name__}: {e} (full error in the terminal window)"})

    @app.post("/api/upload/<cat>")
    def upload(cat):
        """POST /api/upload/<object>: inspect an uploaded photo."""
        f = request.files.get("file")
        if f is None:
            abort(400, "no file")
        pid, result = eng.upload(cat, f.read(), f.filename)
        return jsonify(eng.describe(pid, *result))

    @app.get("/api/step/<cat>/<pid>/<int:s>")
    def step(cat, pid, s):
        """GET /api/step/<object>/<id>/<step>: image after one pipeline step."""
        if not 1 <= s <= len(STEPS):
            abort(404)
        _, res, _ = eng.cached(cat, pid)
        return Response(_jpeg(render_step(res, s)), mimetype="image/jpeg")

    @app.get("/api/summary")
    def summary():
        """GET /api/summary"""
        return jsonify(eng.summary())

    @app.get("/api/metrics")
    def metrics():
        """GET /api/metrics?object=...: train vs test numbers for the Metrics tab."""
        return jsonify(eng.metrics(request.args.get("object")))

    @app.get("/api/chart/<name>.png")
    def chart(name):
        """GET /api/chart/<name>.png?object=...: bar chart for the Metrics tab."""
        return Response(eng.chart(name, request.args.get("object")), mimetype="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.errorhandler(409)
    @app.errorhandler(404)
    @app.errorhandler(400)
    def error(e):
        """Errors as JSON, so the page can show the message."""
        return jsonify({"error": e.description}), e.code

    return app


def run_web(cfg, category=None, port=5000, open_browser=True, use_all=False):
    """Start the app (python main.py --gui) and open it in the browser."""
    app = create_app(cfg, use_all)
    url = f"http://127.0.0.1:{port}/" + (f"#{category}" if category else "")
    print(f"Defect Inspector running at {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
