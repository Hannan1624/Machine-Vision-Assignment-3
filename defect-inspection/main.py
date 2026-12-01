"""Surface defect inspection - single entry point.

    python main.py --train       # golden template + PatchCore bank (train/good), steps 1-8 on all 200 labelled
                                 #   photos, final step-9 classifier trained on all of them
    python main.py --evaluate    # 5-fold x 2 cross-validation over all 200 photos: TRAIN vs TEST scores -> results/
                                 #   (split.method: split in config.yaml = the old fixed train/val/test split)
    python main.py --gui         # app in your browser: Inspect tab + Metrics tab (train vs test)
    python main.py --inspect path/to/image.png --category visa_pcb1
    python main.py --ladder --category transistor   # same method: unseen / seen / tuned-on-test / nested-tuned

Add  --data <folder>  to use a different dataset folder (default: data/).
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path, data=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if data:
        cfg["data_root"] = data
    cfg.setdefault("cache_dir", "cache")
    for key in ("data_root", "models_dir", "results_dir", "cache_dir"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Surface defect inspection (METE 4500U)")
    ap.add_argument("--train", action="store_true", help="build templates, tune settings, train kNN")
    ap.add_argument("--evaluate", action="store_true", help="cross-validated train vs test scores -> results/")
    ap.add_argument("--all", action="store_true",
                    help="(only for split.method: split) score / show every photo, not just the test split")
    ap.add_argument("--gui", action="store_true", help="open the app in your browser (Inspect + Metrics tabs)")
    ap.add_argument("--ladder", action="store_true",
                    help="part-based method: unseen vs seen vs tuned-on-test vs nested-tuned (needs --category)")
    ap.add_argument("--selftest", action="store_true",
                    help="quick check: inspect the sample photos of every object and compare with our results")
    ap.add_argument("--port", type=int, default=5000, help="port for the browser app (default 5000)")
    ap.add_argument("--inspect", metavar="IMAGE", help="inspect a single image")
    ap.add_argument("--category", help="category for --inspect / --gui / --train (visa_pcb1)")
    ap.add_argument("--data", help="dataset folder (default from config.yaml)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config, args.data)

    if not (args.train or args.evaluate or args.gui or args.inspect or args.ladder or args.selftest):
        ap.print_help()
        return 0
    if args.train:
        from src.train import run_train
        run_train(cfg, only=args.category)
    if args.evaluate:
        from src.evaluate import run_evaluate
        run_evaluate(cfg, use_all=args.all)
    if args.ladder:
        from src.ladder import run_ladder
        run_ladder(cfg, category=args.category or "transistor")
    if args.selftest:
        from src.selftest import run_selftest
        run_selftest(cfg)
    if args.inspect:
        inspect_one(cfg, args.inspect, args.category)
    if args.gui:
        from src.web import run_web
        run_web(cfg, category=args.category, port=args.port, use_all=args.all)
    return 0


def inspect_one(cfg, image, category):
    import cv2
    from src.draw import render_step
    from src.pipeline import Inspector

    if not category:
        sys.exit("--inspect needs --category (one of: %s)" % ", ".join(cfg["categories"]))
    res = Inspector(cfg, category).inspect(image)
    print(f"\n{Path(image).name}: {res['verdict']}   ({res['time_ms']:.0f} ms)")
    print(f"{'#':>2}  {'type':8} {'length':>8} {'width':>8} {'area':>9}  {'conf':>5}  result")
    for i, d in enumerate(res["defects"], 1):
        print(f"{i:>2}  {d['name']:8} {d['length_mm']:7.2f}mm {d['width_mm']:7.2f}mm "
              f"{d['area_mm2']:7.3f}mm2  {d['confidence'] * 100:4.0f}%  {d['result']}")
        if d.get("why"):
            print(f"      why: {d['why']}")
    out = Path(cfg["results_dir"]) / f"inspect_{Path(image).stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), render_step(res, 10))
    print(f"Annotated image saved to {out}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as e:                  # e.g. patchcore.pt not built yet on this computer
        sys.exit(f"Error: {e}")
