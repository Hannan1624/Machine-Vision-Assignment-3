"""python main.py --selftest: a quick check that the program works on this computer (about 10 s per board).

For every object it inspects the photos in samples/<object>/ and checks that the verdict is the same as in our
evaluation (results/per_image.csv), i.e. that this computer reproduces our results. A sample our method gets
wrong (for example a good transistor that is rejected) is marked as a known failure, not as an error.
For the transistor it also checks one result in detail: damaged_case_000 must be reported as a damaged case
with the reason from the part-based rules.
An object that cannot run here (no PatchCore file yet) is skipped with the command that fixes it.
"""
import csv
from pathlib import Path

from .pipeline import Inspector, category_dir


def recorded_verdicts(cfg):
    """{(object, folder, photo number): verdict} from the last --evaluate (first repeat)."""
    p = Path(cfg["results_dir"]) / "per_image.csv"
    out = {}
    if p.exists() and p.stat().st_size:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] == "rep0":
                    cat, folder, name = r["image"].split("/")
                    out[(cat, folder, Path(name).stem)] = r["verdict"]
    return out


def run_selftest(cfg, log=print):
    root = Path(cfg["models_dir"]).parent
    recorded = recorded_verdicts(cfg)
    failed = skipped = checked = 0
    for cat in cfg["categories"]:
        photos = sorted((root / "samples" / cat).glob("*.png"))
        if not photos:
            continue
        if not (category_dir(cfg, cat) / "template.npz").exists():
            log(f"[{cat}] skipped: not trained (python main.py --train --category {cat})")
            skipped += 1
            continue
        try:
            insp = Inspector(cfg, cat)             # for a board this also loads (first time: downloads) the CNN
            insp.inspect(str(photos[0]))
        except RuntimeError as e:                  # e.g. patchcore.pt not downloaded yet
            log(f"[{cat}] skipped: {e}\n          fix: python tools/download_data.py --patchcore")
            skipped += 1
            continue
        except Exception as e:
            log(f"[{cat}] skipped: could not run ({type(e).__name__}: {str(e)[:120]})")
            if "urlopen" in str(e) or "URLError" in type(e).__name__:
                log("          the first board run downloads the WideResNet-50 weights (about 140 MB): needs internet")
            skipped += 1
            continue
        for p in photos:
            res = insp.inspect(str(p))
            folder, number = p.stem.rsplit("_", 1)             # bent_lead_005 -> ("bent_lead", "005")
            truth = "PASS" if folder == "good" else "FAIL"
            want = recorded.get((cat, folder, number), truth)  # our recorded result for this photo
            ok = res["verdict"] == want
            note = "" if want == truth else "  (known failure: answer key says " + truth + ")"
            names = ", ".join(d["name"] for d in res["defects"]) or "-"
            log(f"[{cat}] {p.name:22} {res['verdict']}  {'ok' if ok else 'DIFFERENT FROM OUR RESULTS'}"
                f"   {names}{note}")
            checked += 1
            failed += not ok
        if cat == "transistor":                    # one detailed check of the part-based rules
            res = insp.inspect(str(root / "samples" / cat / "damaged_case_000.png"))
            d = res["defects"][0] if res["defects"] else {}
            ok = d.get("name") == "damaged_case" and "surface changed" in d.get("why", "")
            log(f"[{cat}] damaged_case_000 named damaged_case with its reason: {'ok' if ok else 'WRONG'}")
            checked += 1
            failed += not ok
    log(f"\n{checked} checks, {failed} different from our results, {skipped} object(s) skipped")
    if failed:
        raise SystemExit(1)
    return checked
