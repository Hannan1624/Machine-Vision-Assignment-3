"""Make a small copy of an object's labelled test photos (and answer-key masks) for the app and --evaluate.

The program resizes every photo to image_size (512) when it loads it, so storing them already resized as
lossless PNG gives exactly the same pixels and the same results, at a fraction of the size. Photos missing from
data/ are then read from cache/ automatically (src/data.py load_splits).

Usage (from the project folder, with the object's photos in data/):
    python tools/make_cache.py transistor
"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import load_config                     # noqa: E402
from src.data import load_splits                 # noqa: E402

cat = sys.argv[1]
cfg = load_config(ROOT / "config.yaml")
size = int(cfg["image_size"])
data, cache = Path(cfg["data_root"]), Path(cfg["cache_dir"])
n = 0
for it in load_splits(cfg)["test"]:
    if it["category"] != cat:
        continue
    for key, interp, flag in (("path", cv2.INTER_AREA, cv2.IMREAD_COLOR),
                              ("mask", cv2.INTER_NEAREST, cv2.IMREAD_GRAYSCALE)):
        if not it.get(key):
            continue
        src = Path(it[key])
        img = cv2.imread(str(src), flag)
        if img is None:
            raise SystemExit(f"cannot read {src} - put the dataset in data/ first")
        img = cv2.resize(img, (size, size), interpolation=interp)
        if key == "mask":
            img = ((img > 127) * 255).astype("uint8")
        dst = (cache / src.relative_to(data)).with_suffix(".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        n += 1
print(f"{cat}: wrote {n} files to {cache / cat}")
