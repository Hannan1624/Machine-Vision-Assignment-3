"""Dataset access: MVTec AD folder layout, the train/val/test split, image loading."""
import json
import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def category_root(root, category):
    """Folder holding train/ test/ ground_truth/ for a category.

    Accepts data/<cat>/train, the nested layout the MVTec archives unpack to (data/<cat>/<cat>/train),
    and one inner folder with any name (e.g. data/visa_pcb1/pcb1/train).
    """
    base = Path(root) / category
    if (base / "train").is_dir():
        return base
    nested = base / category
    if (nested / "train").is_dir():
        return nested
    inner = [p for p in base.iterdir() if (p / "train").is_dir()] if base.is_dir() else []
    if len(inner) == 1:
        return inner[0]
    return base


def available_categories(root):
    """Category names that have a train/ folder under the dataset root (sorted)."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (category_root(root, p.name) / "train").is_dir())


def scan_category(root, category, cat_cfg):
    """Return (train_good_paths, test_items) for one MVTec category.

    Each test item: {category, path, folder, true_class, mask}
    `mask` is the ground-truth mask path (None for good images).
    """
    base = category_root(root, category)
    train_good = list_images(base / "train" / "good")
    items = []
    for p in list_images(base / "test" / "good"):
        items.append(dict(category=category, path=p, folder="good", true_class="good", mask=None))
    for folder, cls in cat_cfg["defects"].items():
        for p in list_images(base / "test" / folder):
            m = base / "ground_truth" / folder / f"{Path(p).stem}_mask.png"
            items.append(dict(category=category, path=p, folder=folder, true_class=cls,
                              mask=str(m) if m.exists() else None))
    return train_good, items


def make_splits(cfg, root):
    """Stratified 60/20/20 split of the MVTec *test* images, by image (rules R1 + R2).

    MVTec's train/good folder is NOT split: it is only used to build the golden template.
    """
    rng = random.Random(cfg["seed"])
    fr = cfg["split"]
    splits = {"data_root": str(root), "train": [], "val": [], "test": []}
    for cat, cat_cfg in cfg["categories"].items():
        _, items = scan_category(root, cat, cat_cfg)
        groups = {}
        for it in items:
            groups.setdefault(it["folder"], []).append(it)
        for folder in sorted(groups):
            group = sorted(groups[folder], key=lambda d: d["path"])
            rng.shuffle(group)
            n = len(group)
            n_val = max(1, round(n * fr["val"])) if n >= 3 else 0
            n_test = max(1, round(n * fr["test"])) if n >= 3 else 0
            n_train = n - n_val - n_test
            splits["train"] += group[:n_train]
            splits["val"] += group[n_train:n_train + n_val]
            splits["test"] += group[n_train + n_val:]
    return splits


def load_splits(cfg):
    """models/splits.json with every image / mask path moved to THIS computer's dataset folder.

    The file stores the paths of the computer that ran --train (e.g. C:\\Users\\...\\data\\...); they are
    re-rooted onto cfg['data_root'] so --evaluate and --gui also work after copying the project elsewhere."""
    splits = load_json(Path(cfg["models_dir"]) / "splits.json")
    if not splits:
        return splits
    old = str(splits.get("data_root", "")).replace("\\", "/").rstrip("/")
    new = Path(cfg["data_root"])

    cache = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None

    def move(p):
        if p is None:
            return None
        q = str(p).replace("\\", "/")
        if old and q.startswith(old + "/"):
            rel = q[len(old) + 1:].split("/")
            p = new.joinpath(*rel)
            # photo not in data/: use the 512x512 copy in cache/ if there is one (tools/make_cache.py)
            if cache is not None and not p.exists():
                c = cache.joinpath(*rel).with_suffix(".png")
                if c.exists():
                    return str(c)
            return str(p)
        return p

    for part in ("train", "val", "test"):
        for it in splits.get(part, []):
            it["path"], it["mask"] = move(it["path"]), move(it.get("mask"))
    splits["data_root"] = str(new)
    return splits


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def load_bgr(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path, size):
    """Ground-truth mask as a bool array (all False when there is no mask)."""
    if path is None:
        return np.zeros((size, size), bool)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros((size, size), bool)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 127
