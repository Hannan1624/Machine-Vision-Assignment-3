"""Automated tests:  python -m pytest tests   (about 15 s, no dataset needed).

They check the parts of the program that our results depend on: the image functions, the per-object
cross-validation folds, reading photos from cache/, the transistor's results on its sample photos, and the app.
The two boards are only tested when their PatchCore files are present (python tools/download_data.py).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import load_config                                   # noqa: E402

CFG = load_config(ROOT / "config.yaml")


# ---------------------------------------------------------------- image functions
def test_skeleton_length_counts_diagonals():
    from src.measure import skeleton_length
    straight = np.zeros((5, 12), bool)
    straight[2, 1:11] = True                                   # 10 px in a row: 9 steps
    diagonal = np.eye(6, dtype=bool)                           # 6 px on a diagonal: 5 steps of sqrt(2)
    assert skeleton_length(straight) == pytest.approx(9.0)
    assert skeleton_length(diagonal) == pytest.approx(5 * np.sqrt(2))


def test_deglare_removes_stripes_but_keeps_a_spot():
    from src.parts import deglare
    body = np.full((60, 40), 30.0)
    body[:, 10:14] += 80                                       # a vertical glare stripe (same down the column)
    body[25:30, 25:30] += 80                                   # a local bright spot (damage)
    out = deglare(body, np.ones_like(body, np.uint8))
    assert np.abs(out[:, 10:14]).max() < 1                     # stripe gone
    assert out[25:30, 25:30].min() > 70                        # spot kept


def test_threshold_uses_k_sigma_and_min_difference():
    from src.vision import threshold
    diff = np.zeros((20, 20), np.float32)
    diff[5, 5], diff[10, 10] = 30, 15                          # 30 > max(5*2, 20); 15 < 20
    std = np.full((20, 20), 2.0, np.float32)
    m = threshold(diff, std, np.ones((20, 20), bool), k_sigma=5, abs_min=20)
    assert m[5, 5] and not m[10, 10]


# ---------------------------------------------------------------- data and folds
def test_folds_are_per_object():
    """Adding another object must not change an object's folds (so each owner's numbers reproduce)."""
    from src.crossval import make_folds
    a = [{"category": "a", "folder": f} for f in ["good"] * 10 + ["bad"] * 10]
    b = [{"category": "b", "folder": f} for f in ["good"] * 8 + ["bad"] * 7]
    alone = make_folds(a, CFG)
    both = make_folds(a + b, CFG)
    for fa, fb in zip(alone, both):
        assert fa["test"] == [i for i in fb["test"] if i < len(a)]


def test_missing_photos_are_read_from_cache():
    from src.data import load_splits
    items = [it for it in load_splits(CFG)["test"] if it["category"] == "transistor"]
    assert len(items) == 100
    assert all(Path(it["path"]).exists() for it in items)     # from data/ or cache/


# ---------------------------------------------------------------- results
@pytest.fixture(scope="module")
def transistor():
    from src.pipeline import Inspector
    return Inspector(CFG, "transistor")


def test_transistor_damaged_case(transistor):
    res = transistor.inspect(str(ROOT / "samples" / "transistor" / "damaged_case_000.png"))
    assert res["verdict"] == "FAIL"
    d = res["defects"][0]
    assert d["name"] == "damaged_case" and "surface changed" in d["why"]
    assert d["length_mm"] == pytest.approx(1.15, abs=0.05)


@pytest.mark.parametrize("name, verdict", [("good_010.png", "PASS"), ("misplaced_003.png", "FAIL"),
                                           ("good_044.png", "FAIL")])   # good_044: a known false reject
def test_transistor_samples(transistor, name, verdict):
    assert transistor.inspect(str(ROOT / "samples" / "transistor" / name))["verdict"] == verdict


@pytest.mark.parametrize("cat", ["visa_pcb1", "visa_pcb3"])
def test_board_samples(cat):
    if not (ROOT / "models" / cat / "patchcore.pt").exists():
        pytest.skip("PatchCore file not downloaded (python tools/download_data.py --patchcore)")
    from src.selftest import recorded_verdicts
    from src.pipeline import Inspector
    try:
        insp = Inspector(CFG, cat)        # first run downloads the WideResNet-50 weights
    except OSError as e:                  # no internet (urllib errors are OSErrors)
        pytest.skip(f"could not download the CNN weights: {e}")
    recorded = recorded_verdicts(CFG)
    for p in sorted((ROOT / "samples" / cat).glob("*.png")):
        folder, number = p.stem.rsplit("_", 1)
        assert insp.inspect(str(p))["verdict"] == recorded[(cat, folder, number)], p.name


# ---------------------------------------------------------------- app
def test_app_inspects_a_photo_and_switches_method():
    from src.web import create_app
    c = create_app(CFG).test_client()
    names = [o["name"] for o in c.get("/api/objects").get_json()["objects"]]
    assert "transistor" in names
    photos = c.get("/api/photos/transistor").get_json()
    i = next(p["i"] for p in photos if p["folder"] == "damaged case" and p["name"] == "000")
    v1 = c.get(f"/api/inspect/transistor@v1_parts/{i}").get_json()
    v2 = c.get(f"/api/inspect/transistor@v2_glare/{i}").get_json()
    assert (v1["verdict"], v2["verdict"]) == ("PASS", "FAIL")  # glare dimming finds the chip
    m = c.get("/api/metrics?object=transistor").get_json()
    assert m["test"]["pf_accuracy"] == pytest.approx(0.93)
