"""Map PCB3 answer-key masks onto the golden template to see where each defect type sits.

Run from the defect-inspection folder:  python <this file>
Writes PNGs to the scratchpad folder next to this script.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(__file__).resolve().parents[2]   # the project folder (with main.py)
sys.path.insert(0, str(PROJ))
OUT = Path(__file__).resolve().parent

from main import load_config                       # noqa: E402
from src.data import load_bgr, load_mask           # noqa: E402
from src.pipeline import Inspector                 # noqa: E402

cfg = load_config(str(PROJ / "config.yaml"))
insp = Inspector(cfg, "visa_pcb3")
size = cfg["image_size"]
root = PROJ / "data" / "visa_pcb3" / "pcb3"
tpl = np.clip(insp.mean, 0, 255).astype(np.uint8)


def grid(img, step=32):
    g = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    g = cv2.resize(g, (size * 2, size * 2), interpolation=cv2.INTER_NEAREST)
    for v in range(0, size, step):
        c = (0, 255, 255) if v % 128 == 0 else (90, 90, 90)
        cv2.line(g, (v * 2, 0), (v * 2, size * 2), c, 1)
        cv2.line(g, (0, v * 2), (size * 2, v * 2), c, 1)
        cv2.putText(g, str(v), (v * 2 + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(g, str(v), (2, v * 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return g


cv2.imwrite(str(OUT / "template_grid.png"), grid(tpl))

colors = {"missing": (0, 0, 255), "bent": (255, 0, 255), "combined": (0, 165, 255),
          "melt": (0, 255, 0), "scratch": (255, 128, 0)}
overlay = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
boxes = {}
for folder, col in colors.items():
    heat = np.zeros((size, size), np.float32)
    for img in sorted((root / "test" / folder).glob("*.JPG")):
        mask = root / "ground_truth" / folder / f"{img.stem}_mask.png"
        prep = insp.prepare(load_bgr(img, size))
        gt = insp.aligner.warp_mask(load_mask(mask, size), prep["M"]).astype(bool)
        heat += gt
        if gt.any():
            ys, xs = np.nonzero(gt)
            boxes.setdefault(folder, []).append((img.stem, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        if folder in ("missing", "bent"):
            a = cv2.cvtColor(prep["aligned"], cv2.COLOR_GRAY2BGR)
            cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(a, cnts, -1, (0, 0, 255), 1)
            cv2.imwrite(str(OUT / f"aligned_{folder}_{img.stem}.png"), a)
    overlay[heat > 0] = (0.5 * overlay[heat > 0] + 0.5 * np.array(col)).astype(np.uint8)

cv2.imwrite(str(OUT / "defects_on_template.png"), grid(overlay))
for folder, bs in boxes.items():
    print(f"== {folder} ({len(bs)} photos with a mask)")
    for b in bs:
        print("   ", b)
