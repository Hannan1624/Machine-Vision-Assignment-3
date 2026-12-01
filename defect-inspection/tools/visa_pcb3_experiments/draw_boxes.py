"""Draw proposed PCB3 presence boxes on the golden template (2x zoom). Can be run from any folder."""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
t = np.load(Path(__file__).resolve().parents[2] / "models" / "visa_pcb3" / "template.npz")
tpl = np.clip(t["mean"], 0, 255).astype(np.uint8)

BOXES = {
    "pin_1": [74, 213, 128, 233], "pin_2": [74, 244, 128, 264], "pin_3": [74, 277, 128, 297],
    "header": [127, 202, 147, 300],
    "led_top": [160, 190, 193, 223], "led_bottom": [160, 285, 193, 318],
    "r102_top": [197, 197, 216, 238], "r102_bottom": [197, 270, 216, 312],
    "lm393": [213, 176, 276, 238], "potentiometer": [213, 245, 276, 341],
    "r101": [277, 176, 308, 205], "r103_a": [277, 208, 308, 237], "r103_b": [277, 240, 308, 269],
    "cap_1": [277, 271, 308, 301], "cap_2": [277, 303, 308, 334],
    "ir_led": [330, 179, 426, 251], "photodiode": [330, 258, 426, 334],
}
if __name__ == "__main__":
    z = 2
    img = cv2.cvtColor(cv2.resize(tpl, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    for i, (n, (x0, y0, x1, y1)) in enumerate(BOXES.items()):
        c = [(0, 0, 255), (0, 255, 0), (255, 128, 0), (0, 255, 255), (255, 0, 255)][i % 5]
        cv2.rectangle(img, (x0 * z, y0 * z), (x1 * z, y1 * z), c, 2)
        cv2.putText(img, n, (x0 * z + 2, y0 * z - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
    cv2.imwrite(str(OUT / "boxes_on_template.png"), img[250:720, 120:900])
    print("ok")
