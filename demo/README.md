# Demo

## 1. Start the app

From the `defect-inspection` folder. For the boards, run `python tools/download_data.py` once first
(the transistor works without it).

```
python main.py --gui
```

(or double-click `run_app.bat` on Windows after running `setup.bat` once). The browser opens
http://localhost:5000. If the port is busy, close any old app window or use `python main.py --gui --port 5050`.

The bar at the top picks the part (**Object**) and, for the transistor, the version of the method (**Method**).
It is shown on both tabs.

## 2. Transistor: how the method changed (Hannan)

Object: **Transistor (MVTec AD)**, tick **Show answer key** (green = answer key, dashed = our result).

**Photo damaged case/000**, go through the Method menu:

| Method | Result | Screenshot |
|---|---|---|
| v0: shared pipeline (40%) | FAIL, but 6 boxes, 4 of them false alarms. The board moves between photos so the template difference lights up everywhere | [1](screenshots/1_damaged_case_000_v0_shared_pipeline.png) |
| v1: part-based rules (90%) | PASS, missed. The glare stripes on the body hide the chip | [2](screenshots/2_damaged_case_000_v1_missed.png) |
| v2: + glare dimming (92%) | FAIL, correct: "surface changed over 1262 px (good photos up to 799 px)" | [3](screenshots/3_damaged_case_000_v2_caught.png) |
| v3: + lead joining (93%) | FAIL, correct | [4](screenshots/4_damaged_case_000_v3_final.png) |

**Photo good/042:**

| Method | Result | Screenshot |
|---|---|---|
| v2 | FAIL, wrong. A lead in shadow is measured too short | [5](screenshots/5_good_042_v2_false_reject.png) |
| v3 | PASS. Lead joining connects the piece past the shadow | [6](screenshots/6_good_042_v3_pass.png) |

**Show step** 6 (the transistor separated from the copper board by Lab colour) and 7 (which part failed):
[step 6](screenshots/7_step6.png), [step 7](screenshots/8_step7.png).

**Metrics tab:** switch Method between v0 ([40%](screenshots/9_metrics_v0.png), every good part rejected) and
v3 ([93%](screenshots/10_metrics_v3.png)). Train and test are the same for v1 to v3 because the normal ranges come
from good photos only and nothing is trained on the labels.

A failure case to show: most damaged cases are still missed (2 of 12 found), see the per-type table.

## 3. Ultrasonic board (Aroz)

Object: **Ultrasonic board (VisA PCB1)**. Needs the PCB1 photos in `data/visa_pcb1/pcb1/` and
`models/visa_pcb1/patchcore.pt`. Example: test/bent/002 (FAIL, bent pin 3.5 x 1.3 mm). Metrics tab: 99.0%.

## 4. Infrared board (Adnan)

Object: **Infrared board (VisA PCB3)**. Needs the PCB3 photos in `data/visa_pcb3/pcb3/` and
`models/visa_pcb3/patchcore.pt`. Example: test/missing/042 (FAIL, two missing capacitors). Metrics tab: 96.5%.

## Without the app

Quick check that everything works (sample photos of every object, compared with our results):

```
python main.py --selftest
```

```
python main.py --inspect samples/transistor/damaged_case_000.png --category transistor
python main.py --evaluate
```
