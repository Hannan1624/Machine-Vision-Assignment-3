# Defect Inspection of Three Electronic Parts (METE 4500U, Assignment 3, Group 4)

One program (`main.py`) inspects photos of three parts. For each photo it decides **PASS or FAIL**, reports every
defect's type, position and size in mm, and scores itself against the dataset's answer key.

| Object (`--category`) | Part | Owner | Method | PASS/FAIL (5-fold x 2 CV) |
|---|---|---|---|---|
| `visa_pcb1` | Ultrasonic sensor board (VisA PCB1) | Aroz Butt | shared pipeline (stage 1) | 99.0% |
| `visa_pcb3` | Infrared obstacle-sensor board (VisA PCB3) | Adnan Hussain | shared pipeline + PCB3 switches (stage 2) | 96.5% (nested 94.3%) |
| `transistor` | Through-hole transistor (MVTec AD) | Muhammad Abdul Hannan | part-based inspection (stage 3) | 93.0% |

Each object is one entry under `categories:` in `config.yaml`. Code changes made for one object are switched on
only in that object's entry, so the other objects are not affected.

---

## 1. Install (once)

You need Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## 2. Datasets

**Quickest way: one command.** After installing (section 1), run from this folder:

```bash
python tools/download_data.py
```

It downloads the two PatchCore files from the GitHub release (about 840 MB) and the VisA photos from Amazon's
official link (about 1.8 GB), and puts the PCB1 and PCB3 photos into the folders below. Files already there are
skipped, so it can be run again if the download stops. Use `--patchcore` or `--boards` to do only one part.
The transistor photos are already included (`cache/transistor`). The full MVTec AD transistor set is only needed for
`--train`; download it from the MVTec site and run `python tools/download_data.py --transistor PATH`.

The test photos are taken from the list in `models/splits.json`, so they are exactly the photos our results were
measured on. The 200 train/good photos are good photos that are not test photos; they are only used by `--train`,
and may not be the same 200 that Aroz and Adnan used, so a re-trained board can score slightly differently.

**By hand:**

The photos are **not** in the zip (too large); `samples/` has 7 photos per object, enough to run `--inspect` and
the app's Metrics tab. The full datasets are public:

- **VisA** (PCB1 and PCB3): https://github.com/amazon-science/spot-diff (CC BY 4.0)
- **MVTec AD** (transistor): https://www.mvtec.com/company/research/datasets/mvtec-ad (CC BY-NC-SA 4.0)
 Put each dataset under `data/` exactly like this. Folder names
must match, because they are the keys under `defects:` in `config.yaml`:

```
data/
├── visa_pcb1/pcb1/                          ultrasonic board (VisA PCB1), 1404x1070 JPG
│   ├── train/good/                          200 good boards (golden template + PatchCore bank)
│   ├── test/good, bent, melt, missing, scratch, combined          100 good + 100 bad
│   └── ground_truth/bent, melt, missing, scratch, combined/<photo>_mask.png
├── visa_pcb3/pcb3/                          infrared board (VisA PCB3), 1562x960 JPG
│   ├── train/good/                          200 good boards
│   ├── test/good, bent, melt, missing, scratch, combined          100 good + 100 bad
│   └── ground_truth/bent, melt, missing, scratch, combined/<photo>_mask.png
└── transistor/                              MVTec AD transistor, 1024x1024 PNG
    ├── train/good/                          213 good parts
    ├── test/good, bent_lead, cut_lead, damaged_case, misplaced    60 good + 40 bad
    └── ground_truth/bent_lead, cut_lead, damaged_case, misplaced/<photo>_mask.png
```

Masks are named `<photo stem>_mask.png` (for example `test/bent/002.JPG` uses `ground_truth/bent/002_mask.png`).
The two VisA boards were converted from VisA's own layout: the 100 anomaly photos (`Data/Images/Anomaly`,
000 to 099) were sorted into `bent`, `melt`, `missing`, `scratch` and `combined` (more than one type) using the labels
in `image_anno.csv`; the masks (`Data/Masks/Anomaly`) were renamed `<photo>_mask.png` and saved as 0/255 PNGs; and
300 of the normal photos (`Data/Images/Normal`) were taken, 200 for `train/good` and 100 for `test/good`, with no
overlap. The transistor is used as MVTec AD ships it.

**Transistor photos are included** as a cache: `cache/transistor/` holds the 100 labelled test photos and their
answer-key masks, already resized to 512x512 (lossless PNG, 33 MB). The program resizes every photo to 512x512 anyway,
so results from the cache are identical to the full dataset (checked: `--evaluate` gives exactly the same numbers).
When a photo is not in `data/`, it is read from `cache/`, so the transistor runs in the app and with `--evaluate` with
no download. `--train` still needs the full dataset (it uses the 213 good training photos). To make a cache for
another object: `python tools/make_cache.py <object>` with its photos in `data/`.

**You only need the photos of the object you are running.** An object whose photos are not on the computer is
skipped by `--evaluate` (its last results are kept) and `--train` (its photo list in `models/splits.json` is kept),
and the app shows its Metrics tab but says its photos are missing on the Inspect tab.

**PatchCore banks are not included** (about 400 MB each, too big for GitHub). Download them from the Releases page
of https://github.com/Hannan1624/Machine-Vision-Assignment-3 or from the group's shared folder:

**https://drive.google.com/drive/folders/1Pme0yuqGXRolSUl3AthlrVOFTMDMjq1W**

and put each file here (keep the name `patchcore.pt`):

```
models/visa_pcb1/patchcore.pt     <- Group4_patchcore/visa_pcb1/patchcore.pt
models/visa_pcb3/patchcore.pt     <- Group4_patchcore/visa_pcb3/patchcore.pt
```

With the banks in place, the board samples in `samples/` run straight away (no dataset needed). The first run
downloads the pretrained WideResNet-50 weights (about 140 MB, needs internet once). Without the download, run
`python main.py --train --category visa_pcb1` (or `visa_pcb3`) with that board's photos in place to rebuild the
bank (10 to 15 minutes on a CPU).
The transistor does not use PatchCore and runs straight away.

## 3. Run

```bash
python main.py --train --category visa_pcb1   # template + PatchCore bank + classifier for one object
python main.py --evaluate                     # 5-fold x 2 cross-validation of every object here -> results/
python main.py --gui                          # browser app: pick the object at the top
```

If `--gui` says the port is busy (an older copy of the app is still open), close it or use
`python main.py --gui --port 5050`.

When some objects are skipped because their photos are not on the computer, `--evaluate` writes the overview charts
for the objects it did run to `results/figures/<object>/`, so the top-level charts are not overwritten.

Each object always gets the same folds (they are made per object with a fixed seed), so the numbers in the report
can be reproduced by each owner on their own computer.

To check that everything works on a new computer (about 5 s for the transistor, 10 s per board):

```bash
python main.py --selftest
```

It inspects the sample photos of every object and checks that each verdict matches our recorded results
(`results/per_image.csv`). `samples/transistor/good_044.png` is one of the 4 good transistors our method wrongly
rejects, so it is listed as a known failure (useful to show in the demo).

Automated tests (about 15 s, no dataset needed; board tests run once their PatchCore files are downloaded):

```bash
pip install pytest
python -m pytest tests
```

They check the image functions (skeleton length, glare dimming, threshold), the per-object folds, reading photos
from `cache/`, the transistor's results on its samples, and the app (including the v1 to v2 Method switch).

To inspect a single photo from the command line (sample photos are in `samples/<object>/`):

```bash
python main.py --inspect samples/transistor/cut_lead_002.png --category transistor
python main.py --inspect data/visa_pcb1/pcb1/test/bent/002.JPG --category visa_pcb1
python main.py --inspect data/visa_pcb3/pcb3/test/missing/042.JPG --category visa_pcb3
```

## The app (`--gui`)

- **Inspect tab:** choose the object and a photo and press **Inspect**. Tick **Show answer key** to draw the answer
  key as solid green boxes next to our dashed boxes. It shows PASS/FAIL, whether that was correct, and a table of the defects found (type, length, width, area, real or false alarm). The **Show step** menu displays the image after each of the 10 pipeline steps.
- **Metrics tab:** training vs test accuracy table, PASS/FAIL confusion matrix (TP/FP/FN/TN, precision, recall, F1), results for each defect type, a naming confusion matrix, and bar charts. It reads `results/metrics.json`, so it updates after each `--evaluate`.

---

### Method menu (transistor): compare the versions on the same photo

When **Transistor** is chosen, a **Method** menu appears next to it. It switches between the saved versions of the
transistor method (each has its own saved model in `models/transistor_v*/` and its own results in
`results/transistor_v*/`, so nothing is retrained). The photo on screen is re-inspected with the chosen version, and
the Metrics tab shows that version's cross-validation results.

| Method | PASS/FAIL | What changed |
|---|---|---|
| v0: shared pipeline | 40% | template difference + classifier, as for the boards: every good part is rejected |
| v1: part-based rules | 90% | measure the body and leads, compare with ranges from good parts |
| v2: + glare dimming | 92% | remove the glare stripes on the body before checking it for damage |
| v3: + lead joining, final (default) | 93% | join lead pieces split by a shadow |
| v3 SVM: trained on labels | 90% | same measurements, but an SVM trained on the labelled photos decides |

Good photos for the demo (tick **Show answer key**):
- **damaged case/000**: v0 FAIL with 6 boxes all over the part, v1 **PASS (missed**: the glare hides the chip),
  v2 and v3 **FAIL, correct** ("surface changed over 1262 px, good photos up to 799 px").
- **good/042**: v2 wrongly FAILs it (a lead in shadow looks too short), v3 **PASSes** it (lead joining).
- any **good** photo: v0 FAILs it (the moving board lights up everywhere), v1 to v3 PASS.

The list is `categories: transistor: versions:` in `config.yaml`; the other objects have no Method menu.

## How it works (steps 1–10)

| Step | What | File |
|---|---|---|
| A | Golden template = mean + spread of the good boards in `train/good` | `src/pipeline.py` |
| 1–3 | Grayscale, 512 × 512, contrast stretch, median filter | `src/vision.py` |
| 4 | SIFT + RANSAC alignment to the golden board | `src/vision.py` |
| 5 | Difference: \|image − golden\| in units of normal spread, **plus** PatchCore (pretrained WideResNet-50 features compared with good boards, no training on our labels) | `src/vision.py`, `src/deep.py` |
| 5c | Presence check of the 4 pins, the 2 transducers and the crystal: is each part there, bent or missing? | `src/pipeline.py` |
| 6–7 | Threshold, then opening/closing and dropping small blobs | `src/vision.py` |
| 8 | Measure each blob: length, width, area (mm), shape and strength features | `src/measure.py`, `src/pipeline.py` |
| 9 | Two-stage SVM: (1) defect or noise, (2) which defect | `src/classify.py` |
| 10 | Compare each defect with the spec in `config.yaml` → PASS / FAIL | `src/classify.py` |

**Testing (no data leakage).** Steps 1–8 learn only from `train/good`. The step-9 classifier is the only part trained on labelled photos, so it is scored with 5-fold cross-validation repeated twice: it is trained on 4/5 of the 200 labelled photos and tested on the other 1/5. Every photo is a test photo once per repeat. Train and test scores are reported side by side to show over- or under-fitting (`src/crossval.py`).

## Transistor (`transistor`): part-based inspection

The same program also inspects the **MVTec AD transistor** (`data/transistor/`, 213 good training photos;
test: 60 good + 10 each of bent lead, cut lead, damaged case, misplaced). Download the `transistor` category
from https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads and unpack it into `data/`.

```bash
# straight away, with the trained model in models/transistor and the sample photos in samples/transistor:
python main.py --inspect samples/transistor/cut_lead_002.png --category transistor
# with the dataset in data/transistor:
python main.py --train --category transistor      # ~1.5 min
python main.py --evaluate                         # ~1 min; one results section per object
python main.py --gui                              # choose the object at the top of the Inspect tab
```

`--inspect` prints a reason for every defect, e.g. `lead 1: lead0_tip_dx -1.88 mm (normal -2.93..-1.92)`;
the app shows the same in a "Why" column, and each pipeline step's explanation under the image.
`models/splits.json` may hold paths from the computer that ran `--train`; they are moved onto this
computer's `data/` folder automatically.

**Why a different method.** With the shared pipeline (template difference), every good transistor was
rejected: the perforated board behind the part shifts from photo to photo, so its holes light up as
"defects", and SIFT matches the wrong holes because they all look alike. So for the transistor the image is
split into **parts and each part is measured** (`src/parts.py`, switch `parts.enabled` in `config.yaml`):

| Step | What | Course technique |
|---|---|---|
| A | Foreground / background: board = orange (high Lab chroma), transistor = colourless | colour spaces, thresholding |
| B | Body = big colourless block (61 x 61 opening removes holes, gaps, leads); leads = brighter colourless strips starting at the body | morphology, connected components |
| C | Body: centre, angle, size (minAreaRect), solidity, fill, and surface vs a body template **after dimming the glare** (the body reflects the lights as vertical stripes that move between photos; each column's median brightness is subtracted). Each lead: length along its skeleton, width, root and tip position, direction | shape measurement, skeleton, line fitting, background estimation + subtraction |
| D | Normal range of every measurement from the **good training photos only**: median +- (furthest good value + 20%) | statistics (median / MAD) |
| E | Rules: no body / moved / turned / leads above body -> misplaced; outline or surface -> damaged case; lead missing or short and straight -> cut lead; other lead change -> bent lead | decision rules |

No defect photo is used to build or tune it, so all 100 test photos are unseen (train and test scores in
the cross-validation report are identical because there is no trained classifier).
Set `parts: enabled: false` under `transistor` to run the shared baseline instead.

**Results (100 test photos, 5-fold x 2):**

| | Shared baseline (v0) | Part-based v1 | v2 (+ glare dimming) | **v3 (+ join broken leads)** |
|---|---|---|---|---|
| PASS/FAIL accuracy | 40% | 90% | 92% | **93%** |
| Bad transistors rejected | 40/40 | 33/40 | 35/40 | 35/40 |
| &nbsp;&nbsp;damaged case rejected | 10/10 | 6/10 | 8/10 | 8/10 |
| Good transistors passed | 0/60 | 57/60 | 57/60 | **58/60** |
| False alarms per 100 photos | 690 | 16 | 16 | **13** |
| Defects found (coverage rule) | 67% | 50% | 55% | 55% |
| Precision | 4% | 59% | 60% | **65%** |
| Found and named right | 48% | 41% | 43% | 43% |
| Rejected for the right reason | 69% | 53% | 58% | 58% |
| Time per photo | 0.14 s | 0.17 s | 0.16 s | 0.19 s |

v3: a shadow across a lead splits it in two; a bright colourless piece within 25 px of a lead and further
from the body is now joined to it. On the good training photos this changed nothing (same 213/213, same
normal ranges); it was motivated by a good test photo that failed in v2 for this reason.

Glare dimming, measured on good training photos only: the normal spread inside the body halved, and the
largest false "changed area" on a held-out good photo fell from 2711 px to 268 px, so the damage limit could
be ~5x tighter (4362 -> 799 px).

**Tried and rejected:** hysteresis thresholding to recover the shadowed lower part of each lead. On the good
training photos the darker pixels leaked into holes and strip gaps (lead-length spread 16 -> 79 px), so it
was dropped before touching the test set.

**Same method under four testing rules** (`python main.py --ladder --category transistor`, same folds):

| Approach | Uses defect labels? | Settings chosen on | PASS/FAIL | Bad rejected | Good passed | Precision |
|---|---|---|---|---|---|---|
| 1 Unseen: rules from good photos | no | - | **93%** | 70/80 | 116/120 | 65% |
| 2 Seen: SVM on labelled photos (C = 1) | yes | fixed | 90% | 68/80 | 112/120 | 64% |
| 3 Tuned on the test photos (optimistic) | rules / SVM | test photos | 93% / 90% | | | |
| 4 Tuned properly (nested CV) | rules / SVM | each fold's training photos | 91% / 90% | | | |

(counts are over 2 repeats of 100 photos.) Learning from only 10 defect photos per type did not beat rules
learned from 213 good photos (the SVM scores 93% on its own training photos and 90% on unseen ones). The
default settings happened to be the best ones, so tuning on the test did not inflate the score here; picking
the tolerance honestly (nested) gives 91%. Tolerance 0-50% stays within 90-93%, so the method is not fragile.
Set `parts: supervised: true` under `transistor` to use the SVM version.

**Limitations (honest):** 5 of 40 defective transistors still pass (2 bent, 1 cut, 2 damaged) and 2 of 60
good ones fail (a lead in shadow measures too thin). The verdict is often right for the wrong reason
(right-reason rejects 58%), e.g. a neighbouring lead is flagged instead of the cut one; cut and bent leads are
sometimes confused. Defect SIZE is not reliable (69% length error): the method measures parts, not defect
outlines. With 40 defective photos, one photo = 2.5 points. The test set was scored four times (baseline,
v1, v2, v3); all thresholds come from good training photos, but the v3 change was prompted by a v2 failure
case, so the final number is slightly optimistic. Lead length is noisy
because the lower part of each lead is in shadow. Bend angle and "lead ends in a hole" are measured but not
used: on good parts they vary too much. Example outputs: `results/figures/parts_examples.jpg`.

## Every version, reproducible (`configs/`)

Each row of the report's transistor table has its own config file. Each writes to its own `models/<name>/` and
`results/<name>/`, so they never overwrite each other or the main version:

| File | Version |
|---|---|
| `configs/transistor_v0_baseline.yaml` | shared pipeline on the transistor (template difference + classifier) |
| `configs/transistor_v1_parts.yaml` | part-based rules (no glare dimming, no lead joining) |
| `configs/transistor_v2_glare.yaml` | + glare dimming |
| `config.yaml` (main) | v3: + joining leads split by a shadow (the final version) |
| `configs/transistor_v3_supervised.yaml` | v3 measurements, an SVM trained on labelled photos decides |

```bash
python main.py --config configs/transistor_v1_parts.yaml --train --category transistor
python main.py --config configs/transistor_v1_parts.yaml --evaluate
```

## Infrared board (`visa_pcb3`): what was added for it

The shared pipeline was retrained on PCB3 with a new template, PatchCore bank and SVM. These switches in
`presence:` were added to the code. Each one defaults to the old behaviour and is turned on only in the `visa_pcb3`
entry:

| Switch | PCB3 value | What it does |
|---|---|---|
| `strong_z` | 6 | any flagged fixed part counts as missing (a missing SMD part leaves its pads, so its match drops only 6 to 8 spreads) |
| `weak_sure` | false | blobs on weakly flagged parts can still be called noise (stopped melt false alarms) |
| `name_blobs_on_parts` | true | a flagged part with a defect blob on it is named by the SVM instead of "missing" (naming 66.5% -> 76.9%) |
| `pin_base_side` | (bottom) | side of a pin box where the pin leaves the board; added for sideways pins |
| `bent_rule` | (base) | `outside` = bent if the part reappears next to its box. Tried, not used |

Also tried and not used: hysteresis on the PatchCore map (`patchcore.low_threshold`). Detection settings were chosen
by nested cross-validation (PatchCore threshold 2.7, minimum area 80 px, closing 11). See the comments in `config.yaml`.

## Adding another object

1. Put its photos in `data/<name>/` in the layout above.
2. Copy an entry under `categories:` in `config.yaml`, rename it, and change `defects:`, `mm_per_px` and the
   `presence: components:` boxes (or `enabled: false`).
3. `python main.py --train --category <name>`, then `--evaluate` and `--gui`.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `metrics.json` | `per_object`: test, train and final-model scores for each object (the app reads this) |
| `per_image.csv` | One row per photo: verdict, caught / missed / false alarms |
| `defects.csv` | One row per reported defect: type, size, position, outcome |
| `figures/*.png` | Scoreboard, results per type, measured vs true length (`figures/visa_pcb1/`, `figures/visa_pcb3/`: each board's own run) |

## Settings (`config.yaml`)

- **`mm_per_px`:** pixel-to-mm scale. This is an **assumption**, because VisA gives no scale.
- **`spec`:** PASS/FAIL limits for each defect type.
- **`classifier`, `detect`, `presence`:** chosen with cross-validation; the comments explain each choice.

After changing anything, run `--train` and `--evaluate` again.

## Project files

```
main.py            entry point (--train / --evaluate / --gui / --inspect)
config.yaml        all settings
requirements.txt   Python packages
src/               pipeline (vision, measure, classify, pipeline, deep, parts), training, evaluation, cross-validation
src/parts.py       part-based inspection (transistor): colour split, parts, measurements, normal ranges, rules
samples/           a few photos per object to run --inspect without the full dataset
src/web.py + src/webui/index.html   the browser app
models/<object>/  trained model per object (template, classifier, chosen settings; PatchCore bank after --train)
models/splits.json every object's labelled photos and cross-validation folds
results/           latest evaluation (all three objects)
data/              datasets (not included, see section 2)
```

## Credits

Datasets (where we got them):
- **MVTec AD** (transistor): P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *"MVTec AD: A comprehensive real-world
  dataset for unsupervised anomaly detection,"* CVPR 2019. CC BY-NC-SA 4.0.
  Downloaded from https://www.mvtec.com/company/research/datasets/mvtec-ad (transistor category).
- **VisA** (PCB1 ultrasonic board, PCB3 infrared board): Y. Zou, J. Jeong, L. Pemula, D. Zhang, O. Dabeer,
  *"SPot-the-Difference self-supervised pre-training for anomaly detection and segmentation,"* ECCV 2022. CC BY 4.0.
  Downloaded from https://github.com/amazon-science/spot-diff (archive
  `s3://amazon-visual-anomaly/VisA_20220922.tar`, also listed at https://registry.opendata.aws/visa).

PatchCore and the network it uses:
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler, *"Towards total recall in industrial anomaly
  detection,"* CVPR 2022 (PatchCore).
- S. Zagoruyko, N. Komodakis, *"Wide residual networks,"* BMVC 2016 (the WideResNet-50 feature extractor).
- J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei, *"ImageNet: A large-scale hierarchical image database,"*
  CVPR 2009 (the network's pretraining data; weights from torchvision, `IMAGENET1K_V1`).

Other methods and software:
- D. G. Lowe, *"Distinctive image features from scale-invariant keypoints,"* IJCV 2004 (SIFT);
  M. A. Fischler, R. C. Bolles, *"Random sample consensus,"* Comm. ACM 1981 (RANSAC).
- Libraries: OpenCV, scikit-image, scikit-learn, PyTorch/torchvision, NumPy, SciPy, Matplotlib, Flask.
- AI assistance: list it in the report as the course outline requires.
