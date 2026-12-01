# Machine Vision Assignment 3 (METE 4500U, Group 4)

Defect inspection of three electronic parts with one Python program. For each photo it decides PASS or FAIL
and reports each defect's type, position and size in mm.

| Part | Dataset | Owner | PASS/FAIL (5-fold CV x 2) |
|---|---|---|---|
| Ultrasonic sensor board | VisA PCB1 | Aroz Butt | 99.0% |
| Infrared sensor board | VisA PCB3 | Adnan Hussain | 96.5% (nested CV 94.3%) |
| Transistor | MVTec AD | Muhammad Abdul Hannan | 93.0% |

## Where to go

| Folder | What is in it |
|---|---|
| [`demo/`](demo/) | **Start here for the demo**: how to run the app and what to show, with screenshots |
| [`defect-inspection/`](defect-inspection/) | The program (`main.py`), trained models, results and test photos. Full instructions in its [README](defect-inspection/README.md) |
| [`report/`](report/) | The report (PDF) and its LaTeX source |

## Quick start

```
cd defect-inspection
pip install -r requirements.txt
python main.py --gui
```

Then open http://localhost:5000 and pick **Transistor (MVTec AD)**. The transistor test photos are included
(`defect-inspection/cache/`), so it runs without downloading anything. On Windows you can use `setup.bat` once and
then `run_app.bat`.

The two boards also need their PatchCore files (about 400 MB each, too big for GitHub). They are attached to the
[Releases](../../releases) page: put them in `defect-inspection/models/visa_pcb1/patchcore.pt` and
`defect-inspection/models/visa_pcb3/patchcore.pt`.

## Datasets

- VisA (both boards): Y. Zou et al., ECCV 2022, CC BY 4.0. https://github.com/amazon-science/spot-diff
- MVTec AD (transistor): P. Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0. https://www.mvtec.com/company/research/datasets/mvtec-ad

The photos in `defect-inspection/cache/` are resized copies of these datasets, used here for a non-commercial
course project under the same licences.
