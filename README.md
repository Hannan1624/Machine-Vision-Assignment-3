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
| [`report/`](report/) | The final report ([PDF](report/Final_Report_Machine_Vision_Assignment_3_Group_4.pdf)) |
| [`submission/`](submission/) | The zip we submitted on Canvas (`Group4_final_submission.zip`): the report PDF and the program |
| [`Group4_install_and_run.bat`](Group4_install_and_run.bat) | Windows: download, set up and start everything with one double-click |

## Quick start

**Windows, one click:** download [`Group4_install_and_run.bat`](Group4_install_and_run.bat) and double-click it.
It downloads this project into `%USERPROFILE%\Group4`, installs the Python packages (needs Python 3.10+,
10 to 20 minutes the first time), asks whether to download the board files, runs a quick check and starts the app.

**Any system:**

```
git clone https://github.com/Hannan1624/Machine-Vision-Assignment-3.git
cd Machine-Vision-Assignment-3/defect-inspection
pip install -r requirements.txt
python tools/download_data.py
python main.py --gui
```

Then open http://localhost:5000 and pick an object at the top. On Windows you can run `setup.bat` once instead of
`pip install`, and `run_app.bat` instead of the last line.

`download_data.py` gets the parts that are too big for the repo: the two PatchCore files from the
[v1.0 release](../../releases/tag/v1.0) (about 840 MB) and the board photos from the official VisA download
(about 1.8 GB). It takes a while the first time. The transistor needs neither of these: its test photos are in
`defect-inspection/cache/`, so `python main.py --gui` works for the transistor straight after `pip install`.

The first time a board is inspected, PyTorch also downloads the pretrained WideResNet-50 weights (about 140 MB).

## Datasets and sources

- **VisA** (ultrasonic board PCB1, infrared board PCB3): Y. Zou et al., ECCV 2022, CC BY 4.0.
  Downloaded from https://github.com/amazon-science/spot-diff (archive on AWS Open Data: https://registry.opendata.aws/visa)
- **MVTec AD** (transistor): P. Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0.
  Downloaded from https://www.mvtec.com/company/research/datasets/mvtec-ad
- **PatchCore**: K. Roth et al., CVPR 2022. Its feature extractor is WideResNet-50 (Zagoruyko and Komodakis, BMVC 2016)
  pretrained on ImageNet (Deng et al., CVPR 2009), from torchvision.

The photos in `defect-inspection/cache/` are resized copies of these datasets, used here for a non-commercial
course project under the same licences. Full references are in `defect-inspection/README.md` (Credits).
