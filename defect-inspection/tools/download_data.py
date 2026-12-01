"""Download everything the program needs that is too big to keep in the repo.

    python tools/download_data.py                 # board photos (VisA PCB1 + PCB3) and the PatchCore files
    python tools/download_data.py --patchcore     # only the PatchCore files (about 840 MB)
    python tools/download_data.py --boards        # only the board photos (VisA, about 1.8 GB download)
    python tools/download_data.py --transistor PATH   # copy the MVTec AD transistor folder or archive into data/

What it does:
  1. PatchCore files: downloads the two memory banks from the GitHub release of this repo into
     models/visa_pcb1/patchcore.pt and models/visa_pcb3/patchcore.pt.
  2. Board photos: downloads the VisA archive from Amazon's public S3 bucket (the official link from
     https://github.com/amazon-science/spot-diff) and copies PCB1 and PCB3 into the layout the program expects:
         data/visa_pcb1/pcb1/train/good, test/<defect>, ground_truth/<defect>/<photo>_mask.png
     The test photos and their folders are taken from models/splits.json, so they are exactly the photos our
     results were measured on. VisA does not split good photos into train/test; for train/good we take 200 good
     photos that are not test photos (or the list in tools/train_good/<object>.txt if it is there).
  3. Transistor: MVTec AD has to be downloaded by hand (their site asks you to accept the licence):
     https://www.mvtec.com/company/research/datasets/mvtec-ad . The transistor test photos are already in cache/,
     so you only need this for --train.

Files that are already there are skipped, so it is safe to run again after a broken download. The VisA archive
is deleted once the photos are copied out (use --keep-archive to keep it).
"""
import argparse
import io
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
RELEASE_API = "https://api.github.com/repos/Hannan1624/Machine-Vision-Assignment-3/releases/latest"
BOARDS = {"visa_pcb1": "pcb1", "visa_pcb3": "pcb3"}       # our object name -> VisA folder name
N_TRAIN_GOOD = 200


def download(url, dest):
    """Download url to dest with a progress line. Continues a partial download if dest.part exists."""
    dest = Path(dest)
    if dest.exists():
        print(f"  already downloaded: {dest.name}")
        return dest
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:          # server ignored the range: start again
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        with open(part, "ab" if have else "wb") as f:
            done = have
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r  {dest.name}: {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    part.rename(dest)
    return dest


# ---------------------------------------------------------------- PatchCore files
def get_patchcore():
    print("PatchCore files (GitHub release):")
    with urllib.request.urlopen(RELEASE_API) as r:
        assets = json.load(r).get("assets", [])
    for obj in BOARDS:
        dest = ROOT / "models" / obj / "patchcore.pt"
        if dest.exists():
            print(f"  {obj}: already there")
            continue
        asset = next((a for a in assets if obj in a["name"]), None)
        if asset is None:
            print(f"  {obj}: no file with '{obj}' in its name on the release page - download it by hand")
            continue
        tmp = download(asset["browser_download_url"], ROOT / "data" / "_download" / asset["name"])
        if tmp.suffix == ".zip":              # in case the file was uploaded zipped
            with zipfile.ZipFile(tmp) as z:
                name = next(n for n in z.namelist() if n.endswith(".pt"))
                with z.open(name) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), dest)
        print(f"  {obj}: saved {dest.relative_to(ROOT)}")


# ---------------------------------------------------------------- board photos
def wanted_files():
    """What to copy out of the VisA archive, from models/splits.json:
    {(visa_folder, 'Anomaly'|'Normal'|'Masks', file name): [destination, ...]}"""
    splits = json.load(open(ROOT / "models" / "splits.json"))
    want, used_good = {}, {o: set() for o in BOARDS}
    for it in splits["test"]:
        obj = it["category"]
        if obj not in BOARDS:
            continue
        rel = Path(*Path(it["path"].replace("\\", "/")).parts[1:])      # drop the leading "data"
        name = rel.name
        kind = "Normal" if it["folder"] == "good" else "Anomaly"
        want.setdefault((BOARDS[obj], kind, name), []).append(ROOT / "data" / rel)
        if kind == "Normal":
            used_good[obj].add(name)
        if it.get("mask"):
            mrel = Path(*Path(it["mask"].replace("\\", "/")).parts[1:])
            want.setdefault((BOARDS[obj], "Masks", Path(name).stem + ".png"), []).append(ROOT / "data" / mrel)
    return want, used_good


def member_key(name):
    """'.../pcb1/Data/Images/Normal/0001.JPG' -> ('pcb1', 'Normal', '0001.JPG'); masks -> ('pcb1', 'Masks', ...)."""
    p = Path(name).parts
    for i in range(len(p) - 3):
        if p[i] in BOARDS.values() and p[i + 1] == "Data":
            if p[i + 2] == "Images" and len(p) > i + 4:
                return p[i], p[i + 3], p[i + 4]
            if p[i + 2] == "Masks" and len(p) > i + 4:
                return p[i], "Masks", p[i + 4]
    return None


def get_boards(keep_archive=False):
    if all((ROOT / "data" / o / f / "test").is_dir() for o, f in BOARDS.items()):
        print("Board photos: already in data/")
        return
    print("Board photos (VisA, official S3 link):")
    tar_path = download(VISA_URL, ROOT / "data" / "_download" / "VisA_20220922.tar")
    want, used_good = wanted_files()
    print("  reading the archive index ...")
    with tarfile.open(tar_path) as tar:
        members = {}
        for m in tar.getmembers():
            k = member_key(m.name) if m.isfile() else None
            if k:
                members[k] = m

        # train/good: our own list if there is one, otherwise 200 good photos that are not test photos
        for obj, folder in BOARDS.items():
            listed = ROOT / "tools" / "train_good" / f"{obj}.txt"
            if listed.exists():
                names = listed.read_text().split()
            else:
                normal = sorted(n for (f, kind, n) in members if f == folder and kind == "Normal")
                names = [n for n in normal if n not in used_good[obj]][:N_TRAIN_GOOD]
            for n in names:
                want.setdefault((folder, "Normal", n), []).append(ROOT / "data" / obj / folder / "train" / "good" / n)

        missing = [k for k in want if k not in members]
        if missing:
            sys.exit(f"  {len(missing)} files were not found in the archive (e.g. {missing[0]}). "
                     "Is it the VisA_20220922.tar release?")
        for i, (k, dests) in enumerate(sorted(want.items())):
            data = tar.extractfile(members[k]).read()
            if k[1] == "Masks":               # answer key: any non-zero pixel is defect, saved as 0/255
                m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                ok, buf = cv2.imencode(".png", ((m > 0) * 255).astype(np.uint8))
                data = buf.tobytes()
            for d in dests:
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(data)
            if (i + 1) % 50 == 0 or i + 1 == len(want):
                print(f"\r  copied {i + 1} / {len(want)} files", end="", flush=True)
    print()
    for obj, folder in BOARDS.items():
        base = ROOT / "data" / obj / folder
        n_train = len(list((base / "train" / "good").glob("*")))
        n_test = len(list((base / "test").rglob("*.*")))
        print(f"  {obj}: {n_train} train/good, {n_test} test photos")
    if keep_archive:
        print(f"  Kept {tar_path} (about 1.8 GB); it can be deleted.")
    else:
        tar_path.unlink()                     # the photos are copied out, so the 1.8 GB archive is not needed
        print("  Deleted the downloaded archive (1.8 GB).")


# ---------------------------------------------------------------- transistor
def get_transistor(src):
    src = Path(src)
    dest = ROOT / "data" / "transistor"
    if (dest / "train").is_dir():
        print("Transistor: already in data/transistor")
        return
    if src.is_dir():
        inner = src if (src / "train").is_dir() else src / "transistor"
        shutil.copytree(inner, dest)
    else:                                     # transistor.tar.xz or the full mvtec_anomaly_detection.tar.xz
        with tarfile.open(src) as tar:
            members = [m for m in tar.getmembers() if "transistor/" in m.name and m.isfile()]
            for m in members:
                rel = m.name[m.name.index("transistor/") + len("transistor/"):]
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(m).read())
    print(f"Transistor: copied into {dest.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description="Download the board photos and PatchCore files.")
    ap.add_argument("--patchcore", action="store_true", help="only the PatchCore files")
    ap.add_argument("--boards", action="store_true", help="only the VisA board photos")
    ap.add_argument("--keep-archive", action="store_true", help="keep the 1.8 GB VisA archive after copying")
    ap.add_argument("--transistor", metavar="PATH", help="MVTec AD transistor folder or .tar.xz to copy into data/")
    a = ap.parse_args()
    if a.transistor:
        get_transistor(a.transistor)
        if not (a.patchcore or a.boards):
            return
    if a.patchcore or not a.boards:
        get_patchcore()
    if a.boards or not a.patchcore:
        get_boards(a.keep_archive)


if __name__ == "__main__":
    main()
