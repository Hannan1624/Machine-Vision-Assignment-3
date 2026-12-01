"""The full inspection (steps 1-10) for one image, plus building the golden template (Phase A).

Steps and the lectures they come from:
  1-3  grey, contrast stretch, median filter            vision.py (Lectures 2, 3, 4)
  4    SIFT + RANSAC alignment                          vision.py (Lectures 10, 12)
  5    subtraction from the golden template (mean and spread of the good parts = background model, L2, L16),
       PatchCore map (deep.py, pretrained CNN as a feature extractor, L14) and presence check (NCC, L9, L16)
  6-7  threshold and morphology                         vision.py (Lectures 3, 6)
  8    measure each blob                                measure.py (Lecture 6)
  9-10 name the blobs with an SVM, PASS/FAIL            classify.py (Lecture 13)
For the transistor, steps 6-9 are replaced by the part-based method in parts.py (parts.enabled).
"""
import random
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from skimage.measure import regionprops

from . import vision
from .classify import decide, name_blobs
from .data import load_bgr, load_json, load_mask, save_json, scan_category
from .measure import _region_to_blob, blobs_from_mask, group_fragments, measure_blobs


def category_dir(cfg, category):
    """Folder with one object's trained files (models/<object>/)."""
    return Path(cfg["models_dir"]) / category


def category_cfg(cfg, category):
    """cfg with this category's own `align:` / `preprocess:` / `detect:` / `edges:` / `presence:` overrides applied."""
    cat = cfg["categories"][category]
    out = dict(cfg)
    for key in ("align", "preprocess", "detect", "edges", "presence", "patchcore", "report", "classifier", "parts"):
        if isinstance(cat.get(key), dict):
            out[key] = dict(cfg[key], **cat[key])
    return out


def default_params(cfg):
    d = cfg["detect"]
    return {"k_sigma": d["k_sigma"], "hysteresis_low": d["hysteresis_low"], "open_ksize": d["open_ksize"],
            "min_area_px": d["min_area_px"], "close_ksize": d["close_ksize"], "k": cfg["classifier"]["k"],
            "presence_k": cfg["presence"]["k"], "pc_threshold": cfg["patchcore"]["threshold"]}


def uses_patchcore(cfg):
    return cfg["detect"].get("method", "classical") in ("patchcore", "both")


def components(cfg):
    """Presence-check regions as [(name, (x0, y0, x1, y1)), ...] in template pixels ([] when off)."""
    p = cfg["presence"]
    if not p["enabled"]:
        return []
    return [(name, tuple(int(v) for v in box)) for name, box in (p.get("components") or {}).items()]


# ---------------------------------------------------------------- Phase A
def build_template(cfg, category, log=print):
    """Average the good parts into a golden image (mean) and a normal-spread map (std)."""
    cfg = category_cfg(cfg, category)
    root = cfg["data_root"]
    train_good, _ = scan_category(root, category, cfg["categories"][category])
    if not train_good:
        raise FileNotFoundError(f"No images in {root}/{category}/train/good")
    paths = list(train_good)
    random.Random(cfg["seed"]).shuffle(paths)
    n = cfg["template"]["n_good_images"]
    paths = paths[:n] if n else paths              # 0 = use every good image
    size = cfg["image_size"]
    imgs = [vision.preprocess(load_bgr(p, size), cfg)["median"] for p in paths]

    e = cfg["edges"]
    k3 = np.ones((3, 3), np.uint8)                 # +-1 px tolerance when counting edges
    reference = imgs[0]
    for pass_no in (1, 2):               # pass 2 re-aligns everything to the pass-1 average
        aligner = vision.Aligner(reference, cfg)
        stack, n_ok = [], 0
        edge_count = np.zeros(reference.shape, np.int32)
        for im in imgs:
            M, info = aligner.estimate(im)
            n_ok += info["ok"]
            warped = aligner.warp(im, M)
            stack.append(warped.astype(np.float32))
            if pass_no == 2:                       # stable edges from the final alignment
                edges = vision.canny_auto(warped, e["blur_sigma"]).astype(np.uint8)
                edge_count += cv2.dilate(edges, k3)
        stack = np.stack(stack)
        mean = stack.mean(axis=0)
        reference = np.clip(mean, 0, 255).astype(np.uint8)
        log(f"  [{category}] template pass {pass_no}: {n_ok}/{len(imgs)} good images aligned")

    std = stack.std(axis=0)
    b = int(cfg["template"]["std_blur"])
    if b > 1:
        std = cv2.GaussianBlur(std, (b, b), 0)
    std = np.maximum(std, cfg["template"]["min_std"])
    stable = vision.stable_edges(edge_count, len(imgs), e["min_stable"])
    if e["enabled"]:
        log(f"  [{category}] stable template edges: {int(stable.sum())} px "
            f"(edge in >= {e['min_stable']:.0%} of good images)")

    # presence check: how well each component region of every good part matches the golden part
    comps = components(cfg)
    names = np.array([c[0] for c in comps], dtype=str)
    p_mu = p_sd = np.zeros(0, np.float32)
    if comps:
        search, min_sd = cfg["presence"]["search_px"], cfg["presence"]["min_sd"]
        scores = np.array([[vision.presence_score(np.clip(im, 0, 255).astype(np.uint8), reference, box, search)
                            for _, box in comps] for im in stack])
        p_mu, p_sd = scores.mean(axis=0), np.maximum(scores.std(axis=0), min_sd)
        for (name, _), m_, s_, lo in zip(comps, p_mu, p_sd, scores.min(axis=0)):
            log(f"  [{category}] presence '{name}': good parts match {m_:.3f} +- {s_:.3f} (worst {lo:.3f})")

    out = category_dir(cfg, category)
    out.mkdir(parents=True, exist_ok=True)

    if uses_patchcore(cfg):              # step-5 deep features: memory bank of good parts
        from .deep import PatchCore, model_path
        nb = int(cfg["patchcore"]["bank_images"]) or len(paths)
        pick = list(range(0, len(paths), max(1, len(paths) // nb)))[:nb]
        log(f"  [{category}] patchcore: features of {len(pick)} good parts (pretrained WideResNet-50) ...")
        # align to the FINAL template, exactly as the Inspector will align a new part
        final = vision.Aligner(reference, cfg)
        pc = PatchCore(cfg)
        pc.fit([load_bgr(paths[i], size) for i in pick], [final.estimate(imgs[i])[0] for i in pick], log)
        pc.save(model_path(out))

    if cfg["parts"]["enabled"]:          # part-based inspection: learn the parts' normal ranges from train/good
        from .parts import PartModel
        log(f"  [{category}] parts: measuring body + leads on {len(paths)} good parts ...")
        pm = PartModel(cfg).fit([load_bgr(p, size) for p in paths], cfg["categories"][category]["mm_per_px"], log)
        pm.save(out / "parts.npz")

    np.savez_compressed(out / "template.npz", mean=mean.astype(np.float32), std=std.astype(np.float32),
                        edges=stable, presence_names=names, presence_mu=np.float32(p_mu),
                        presence_sd=np.float32(p_sd))
    return mean, std


# ---------------------------------------------------------------- Phase B
class Inspector:
    """Runs steps 1-10 on images of one category using the frozen settings."""

    def __init__(self, cfg, category):
        cfg = category_cfg(cfg, category)
        self.cfg = cfg
        self.category = category
        d = category_dir(cfg, category)
        t = np.load(d / "template.npz")
        self.mean, self.std = t["mean"], t["std"]
        self.edges = t["edges"] if "edges" in t.files else None
        if cfg["edges"]["enabled"] and self.edges is None:
            raise RuntimeError(f"{d / 'template.npz'} has no stable edges; run `python main.py --train` again")
        self.components = components(cfg)
        if self.components:
            saved = list(t["presence_names"]) if "presence_names" in t.files else []
            if saved != [c[0] for c in self.components]:
                raise RuntimeError(f"presence components in config.yaml changed since {d / 'template.npz'} "
                                   "was built; run `python main.py --train` again")
            self.p_mu, self.p_sd = t["presence_mu"], t["presence_sd"]
        self.method = cfg["detect"].get("method", "classical")
        self.pc = None
        if uses_patchcore(cfg):
            from .deep import PatchCore, model_path
            if not model_path(d).exists():
                raise RuntimeError(f"{model_path(d)} missing (detect.method: {self.method}); "
                                   "run `python main.py --train` again")
            self.pc = PatchCore(cfg).load(model_path(d))
        self.parts = None
        if cfg["parts"]["enabled"]:                                 # part-based inspection (src/parts.py)
            from .parts import PartModel
            if not (d / "parts.npz").exists():
                raise RuntimeError(f"{d / 'parts.npz'} missing (parts.enabled); run `python main.py --train` again")
            self.parts = PartModel(cfg).load(d / "parts.npz")
        self.template_u8 = np.clip(self.mean, 0, 255).astype(np.uint8)
        self.aligner = vision.Aligner(np.clip(self.mean, 0, 255).astype(np.uint8), cfg)
        self.params = default_params(cfg)
        tuned = load_json(d / "tuned.json", {})
        self.params.update(tuned.get("chosen", {}))
        self.features = tuned.get("classifier", {}).get("features", "shape")
        model_path = d / "knn.joblib"              # the step-9 classifier (kNN or SVM; name kept for old models)
        self.model = joblib.load(model_path) if model_path.exists() else None
        self.mm = cfg["categories"][category]["mm_per_px"]
        self.allowed = sorted(set(cfg["categories"][category]["defects"].values()))

    # steps 1-5 (shared by tuning, training and inspection)
    def prepare(self, bgr):
        pre = vision.preprocess(bgr, self.cfg)
        M, info = self.aligner.estimate(pre["median"])
        info.update(vision.describe_transform(M))
        aligned = self.aligner.warp(pre["median"], M)
        valid = self.aligner.valid_region(M)
        diff = vision.difference(aligned, self.mean)
        out = {"pre": pre, "M": M, "align": info, "aligned": aligned, "valid": valid, "diff": diff}
        if self.pc is not None:                                     # step 5b: deep-feature anomaly map
            out["pc_map"] = self.pc.anomaly_map(bgr, M)
        if self.parts is not None:                                  # part-based: needs the colour photo
            out["bgr"] = bgr
        e = self.cfg["edges"]
        if e["enabled"]:                                            # step 5b: edge comparison
            out["edge_missing"], out["edge_extra"] = vision.edge_compare(
                aligned, self.edges, valid, e["tol_px"], e["blur_sigma"])
        if self.components:                                         # step 5c: presence scores
            s = self.cfg["presence"]["search_px"]
            out["presence"] = np.array([vision.presence_score(aligned, self.template_u8, box, s)
                                        for _, box in self.components])
        return out

    # step 6
    def pc_mask(self, prep, params=None):
        """Step 6b: PatchCore map > threshold; regions smaller than patchcore.min_area_px are dropped."""
        if "pc_map" not in prep:
            return None
        p = params or self.params
        look = vision.inner_valid(prep["valid"], self.cfg["detect"]["border_margin_px"])
        strong = (prep["pc_map"] > p["pc_threshold"]) & look
        # patchcore.low_threshold (hysteresis, as in Canny): pixels above this LOWER value are kept only when their
        # region also holds a pixel above pc_threshold - a found spot grows to its full extent, but weak pixels
        # alone never start a new region (so no new false alarms on good boards)
        low = p.get("pc_low", self.cfg["patchcore"].get("low_threshold"))
        m = ((prep["pc_map"] > low) & look) if low is not None and low < p["pc_threshold"] else strong
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= self.cfg["patchcore"]["min_area_px"]
        if m is not strong:
            seeded = np.zeros(n, bool)
            seeded[np.unique(lab[strong])] = True
            keep &= seeded
        return keep[lab]

    def threshold_raw(self, prep, params=None):
        p = params or self.params
        d = self.cfg["detect"]
        look = vision.inner_valid(prep["valid"], d["border_margin_px"])
        if self.method == "patchcore":                              # deep map only
            raw = np.zeros(look.shape, np.uint8)
        else:                                                       # step 6a: |I - mean| > k*std (L3)
            raw = vision.threshold(prep["diff"], self.std, look, p["k_sigma"], d["abs_min_diff"],
                                   p.get("hysteresis_low", d["hysteresis_low"]))
        pcm = self.pc_mask(prep, p)
        if pcm is not None:                                         # step 6b: OR the PatchCore regions in
            raw[pcm] = 255
        if "edge_missing" in prep:                                  # step 6c: closing in step 7 joins these
            raw[(prep["edge_missing"] | prep["edge_extra"]) & look] = 255
        return raw

    # steps 6-7
    def candidate_mask(self, prep, params=None, raw=None):
        p = params or self.params
        d = self.cfg["detect"]
        if raw is None:
            raw = self.threshold_raw(prep, p)
        cleaned = vision.clean(raw, p["open_ksize"], p.get("close_ksize", d["close_ksize"]), p["min_area_px"])
        return raw, cleaned

    def presence_check(self, prep, presence_k=None):
        """Step 5c verdict per component: flagged when its match is more than k spreads below good parts.

        A flag is STRONG (z >= presence.strong_z) when the component no longer looks like itself at all:
        it is gone ("missing") or, for a pin, bent away. A bent pin still comes out of the board, so the
        bottom strip of its box still matches the golden pin's base (NCC >= presence.pin_base_ncc);
        a missing pin leaves an empty base. A WEAK flag (k < z < strong_z) means something is ON the
        component (melt, scratch): its blobs are reported and named instead of the whole box."""
        if not self.components:
            return []
        p = self.cfg["presence"]
        k = self.params["presence_k"] if presence_k is None else presence_k
        z = (self.p_mu - prep["presence"]) / self.p_sd
        out = []
        for (name, box), sc, zz in zip(self.components, prep["presence"], z):
            c = {"name": name, "box": box, "score": float(sc), "z": float(zz), "missing": bool(zz > k),
                 "strong": bool(zz >= p["strong_z"]), "label": None}
            if c["missing"] and c["strong"]:
                c["label"] = "missing"
                if name in p.get("bendable", []) and "aligned" in prep:
                    side = p.get("pin_base_side", "bottom")
                    side = side.get(name, "bottom") if isinstance(side, dict) else side
                    c["base_ncc"] = self._base_ncc(prep["aligned"], box, p["pin_base_px"], side=side)
                    if c["base_ncc"] >= p["pin_base_ncc"]:
                        c["label"] = "bent"
            out.append(c)
        return out

    def _base_ncc(self, img, box, h, pad=4, side="bottom"):
        """How well the h px strip on the `side` of a pin box where the pin leaves the board (bottom for
        PCB1's upright pins, right for PCB3's sideways header pins) match the golden pin's base
        (best NCC within +-pad px)."""
        x0, y0, x1, y1 = box
        if side == "top":
            y1 = y0 + h
        elif side == "left":
            x1 = x0 + h
        elif side == "right":
            x0 = x1 - h
        else:                                                       # bottom (default, as before)
            y0 = y1 - h
        tpl = self.template_u8[y0:y1, x0:x1]
        win = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        if tpl.std() < 1e-3 or win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            return 0.0
        return float(np.nanmax(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)))

    def detect(self, prep, params=None, raw=None):
        """Steps 5c-8: threshold blobs plus one box blob per component that is gone or bent (strong flag),
        named by the presence check. Threshold blobs inside such a box are dropped (the box covers them).
        Blobs touching a weakly flagged component are kept and may not be called noise."""
        if self.parts is not None:
            return self.detect_parts(prep)
        p = params or self.params
        raw, cleaned = self.candidate_mask(prep, p, raw)
        checks = self.presence_check(prep, p.get("presence_k"))
        measured = measure_blobs(cleaned, prep["diff"], self.mm)
        centred = lambda b, box: (box[0] <= (b["bbox"][1] + b["bbox"][3]) / 2 < box[2]
                                  and box[1] <= (b["bbox"][0] + b["bbox"][2]) / 2 < box[3])
        # presence.name_blobs_on_parts: a fixed part flagged "missing" that has a threshold blob ON it is often
        # still there with something on it (melt, scratch). Then the classifier names that blob instead of the
        # whole box being called "missing"; an empty flagged part (no blob on it) is still reported missing.
        on_part = []
        if self.cfg["presence"].get("name_blobs_on_parts", False):
            for c in checks:
                if c["label"] == "missing" and c["name"] not in self.cfg["presence"].get("bendable", []) \
                        and any(centred(b, c["box"]) for b in measured):
                    c["label"], c["on_part"] = None, True
                    on_part.append(c["box"])
        flagged = [c for c in checks if c["label"]]
        boxes = [c["box"] for c in flagged]
        # threshold blobs CENTRED in such a box are dropped (the box covers them); blobs are not cut at the box
        # edge - cutting left small slivers just outside the box that were reported as extra defects
        blobs = [b for b in measured if not any(centred(b, box) for box in boxes)]
        # A blob touching a pin that is gone or bent IS that pin (a bent pin lies next to its box as a bright
        # line that would otherwise look like a scratch). It is merged INTO the pin's report, so the pin is
        # reported once: before, the empty pin box and the bent wire were two reports of the same defect.
        g = self.cfg["presence"].get("adopt_px", 0)
        bendable = self.cfg["presence"].get("bendable", [])
        pins = [c for c in flagged if c["name"] in bendable] if g > 0 else []
        # (the adopted blobs stay in the blob list with merged=True: the step-9 classifier still learns from
        #  them exactly as before, they are only left out of the REPORT - see finish())
        adopted = {c["name"]: [] for c in pins}
        for b in blobs:
            r0, c0, r1, c1 = b["bbox"]
            hit = [c for c in pins for x0, y0, x1, y1 in [c["box"]]
                   if c0 < x1 + g and x0 - g < c1 and r0 < y1 + g and y0 - g < r1]
            if hit:
                if self.cfg["presence"].get("bent_rule", "base") == "outside":
                    # labels are decided below from the blobs themselves: give the blob to the NEAREST pin box
                    cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
                    pin = min(hit, key=lambda c: max(c["box"][0] - cx, 0, cx - c["box"][2]) ** 2
                              + max(c["box"][1] - cy, 0, cy - c["box"][3]) ** 2)
                else:
                    pin = next((c for c in hit if c["label"] == "bent"), hit[0])
                adopted[pin["name"]].append(b)
                b.update(forced=pin["label"], merged=True)
        # bent_rule "outside" (PCB3: sideways pins / IR LED legs, where the strip at the pin's base looks the
        # same whether the pin is bent or gone): a part that left its box is BENT when it reappears next to the
        # box (an adopted blob reaching outside it), MISSING when nothing new is there.
        pres = self.cfg["presence"]
        if pres.get("bent_rule", "base") == "outside":
            for c in pins:
                x0, y0, x1, y1 = c["box"]
                out_px = 0
                for b in adopted[c["name"]]:
                    rr, cc = np.nonzero(b["crop"])
                    rr, cc = rr + b["bbox"][0], cc + b["bbox"][1]
                    out_px += int(((cc < x0) | (cc >= x1) | (rr < y0) | (rr >= y1)).sum())
                c["outside_px"] = out_px
                c["label"] = "bent" if out_px >= pres.get("bent_min_outside_px", 30) else "missing"
                for b in adopted[c["name"]]:
                    b["forced"] = c["label"]
        missing_blobs = []
        for c in flagged:
            x0, y0, x1, y1 = c["box"]
            m = np.zeros(cleaned.shape, bool)
            m[y0:y1, x0:x1] = True
            for b in adopted.get(c["name"], []):
                r0, c0, r1, c1 = b["bbox"]
                m[r0:r1, c0:c1] |= b["crop"]
            # box + adopted blobs are ONE defect even when a small gap separates them
            lab = group_fragments(m, 1, 2 * g + 2) if g > 0 else m.astype(int)
            regs = sorted(regionprops(lab, intensity_image=prep["diff"]), key=lambda r: -r.area)
            b = _region_to_blob(regs[0], self.mm, regs[0].intensity_mean)
            b.update(name=c["label"], confidence=1.0, component=c["name"],
                     n_merged=len(adopted.get(c["name"], [])))
            missing_blobs.append(b)
        self.add_features(blobs, prep)
        # Blobs on a component the presence check found changed may not be called noise. (Letting PatchCore
        # vouch for blobs the same way was tried: on train+val it found no extra defect and added 13 false
        # alarms - thin lines on the transducer rims of upside-down photos - so kNN filters those as before.)
        weak = [c["box"] for c in checks if c["missing"] and not c["label"]] \
            if self.cfg["presence"].get("weak_sure", True) else []
        weak += on_part                  # a blob on a part flagged as changed is a real defect, never "noise"
        for b in blobs:
            r0, c0, r1, c1 = b["bbox"]
            b["sure"] = b.get("merged", False) or \
                any(c0 < x1 and x0 < c1 and r0 < y1 and y0 < r1 for x0, y0, x1, y1 in weak)
        return raw, cleaned, blobs, missing_blobs, checks

    def detect_parts(self, prep):
        """Part-based steps 5-8 (src/parts.py): split foreground / background, measure the body and each lead,
        compare every measurement with its normal range from the good photos. The defects come out already
        named (rules), so they skip the step-9 classifier, like the presence-check boxes do."""
        from .parts import ImageClassifier, image_info, region_blob
        fg, found, f = self.parts.inspect(prep["bgr"])
        named = [region_blob(region, name, why, self.mm) for name, region, why in found if region.any()]
        if self.cfg["parts"].get("supervised"):                     # supervised variant: SVM decides per photo
            prep["parts_info"] = image_info(self.parts, f, found)
            if isinstance(self.model, ImageClassifier):
                named = self.model.report(prep["parts_info"], self.mm)
        raw = fg.astype(np.uint8) * 255
        cleaned = np.zeros_like(raw)
        for b in named:
            r0, c0, r1, c1 = b["bbox"]
            cleaned[r0:r1, c0:c1][b["crop"]] = 255
        return raw, cleaned, [], named, []

    def finish(self, blobs, missing, model="saved"):
        """Steps 9-10 on detected blobs: name them, drop thin glare lines, PASS/FAIL.
        model: 'saved' = the trained classifier; or any fitted classifier (cross-validation)."""
        model = self.model if isinstance(model, str) else model
        name_blobs(blobs, model, self.allowed, self.features)
        min_w = self.cfg.get("report", {}).get("min_width_mm", 0.0)
        for b in blobs:
            if b.get("forced"):
                b["name"], b["confidence"] = b["forced"], 1.0
            elif b["name"] != "noise" and not b.get("sure") and b["width_mm"] < min_w:
                b["name"], b["confidence"] = "noise", 1.0     # thin line (< min_width_mm) = edge glare
        blobs = missing + blobs
        # merged blobs are already part of their pin's report (one report per pin)
        defects = [b for b in blobs if b["name"] != "noise" and not b.get("merged")]
        verdict = decide(defects, self.cfg["spec"])
        return blobs, defects, verdict

    def add_features(self, blobs, prep):
        """Step 8b: extra numbers for the step-9 classifier besides the blob's shape:
        strength - mean / peak PatchCore score, peak difference in spreads (z), brighter or darker than golden;
        location - where on the (aligned) board the blob sits and which component box it is on
                   (melt happens on pins and solder joints, scratches on the bare board)."""
        S = prep["diff"].shape[0]
        pc = prep.get("pc_map")
        signed = prep["aligned"].astype(np.float32) - self.mean
        nc = len(self.components)
        for b in blobs:
            r0, c0, r1, c1 = b["bbox"]
            m = b["crop"]
            z = (prep["diff"][r0:r1, c0:c1] / self.std[r0:r1, c0:c1])[m]
            sg = signed[r0:r1, c0:c1][m]
            p = pc[r0:r1, c0:c1][m] if pc is not None else np.zeros(1, np.float32)
            cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
            region = next((k for k, (_, (x0, y0, x1, y1)) in enumerate(self.components)
                           if x0 <= cx < x1 and y0 <= cy < y1), nc)
            b.update(pc_mean=float(p.mean()), pc_max=float(p.max()), z_max=float(z.max()),
                     signed=float(sg.mean()), bright_frac=float((sg > 0).mean()), x=cx / S, y=cy / S,
                     region=region, region_onehot=[float(k == region) for k in range(nc + 1)])

    def gt_blobs(self, gt_mask_aligned, gap_px=None):
        """Answer-key defects. Specks closer than match.merge_gap_px are ONE defect (gap_px=0: every speck)."""
        m = self.cfg["match"]
        gap = m.get("merge_gap_px", 0) if gap_px is None else gap_px
        return blobs_from_mask(gt_mask_aligned, self.mm, m["min_gt_area_px"], gap)

    def inspect(self, path, gt_mask_path=None, keep_stages=True):
        """Steps 1-10 on one image. Returns everything the GUI / evaluation need."""
        t0 = time.perf_counter()
        size = self.cfg["image_size"]
        bgr = load_bgr(path, size)
        prep = self.prepare(bgr)                                   # steps 1-5
        raw, cleaned, blobs, missing, checks = self.detect(prep)   # steps 5c-8
        blobs, defects, verdict = self.finish(blobs, missing)      # steps 9-10
        ms = (time.perf_counter() - t0) * 1000.0

        res = {"path": str(path), "category": self.category, "verdict": verdict,
               "defects": defects, "candidates": blobs, "time_ms": ms, "align": prep["align"],
               "part_based": self.parts is not None}
        gt = load_mask(gt_mask_path, size) if gt_mask_path else np.zeros((size, size), bool)
        res["gt_mask"] = self.aligner.warp_mask(gt, prep["M"])
        if keep_stages:
            res["color_aligned"] = self.aligner.warp(bgr, prep["M"])
            res["stages"] = {"gray": prep["pre"]["gray"], "equalized": prep["pre"]["equalized"],
                             "median": prep["pre"]["median"], "aligned": prep["aligned"],
                             "diff": prep["diff"], "pc_map": prep.get("pc_map"),
                             "pc_threshold": self.params.get("pc_threshold"),
                             "threshold": raw, "cleaned": cleaned,
                             "template": np.clip(self.mean, 0, 255).astype(np.uint8),
                             "edge_missing": prep.get("edge_missing"), "edge_extra": prep.get("edge_extra"),
                             "presence": checks}
        return res


def save_tuned(cfg, category, tuned):
    save_json(tuned, category_dir(cfg, category) / "tuned.json")
