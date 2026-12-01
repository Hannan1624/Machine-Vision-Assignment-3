"""Part-based geometric inspection (config: parts.enabled) - used for the MVTec AD transistor.

Instead of comparing every pixel with a golden image (which fails here: the perforated board behind the
transistor shifts from photo to photo), the transistor is split into its PARTS and each part is MEASURED:

Course topics used: thresholding (L3), morphology, skeleton and hysteresis (L6), background subtraction (L2, L16),
PCA line fit (L13). Lab colour and connected components are beyond the lectures (OpenCV / SciPy).

  A. Foreground / background split (segmentation, colour spaces, threshold L3)
       The board is orange copper (saturated colour); the body is black and the leads are silver (no colour).
       Lab colour space: chroma = distance from grey = sqrt((a-128)^2 + (b-128)^2).
       foreground = low chroma.  Holes and strip gaps are also colourless but DARK and small / thin.
  B. Parts (morphology L6 + connected components)
       body  = colourless, opened with a 61x61 square (removes holes, gaps and leads, keeps the big block;
               glare stripes on the body are colourless too, so they stay part of it)
       leads = colourless + brighter than a hole, starting at the body and reaching at least 30 px away;
               one connected component per lead
  C. Measurements (shape analysis: skeleton L6, PCA line fit L13)
       body : centre, angle and size (minAreaRect), solidity (area / convex hull), surface vs a body template
              after DIMMING THE GLARE (each column's median brightness is subtracted, see deglare(); this is
              background estimation + subtraction, L2 / L16)
       leads: count, which side of the body, length along the skeleton, width, direction, bend angle
              (line fits to the top and bottom part of the skeleton), how dark it is just past the tip
              (a good lead ends in a hole). Bend angle and 'ends in a hole' are measured and reported but
              not used: on good transistors they vary too much (bend 0..57 deg) to separate anything.
  D. Normal ranges learned from the GOOD training photos only (no defect photos are used anywhere):
       every measurement gets a robust centre (median) and spread (MAD), and its own tolerance band:
       the furthest any good transistor went from the median, widened by 20%. Outside the band = abnormal.
  E. Rules turn abnormal measurements into named defects:
       no body / body moved or turned / leads on the wrong side  -> misplaced
       body outline or surface changed                            -> damaged_case
       a lead missing or too short (straight)                     -> cut_lead
       a lead pointing elsewhere, bent, or leads merged           -> bent_lead
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .measure import _region_to_blob, skeleton_length

N_LEADS = 3


# ------------------------------------------------------------------ A + B: segmentation
def segment(bgr, p):
    """Return chroma, L, body mask, list of lead masks, dark-hole mask."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = cv2.GaussianBlur(lab[..., 0], (3, 3), 0)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (5, 5), 0)
    neutral = chroma < p["chroma_max"]                     # step A: colourless = transistor (or hole / gap)
    dark = neutral & (L < p["hole_L_max"])                 # holes and strip gaps are colourless AND dark

    k = int(p["body_open_px"])                             # step B: big square opening keeps only the body block
    body = cv2.morphologyEx(neutral.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(body)
    body = (lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.zeros(dark.shape, bool)
    if body.sum() < p["body_min_area_px"]:
        body = np.zeros(dark.shape, bool)
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0

    lead = (neutral & (L > p["lead_L_min"])).astype(np.uint8)
    lead = cv2.morphologyEx(lead, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lead = cv2.morphologyEx(lead, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    lead &= ~body
    leads = []
    if body.any():
        reach = ndi.distance_transform_edt(~body)          # how far each pixel is from the body
        lead &= reach > p["lead_skip_px"]                  # leads touch each other right under the body: skip that band
        near = reach <= p["lead_skip_px"] + p["lead_touch_px"]
        n, lab_, st, _ = cv2.connectedComponentsWithStats(lead.astype(np.uint8))
        leads = [lab_ == i for i in range(1, n)
                 if st[i, cv2.CC_STAT_AREA] >= p["lead_min_area_px"] and near[lab_ == i].any()
                 and reach[lab_ == i].max() >= p["lead_min_reach_px"]]
        # a shadow across a lead splits it in two: a bright colourless piece that starts within join_px of a lead
        # and lies further from the body than that lead's start is the same lead continuing -> joined to it
        jp = int(p.get("lead_join_px", 0))
        if jp > 0 and leads:
            used = np.zeros(n, bool)
            for m in leads:
                used[np.unique(lab_[m])] = True
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * jp + 1, 2 * jp + 1))
            for li, m in enumerate(leads):
                zone = (cv2.dilate(m.astype(np.uint8), k) > 0) & (reach > reach[m].min() + p["lead_min_reach_px"])
                for i in np.unique(lab_[zone & (lab_ > 0)]):
                    if not used[i] and st[i, cv2.CC_STAT_AREA] >= p["lead_piece_min_px"]:
                        leads[li] = leads[li] | (lab_ == i)
                        used[i] = True
    return {"chroma": chroma, "L": L, "body": body, "leads": leads, "dark": dark}


# ------------------------------------------------------------------ C: measurements
def _direction_deg(pts):
    """Direction of a set of (row, col) points from a line fit (PCA), in degrees from straight down."""
    if len(pts) < 3:
        return 0.0
    c = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    dy, dx = vt[0]
    if dy < 0:
        dy, dx = -dy, -dx
    return float(np.degrees(np.arctan2(dx, dy)))


def measure_lead(mask, body, dark):
    """Length, width, root / tip position, direction, bend angle and 'ends in a hole' of one lead."""
    dist_to_body = ndi.distance_transform_edt(~body)
    rr, cc = np.nonzero(mask)
    i_root = int(np.argmin(dist_to_body[rr, cc]))
    root = np.array([rr[i_root], cc[i_root]], float)
    d_root = np.hypot(rr - root[0], cc - root[1])
    tip = np.array([rr[int(np.argmax(d_root))], cc[int(np.argmax(d_root))]], float)

    skel = skeletonize(mask)
    length = max(skeleton_length(skel), 1.0)
    sr, sc = np.nonzero(skel)
    pts = np.stack([sr, sc], 1).astype(float)
    ds = np.hypot(pts[:, 0] - root[0], pts[:, 1] - root[1])
    span = ds.max() if len(ds) else 1.0
    upper = pts[ds <= 0.4 * span]
    lower = pts[ds >= 0.6 * span]
    bend = abs(_direction_deg(lower) - _direction_deg(upper))

    v = tip - root                                          # 'past the tip': a small disc a bit beyond the tip
    v = v / (np.linalg.norm(v) + 1e-6)
    probe = tip + 6 * v
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    disc = (yy - probe[0]) ** 2 + (xx - probe[1]) ** 2 <= 8 ** 2
    hole = float(dark[disc].mean()) if disc.any() else 0.0
    return {"root": root, "tip": tip, "length": length, "width": float(mask.sum()) / length,
            "direction": float(np.degrees(np.arctan2(v[1], v[0]))), "bend": bend, "hole": hole}


def body_measure(body):
    """Body shape from its outline: centre, angle of the long side (-45..45 deg), area, solidity
    (area / convex hull area), fill (area / rotated box area) and the box width and height, all in px."""
    cnts, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if w < h:                                               # angle of the long side, folded into -45..45
        ang -= 90
    ang = (ang + 45) % 90 - 45
    area = float(body.sum())
    hull = float(cv2.contourArea(cv2.convexHull(c)))
    return {"cx": float(cx), "cy": float(cy), "angle": float(ang), "area": area,
            "solidity": area / max(hull, 1.0), "fill": area / max(w * h, 1.0),
            "width": float(max(w, h)), "height": float(min(w, h))}


def deglare(win, body_mask, min_rows=20):
    """Dim the glare on the body. The curved black body reflects the lights as VERTICAL bright stripes that
    move sideways from photo to photo. A stripe is about equally bright all the way down its column, a defect
    is a local spot, so each column's median brightness over the body is taken as that column's glare level
    and subtracted (background estimation + subtraction, applied to reflections)."""
    w = win.astype(np.float32)
    m = body_mask > 0
    col = np.zeros(w.shape[1], np.float32)
    for j in range(w.shape[1]):
        if m[:, j].sum() >= min_rows:
            col[j] = np.median(w[m[:, j], j])
    return w - col[None, :]


def crop_at(img, cy, cx, h, w):
    """h x w window centred at (cy, cx); outside the image = 0. Returns the window and its top-left corner."""
    y0, x0 = int(round(cy)) - h // 2, int(round(cx)) - w // 2
    out = np.zeros((h, w) + img.shape[2:], img.dtype)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + h, img.shape[0]), min(x0 + w, img.shape[1])
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, (y0, x0)


# ------------------------------------------------------------------ D + E: the model
class PartModel:
    """The part-based model of one object. fit() learns a normal range for every measurement from good photos;
    inspect() measures a new photo and names the parts that fall outside their range."""
    BODY_FEATURES = ["cx", "cy", "angle", "area", "solidity", "fill", "width", "height"]
    LEAD_FEATURES = ["root_dx", "length", "width", "tip_dx", "direction"]   # stable on good transistors
    FLOOR = {"cx": 2.0, "cy": 2.0, "angle": 1.0, "area": 400.0, "solidity": 0.005, "fill": 0.005,
             "width": 2.0, "height": 2.0, "root_dx": 2.0, "length": 4.0, "lead_width": 0.5, "tip_dx": 3.0,
             "tip_dy": 3.0, "direction": 2.0, "bend": 3.0, "hole": 0.05}

    def __init__(self, cfg):
        """cfg: the full config; only the parts: section is used here."""
        self.p = cfg["parts"]
        self.mm = None
        self.stats = {}            # feature -> (median, spread)
        self.limit = {}            # feature -> tolerance band in spreads (abnormal = further from the median)
        self.body_mean = self.body_std = None
        self.surface_area_max = None
        self.footprint = None      # where the transistor normally is (absolute pixels)
        self.lead_slots = None     # expected lead masks, body-relative window, one per slot

    # -------------------------------------------------------------- per-image measurements
    def features(self, bgr):
        """Segment one photo (step A) and measure the body and each lead (step C). Leads are sorted left to
        right; if most of them come out of the top of the body, the part is upside down (misplaced)."""
        seg = segment(bgr, self.p)
        f = {"body_found": bool(seg["body"].any()), "seg": seg}
        if not f["body_found"]:
            return f
        b = body_measure(seg["body"])
        f.update({"body_" + k: v for k, v in b.items()})
        leads = [measure_lead(m, seg["body"], seg["dark"]) for m in seg["leads"]]
        for ld, m in zip(leads, seg["leads"]):
            ld["mask"] = m
            ld["root_dx"] = ld["root"][1] - b["cx"]
            ld["tip_dx"] = ld["tip"][1] - b["cx"]
            ld["tip_dy"] = ld["tip"][0] - b["cy"]
        below = [ld for ld in leads if ld["root"][0] > b["cy"]]
        above = [ld for ld in leads if ld["root"][0] <= b["cy"]]
        f["leads_below"] = len(below) >= len(above)        # most leads must come out of the bottom of the body
        f["leads"] = sorted(below if f["leads_below"] else leads, key=lambda d: d["root_dx"])
        return f

    def _lead_slot(self, ld):
        """Which of the 3 lead positions (left, middle, right) this lead is closest to."""
        return int(np.argmin([abs(ld["root_dx"] - self.stats[f"lead{s}_root_dx"][0]) for s in range(N_LEADS)]))

    def _vector(self, f):
        """Flat dict of the numbers that get a normal range."""
        v = {}
        if not f["body_found"]:
            return v
        for k in self.BODY_FEATURES:
            v["body_" + k] = f["body_" + k]
        if len(f["leads"]) == N_LEADS:
            for s, ld in enumerate(f["leads"]):
                for k in self.LEAD_FEATURES:
                    v[f"lead{s}_{k}"] = ld[k]
        return v

    def _z(self, name, x):
        """How many spreads (robust std) a measurement is from the good-part median."""
        med, sd = self.stats[name]
        return (x - med) / sd

    # -------------------------------------------------------------- Phase A: learn from good photos
    def fit(self, bgrs, mm_per_px, log=print):
        """Phase A: learn from GOOD photos only. For each measurement: median and MAD spread (step D), the
        tolerance band, the body surface template and the expected position of each lead."""
        self.mm = mm_per_px
        feats = [self.features(b) for b in bgrs]
        ok = [f for f in feats if f["body_found"] and len(f["leads"]) == N_LEADS and f["leads_below"]]
        log(f"  parts: body + {N_LEADS} leads found in {len(ok)}/{len(feats)} good photos")
        vecs = [self._vector(f) for f in ok]
        for name in vecs[0]:
            x = np.array([v[name] for v in vecs])
            med = float(np.median(x))
            mad = 1.4826 * float(np.median(np.abs(x - med)))
            key = "lead_width" if name.endswith("_width") and name.startswith("lead") else name.split("_", 1)[1]
            self.stats[name] = (med, max(mad, self.FLOOR.get(key, 1e-3)))
        # tolerance band of each measurement: the furthest a good transistor went, widened by `tolerance`
        tol = float(self.p["tolerance"])
        for name in self.stats:
            worst = max(abs(self._z(name, v[name])) for v in vecs)
            self.limit[name] = max(worst * (1 + tol), float(self.p["k_min"]))
        log(f"  parts: {len(self.stats)} measurements, tolerance bands {min(self.limit.values()):.1f} .. "
            f"{max(self.limit.values()):.1f} spreads (furthest good value + {tol:.0%})")

        # body surface template: de-glared body windows lined up on the body centre (Lecture 16: background model)
        H, W = self.p["body_window"]
        bms = [crop_at(f["seg"]["body"].astype(np.uint8), f["body_cy"], f["body_cx"], H, W)[0] for f in ok]
        self.body_mask = np.mean(np.stack(bms), 0) >= 0.9
        stack = np.stack([self._window(f)[0] for f in ok])

        def template(S):
            """Per-pixel median and MAD spread of a stack of body windows (spread has a floor)."""
            med = np.median(S, 0)
            return med, np.maximum(np.median(np.abs(S - med), 0) * 1.4826, self.p["surface_min_std"])
        # the area limit is measured on good photos that were NOT in the template (two halves, swapped), so it
        # is not optimistic; the final template then uses every good photo
        areas = []
        for a, b in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))):
            self.body_mean, self.body_std = template(stack[a])
            areas += [self._surface_blobs(f)[1] for f in ok[b]]
        self.body_mean, self.body_std = template(stack)
        self.surface_area_max = float(max(areas)) * (1 + tol) if areas else 0.0
        log(f"  parts: body surface (de-glared) - largest changed area on a held-out good photo + {tol:.0%} = "
            f"{self.surface_area_max:.0f} px")

        # where the transistor normally is (for 'misplaced') and the expected shape of each lead
        shape = ok[0]["seg"]["body"].shape
        acc = np.zeros(shape, np.float32)
        LH, LW = self.p["lead_window"]
        slots = np.zeros((N_LEADS, LH, LW), np.float32)
        for f in ok:
            fg = f["seg"]["body"].copy()
            for s, ld in enumerate(f["leads"]):
                fg |= ld["mask"]
                slots[s] += crop_at(ld["mask"].astype(np.uint8), f["body_cy"] + LH // 2 - self.p["lead_window_above"],
                                    f["body_cx"], LH, LW)[0]
            acc += fg
        self.footprint = acc / len(ok) >= 0.5
        self.lead_slots = slots / len(ok) >= 0.5
        return self

    # -------------------------------------------------------------- body surface (damaged case)
    def _window(self, f):
        """The de-glared body window of one photo, its body mask and its top-left corner."""
        H, W = self.p["body_window"]
        win, corner = crop_at(f["seg"]["L"], f["body_cy"], f["body_cx"], H, W)
        bm = crop_at(f["seg"]["body"].astype(np.uint8), f["body_cy"], f["body_cx"], H, W)[0] > 0
        if not self.p.get("deglare", True):            # v1: raw brightness (glare stripes left in)
            return win.astype(np.float32), bm, corner
        return deglare(win, bm), bm, corner

    def _surface_blobs(self, f):
        """Compare the de-glared body with the body template (|I - mean| / std > surface_k, then a 3x3
        opening). Returns the largest changed region (full-image mask) and its area in px."""
        win, bm, (y0, x0) = self._window(f)
        e = int(self.p["surface_erode_px"])
        inside = cv2.erode((bm & self.body_mask).astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)) > 0
        z = np.abs(win - self.body_mean) / self.body_std
        m = ((z > self.p["surface_k"]) & inside).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
        big = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
        full = np.zeros(f["seg"]["body"].shape, bool)
        if n > 1:
            keep = lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            ys, xs = np.nonzero(keep)
            ys, xs = ys + y0, xs + x0
            ok = (ys >= 0) & (ys < full.shape[0]) & (xs >= 0) & (xs < full.shape[1])
            full[ys[ok], xs[ok]] = True
        return full, big

    def _expected_lead(self, f, s):
        """Where lead slot s should be in this photo (the learned lead mask placed under the body). Used to
        show a missing lead's position."""
        LH, LW = self.p["lead_window"]
        cy = f["body_cy"] + LH // 2 - self.p["lead_window_above"]
        y0, x0 = int(round(cy)) - LH // 2, int(round(f["body_cx"])) - LW // 2
        out = np.zeros(f["seg"]["body"].shape, bool)
        ys, xs = np.nonzero(self.lead_slots[s])
        ys, xs = ys + y0, xs + x0
        ok = (ys >= 0) & (ys < out.shape[0]) & (xs >= 0) & (xs < out.shape[1])
        out[ys[ok], xs[ok]] = True
        return out

    # -------------------------------------------------------------- Phase B: inspect one photo
    def _range(self, name):
        """Normal range (low, high) of a measurement, in its own units."""
        med, sd = self.stats[name]
        return med - self.limit[name] * sd, med + self.limit[name] * sd

    def _bad(self, name, x):
        """True if the value is outside the tolerance band."""
        return abs(self._z(name, x)) > self.limit[name]

    def _why(self, name, x, **_):
        """Readable reason: the measurement, its value and its normal range, in mm / mm2 / degrees."""
        kind = name.split("_", 1)[1]
        if kind in ("angle", "direction"):
            scale, unit = 1.0, "deg"
        elif kind == "area":
            scale, unit = self.mm ** 2, "mm2"
        elif kind in ("solidity", "fill"):
            scale, unit = 1.0, ""
        else:
            scale, unit = self.mm, "mm"
        lo, hi = self._range(name)
        return f"{name} {x * scale:.2f} {unit} (normal {lo * scale:.2f}..{hi * scale:.2f})"

    def inspect(self, bgr):
        """Returns (foreground mask, list of (name, region mask, reason)) and the measurements."""
        f = self.features(bgr)
        seg = f["seg"]
        fg = seg["body"].copy()
        for m in seg["leads"]:
            fg |= m
        found = []

        # --- misplaced: no body, body moved / turned, leads on the wrong side
        if not f["body_found"]:
            found.append(("misplaced", self.footprint.copy(), "no transistor body found"))
            return fg, found, f
        reasons = [self._why(n, f[n])
                   for n in ("body_cx", "body_cy", "body_angle") if self._bad(n, f[n])]
        if not f["leads_below"]:
            reasons.append("leads are above the body (part turned around)")
        if reasons:
            found.append(("misplaced", self.footprint | fg, "; ".join(reasons)))
            return fg, found, f                 # nothing else is measured on a part in the wrong place

        # --- damaged case: outline (area, solidity, fill, size) or surface
        out = [self._why(n, f[n]) for n in ("body_area", "body_solidity", "body_fill", "body_width",
                                            "body_height") if self._bad(n, f[n])]
        surf, big = self._surface_blobs(f)
        region = np.zeros_like(fg)
        if out:                                   # the missing chunk = convex hull of the body minus the body
            cnts, _ = cv2.findContours(seg["body"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hull = np.zeros(fg.shape, np.uint8)
            cv2.fillPoly(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
            chunk = cv2.morphologyEx(((hull > 0) & ~seg["body"]).astype(np.uint8), cv2.MORPH_OPEN,
                                     np.ones((5, 5), np.uint8)) > 0
            region |= chunk if chunk.any() else seg["body"]
        if big > self.surface_area_max:
            out.append(f"surface changed over {big} px (good photos up to {self.surface_area_max:.0f} px)")
            region |= surf
        if out:
            found.append(("damaged_case", region, "; ".join(out)))

        # --- leads: count, then each lead's measurements
        leads = f["leads"]
        if len(leads) != N_LEADS:
            slots = {}
            for ld in leads:
                slots.setdefault(self._lead_slot(ld), []).append(ld)
            for s in range(N_LEADS):
                exp = self._expected_lead(f, s)
                got = slots.get(s, [])
                if not got:
                    found.append(("cut_lead", exp, f"lead {s + 1} not found"))
                elif len(got) == 1 and len(leads) < N_LEADS and got[0]["mask"].sum() > 1.6 * exp.sum():
                    region = got[0]["mask"] & ~cv2.dilate(exp.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                    found.append(("bent_lead", region if region.any() else got[0]["mask"],
                                  f"lead {s + 1} merged with a neighbour"))
            return fg, found, f
        for s, ld in enumerate(leads):
            bad = [n for n in self.LEAD_FEATURES if self._bad(f"lead{s}_{n}", ld[n])]
            if not bad:
                continue
            exp = self._expected_lead(f, s)
            grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            region = (exp & ~grow(ld["mask"])) | (ld["mask"] & ~grow(exp))
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            z_len = self._z(f"lead{s}_length", ld["length"])
            short_and_straight = z_len < -self.limit[f"lead{s}_length"] and \
                not self._bad(f"lead{s}_direction", ld["direction"])
            name = "cut_lead" if short_and_straight else "bent_lead"
            why = "; ".join(self._why(f"lead{s}_{n}", ld[n]) for n in bad)
            found.append((name, region if region.any() else ld["mask"], f"lead {s + 1}: {why}"))
        return fg, found, f

    # -------------------------------------------------------------- save / load
    def save(self, path):
        """Save everything learned by fit() to one .npz file (models/<object>/parts.npz)."""
        np.savez_compressed(path, stats_names=np.array(list(self.stats), dtype=str),
                            stats=np.array(list(self.stats.values()), np.float64), mm=self.mm,
                            limit=np.array([self.limit[n] for n in self.stats], np.float64),
                            body_mean=self.body_mean, body_std=self.body_std, body_mask=self.body_mask,
                            surface_area_max=self.surface_area_max, footprint=self.footprint,
                            lead_slots=self.lead_slots)

    def load(self, path):
        """Load what save() wrote."""
        d = np.load(path)
        self.stats = {str(n): tuple(v) for n, v in zip(d["stats_names"], d["stats"])}
        self.limit = {n: float(v) for n, v in zip(self.stats, d["limit"])}
        self.mm = float(d["mm"])
        self.body_mean, self.body_std, self.body_mask = d["body_mean"], d["body_std"], d["body_mask"]
        self.surface_area_max = float(d["surface_area_max"])
        self.footprint, self.lead_slots = d["footprint"], d["lead_slots"]
        return self


def region_blob(mask, name, why, mm_per_px, confidence=1.0):
    """One reported defect (same dict as the rest of the pipeline) for a region mask."""
    from skimage.measure import regionprops
    r = regionprops(mask.astype(np.uint8))[0]
    b = _region_to_blob(r, mm_per_px)
    b.update(name=name, confidence=confidence, why=why)
    return b


# ------------------------------------------------------------------ supervised variant (parts.supervised)
CLASSES = ["bent_lead", "cut_lead", "damaged_case", "misplaced"]


def image_info(pm, f, found):
    """Everything the supervised step needs about one photo, so cross-validation can refit the classifier
    per fold without measuring the photo again:
      x       - one number per measurement: how many spreads from the good median (signed, capped at 30),
                plus: body found, 3 leads found, leads below the body, de-glared surface change (vs the limit),
                and how many defects of each type the rules reported
      regions - the rules' defect regions [(name, mask, why)]
      worst   - the part that is furthest outside its normal range (region to report if the rules found none)
    """
    x, worst, worst_r = [], None, -1.0
    have = pm._vector(f) if f["body_found"] else {}
    for name in pm.stats:
        z = float(np.clip(pm._z(name, have[name]), -30, 30)) if name in have else 0.0
        x.append(z)
        if name in have and abs(z) / pm.limit[name] > worst_r:
            worst_r, worst = abs(z) / pm.limit[name], name
    big = pm._surface_blobs(f)[1] if f["body_found"] else 0
    x += [float(f["body_found"]), float(len(f.get("leads", [])) == N_LEADS), float(f.get("leads_below", True)),
          big / max(pm.surface_area_max, 1.0)]
    x += [float(sum(n == c for n, _, _ in found)) for c in CLASSES]
    seg = f["seg"]
    if not f["body_found"]:
        part = pm.footprint.copy()
    elif worst is not None and worst.startswith("lead") and len(f["leads"]) == N_LEADS:
        part = f["leads"][int(worst[4])]["mask"]
    else:
        part = seg["body"]
    why = f"most unusual: {worst} ({worst_r:.1f}x its tolerance)" if worst else "no measurements"
    return {"x": np.array(x, np.float32), "regions": found, "worst_region": part, "worst_why": why}


class ImageClassifier:
    """Supervised step 9 for the part-based method: an SVM (RBF kernel, balanced classes, same setting C as the
    shared pipeline's defect-or-noise SVM) decides per PHOTO: good, or which defect. Trained on labelled photos
    (cross-validated). Where: the rules' region of that type if there is one, else every rule region, else the
    part furthest outside its normal range."""

    def __init__(self, C=1.0):
        """C: SVM softness (same value as the boards' SVM). Features are standardised first."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        self.model = Pipeline([("scale", StandardScaler()),
                               ("svm", SVC(C=C, gamma="scale", class_weight="balanced"))])

    def fit(self, X, y):
        """X: one row of measurements per photo, y: 'good' or the defect type."""
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_one(self, info):
        """Class of one photo ('good' or a defect type)."""
        return str(self.model.predict(info["x"][None])[0])

    def report(self, info, mm):
        """Turn the SVM's answer into reported defects (see the class docstring for where they are placed)."""
        cls = self.predict_one(info)
        if cls == "good":
            return []
        same = [(m, w) for n, m, w in info["regions"] if n == cls and m.any()]
        pick = same or [(m, w) for n, m, w in info["regions"] if m.any()] or [(info["worst_region"], info["worst_why"])]
        return [region_blob(m, cls, f"classifier: {cls} | {w}", mm) for m, w in pick]
