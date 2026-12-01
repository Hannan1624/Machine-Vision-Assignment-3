"""Steps 1-7: the classical machine-vision part of the pipeline.

1 grayscale + resize      (Lecture 2)
2 contrast stretch / histogram equalization (Lecture 3)
3 median filter           (Lecture 4)
4 SIFT + RANSAC alignment (Lectures 10, 12)
5 subtraction from the golden template (Lecture 2; the template is a background model, Lecture 16)
                                       + optional Canny edge comparison (Lecture 6, distance transform)
                                       + optional presence/absence check of known components
                                         (template matching with normalised cross-correlation, Lectures 9, 16)
6 threshold, optional hysteresis (Lectures 3, 6) + missing / extra edge pixels OR-ed in
7 opening / closing       (Lecture 6)
"""
import cv2
import numpy as np
from scipy import ndimage as ndi


# ---------------------------------------------------------------- steps 1-3
def preprocess(bgr, cfg):
    """Return the three cleaned-up versions of the image (steps 1, 2, 3)."""
    p = cfg["preprocess"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)                    # step 1
    eq = enhance_contrast(gray, p["contrast"])                      # step 2
    k = int(p["median_ksize"])
    med = cv2.medianBlur(eq, k) if k > 1 else eq.copy()            # step 3
    s = float(p.get("smooth_sigma", 0) or 0)
    if s > 0:                                                       # step 3b (textures): Gaussian low-pass
        med = cv2.GaussianBlur(med, (0, 0), s)                      # so random grain averages out
    return {"gray": gray, "equalized": eq, "median": med}


def enhance_contrast(gray, mode):
    """Step 2 (Lecture 3, intensity transforms).

    "stretch"  : linear contrast stretch so the 1st..99th percentile fills 0..255.
                 Same idea as equalization but it does not blow up the noise in big flat
                 areas (e.g. a dark background), so it is the default.
    "equalize" : global histogram equalization (cv2.equalizeHist).
    "none"     : leave the image as it is.
    """
    if mode == "equalize":
        return cv2.equalizeHist(gray)
    if mode == "stretch":
        lo, hi = np.percentile(gray, (1, 99))
        if hi - lo < 1:
            return gray.copy()
        out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
        return np.clip(out, 0, 255).astype(np.uint8)
    return gray.copy()


# ---------------------------------------------------------------- step 4
class Aligner:
    """Lines an image up with the golden template.

    SIFT finds and matches points on both images; RANSAC keeps the rotation + shift
    that most matched pairs agree with; then the image is warped (rotated) once.

    A RANSAC answer is only used if it passes three sanity checks; otherwise the image is left as it is:
      - the scale stays close to 1 (the camera does not zoom; a scale of ~0 squashes the image flat)
      - the rotation is within max_rotation_deg
      - the warped image really matches the template better than the unwarped one
    """

    def __init__(self, reference, cfg):
        a = cfg["align"]
        self.enabled = a["enabled"]
        self.ratio = a["ratio_test"]
        self.ransac_px = a["ransac_px"]
        self.min_inliers = a["min_inliers"]
        self.max_scale = a.get("max_scale_change", 0.1)
        self.max_rot = a.get("max_rotation_deg", 180)
        self.rotation_search = a.get("rotation_search", False)
        self.ref = reference
        self.h, self.w = reference.shape[:2]
        self.sift = cv2.SIFT_create(contrastThreshold=a.get("sift_contrast", 0.04))
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.kp_ref, self.des_ref = self.sift.detectAndCompute(reference, None)

    def estimate(self, img):
        if not self.enabled:
            return np.float32([[1, 0, 0], [0, 1, 0]]), {"matches": 0, "inliers": 0, "ok": True}
        M, info = self._estimate_sift(img)
        if info["ok"] or not self.rotation_search:
            return M, info
        R, angle = self._search_rotation(img)
        if self._misfit(img, R) < self._misfit(img, M):
            info.update(ok=True, method=f"rotation search ({angle:+.1f}°)")
            return R, info
        return M, info

    def _search_rotation(self, img, small=128):
        """Fallback for parts that spin on the table and give SIFT too little to hold on to (shiny metal):
        try every angle around the image centre on a small copy, keep the one that fits the template best."""
        ref_s = cv2.resize(self.ref, (small, small), interpolation=cv2.INTER_AREA).astype(np.float32)
        img_s = cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA)
        c = (small / 2, small / 2)

        def cost(a):
            R = cv2.getRotationMatrix2D(c, a, 1.0)
            w = cv2.warpAffine(img_s, R, (small, small), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return float(np.abs(w.astype(np.float32) - ref_s).mean())

        best = min(np.arange(0, 360, 3.0), key=cost)
        best = min(np.arange(best - 3, best + 3.01, 0.5), key=cost)
        return cv2.getRotationMatrix2D((self.w / 2, self.h / 2), float(best), 1.0).astype(np.float32), float(best)

    def _estimate_sift(self, img):
        M = np.float32([[1, 0, 0], [0, 1, 0]])
        info = {"matches": 0, "inliers": 0, "ok": False}
        if self.des_ref is None or len(self.kp_ref) < 3:
            return M, info
        kp, des = self.sift.detectAndCompute(img, None)
        if des is None or len(kp) < 3:
            return M, info
        pairs = self.matcher.knnMatch(des, self.des_ref, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        info["matches"] = len(good)
        if len(good) < 3:
            return M, info
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp_ref[m.trainIdx].pt for m in good])
        est, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                   ransacReprojThreshold=self.ransac_px,
                                                   maxIters=2000, confidence=0.995)
        if est is None:
            return M, info
        info["inliers"] = int(inliers.sum())
        if info["inliers"] < self.min_inliers:
            return M, info
        scale = float(np.hypot(est[0, 0], est[1, 0]))
        angle = abs(float(np.degrees(np.arctan2(est[1, 0], est[0, 0]))))
        if abs(scale - 1.0) > self.max_scale or angle > self.max_rot:
            info["rejected"] = "scale/rotation"
            return M, info
        est = est.astype(np.float32)
        if self._misfit(img, est) >= self._misfit(img, M):
            info["rejected"] = "no better than unwarped"
            return M, info
        info["ok"] = True
        return est, info

    def _misfit(self, img, M):
        """Mean grey-level difference to the template, over the part of the image the warp keeps."""
        warped = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR)
        valid = self.valid_region(M)
        if valid.sum() < 0.5 * valid.size:
            return float("inf")
        return float(np.abs(warped.astype(np.float32) - self.ref.astype(np.float32))[valid].mean())

    def warp(self, img, M, nearest=False):
        flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpAffine(img, M, (self.w, self.h), flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def valid_region(self, M):
        ones = np.full((self.h, self.w), 255, np.uint8)
        return cv2.warpAffine(ones, M, (self.w, self.h), flags=cv2.INTER_NEAREST, borderValue=0) > 0

    def warp_mask(self, mask, M):
        m = mask.astype(np.uint8) * 255
        return cv2.warpAffine(m, M, (self.w, self.h), flags=cv2.INTER_NEAREST, borderValue=0) > 127


def describe_transform(M):
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return {"rotation_deg": round(angle, 2), "shift_px": [round(float(M[0, 2]), 1), round(float(M[1, 2]), 1)]}


# ---------------------------------------------------------------- steps 5-7
def difference(aligned, mean):
    """Step 5: |current - golden| for every pixel (float)."""
    return np.abs(aligned.astype(np.float32) - mean)


def inner_valid(valid, border_px=0):
    """The valid region shrunk by border_px, so the warped image edge is ignored."""
    if border_px <= 0:
        return valid
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * border_px + 1, 2 * border_px + 1))
    return cv2.erode(valid.astype(np.uint8), k) > 0


def threshold(diff, std, valid, k_sigma, abs_min, low_ratio=1.0):
    """Step 6: hysteresis thresholding of the difference image (valid = region to look at).

    The HIGH cut-off is set per pixel by the good parts: k_sigma x normal spread,
    never lower than abs_min. Pixels above it are "strong" (surely a defect).
    The LOW cut-off is low_ratio x the high one. Pixels between the two are "weak"
    and are kept only when they touch a strong pixel (8-connected), so a defect is
    grown out to its faint edges while isolated faint noise is dropped.
    low_ratio = 1 gives the plain single threshold.
    """
    high = np.maximum(k_sigma * std, abs_min)
    strong = (diff > high) & valid
    if low_ratio >= 1.0:
        return strong.astype(np.uint8) * 255
    weak = (diff > low_ratio * high) & valid                     # includes the strong pixels
    n, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False                                              # background
    return keep[labels].astype(np.uint8) * 255


# ---------------------------------------------------------------- presence / absence (step 5c)
def presence_score(img, template_u8, box, search_px):
    """How well one component region of the image matches the golden part: the best normalized
    cross-correlation (1 = identical pattern) while sliding the template patch +-search_px."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    tpl = template_u8[y0:y1, x0:x1]
    win = img[max(0, y0 - search_px):min(h, y1 + search_px), max(0, x0 - search_px):min(w, x1 + search_px)]
    if tpl.std() < 1e-3 or win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
        return 1.0
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    v = float(np.nanmax(r)) if np.isfinite(r).any() else 0.0
    return v


# ---------------------------------------------------------------- edge comparison (steps 5b / 6b)
def canny_auto(gray, sigma=1.5):
    """Canny with thresholds set from the image itself: Gaussian blur, then 0.66x / 1.33x the median."""
    b = cv2.GaussianBlur(gray, (0, 0), sigma)
    med = float(np.median(b))
    lo, hi = int(max(0.0, 0.66 * med)), int(min(255.0, 1.33 * med))
    return cv2.Canny(b, lo, hi) > 0


def stable_edges(edge_count, n_images, min_stable):
    """Template edges: pixels that were an edge (within +-1 px) in at least min_stable of the good images."""
    return edge_count >= min_stable * n_images


def edge_compare(aligned, stable, valid, tol_px, sigma=1.5):
    """Step 5b: compare the image's edges with the template's stable edges.

    distanceTransform gives, for every pixel, the distance to the nearest edge pixel, so
      missing = template edges with no image edge within tol_px  (e.g. a leg that is not there)
      extra   = image edges with no template edge within tol_px  (something new on the part)
    """
    img_e = canny_auto(aligned, sigma) & valid
    d_img = cv2.distanceTransform((~img_e).astype(np.uint8), cv2.DIST_L2, 3)
    d_tpl = cv2.distanceTransform((~stable).astype(np.uint8), cv2.DIST_L2, 3)
    missing = stable & valid & (d_img > tol_px)
    extra = img_e & (d_tpl > tol_px)
    return missing, extra


def clean(mask, open_ksize, close_ksize, min_area):
    """Step 7: opening removes specks, closing joins broken pieces, holes are filled,
    then blobs smaller than min_area are dropped."""
    m = mask
    if open_ksize and open_ksize > 1:
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
    if close_ksize and close_ksize > 1:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    m = (ndi.binary_fill_holes(m > 0).astype(np.uint8)) * 255     # fill holes enclosed by a blob
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return (keep[lab]).astype(np.uint8) * 255
