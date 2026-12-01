"""Step 8: split the mask into blobs and measure each one (connected components, skeleton length: Lecture 6).

Each blob becomes a dict with its size (for the report and the PASS/FAIL spec)
and its shape (the feature vector used by kNN in step 9).
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize


def skeleton_length(skel):
    """Length of a 1-pixel-wide skeleton: straight steps count 1, diagonal steps count sqrt(2)."""
    s = skel.astype(bool)
    n = int(s.sum())
    if n <= 1:
        return float(n)
    straight = (s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum()
    diagonal = (s[:-1, :-1] & s[1:, 1:]).sum() + (s[:-1, 1:] & s[1:, :-1]).sum()
    return float(straight + math.sqrt(2) * diagonal)


def _region_to_blob(r, mm_per_px, mean_diff=0.0):
    crop = r.image
    skel_len = skeleton_length(skeletonize(ndi.binary_fill_holes(crop)))
    major = float(r.axis_major_length if hasattr(r, "axis_major_length") else r.major_axis_length)
    minor = max(float(r.axis_minor_length if hasattr(r, "axis_minor_length") else r.minor_axis_length), 1.0)
    elongation = max(major, 1.0) / minor
    # Line-like blobs (scratch, crack): length along the skeleton, so zigzags are followed.
    # Compact blobs (missing part): the skeleton of a round blob is meaningless, use its longest axis.
    length_px = max(skel_len, major, 1.0) if elongation >= 3 else max(major, 1.0)
    area_px = int(r.area)
    width_px = area_px / length_px
    return {
        "bbox": tuple(int(v) for v in r.bbox),   # (min_row, min_col, max_row, max_col)
        "crop": crop,                            # the blob's pixels inside its bbox
        "centroid": (float(r.centroid[0]), float(r.centroid[1])),
        "area_px": area_px,
        "length_px": length_px,
        # ---- size (mm) ----
        "length_mm": length_px * mm_per_px,
        "width_mm": width_px * mm_per_px,
        "area_mm2": area_px * mm_per_px ** 2,
        # ---- shape ----
        "elongation": elongation,                # long side / short side
        "solidity": float(r.solidity),           # blob area / rubber-band (convex hull) area
        "mean_diff": float(mean_diff),           # how strong the difference is (step 5)
    }


def measure_blobs(mask, diff, mm_per_px):
    """Label the blobs (1, 2, 3, ...) and measure each one."""
    lab = label(mask > 0, connectivity=2)
    blobs = []
    for r in regionprops(lab, intensity_image=diff):
        md = getattr(r, "intensity_mean", None)
        if md is None:
            md = r.mean_intensity
        blobs.append(_region_to_blob(r, mm_per_px, md))
    return blobs


def group_fragments(mask, min_area=1, gap_px=0):
    """Label image of answer-key DEFECTS: pieces of at least min_area px; pieces closer than gap_px are one
    defect (the VisA masks draw one melted joint as several separate specks along the pin)."""
    import cv2
    lab = label(mask > 0, connectivity=2)
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False
    pieces = keep[lab]
    if gap_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_px + 1, gap_px + 1))
        groups = label(cv2.dilate(pieces.astype(np.uint8), k) > 0, connectivity=2)
        return np.where(pieces, groups, 0)
    return np.where(pieces, lab, 0)


def blobs_from_mask(mask, mm_per_px=1.0, min_area=1, gap_px=0):
    """Answer-key blobs (no difference image needed); see group_fragments for gap_px."""
    lab = group_fragments(mask, min_area, gap_px)
    return [_region_to_blob(r, mm_per_px) for r in regionprops(lab) if r.area >= min_area]


def blob_full_mask(blob, shape):
    m = np.zeros(shape, bool)
    r0, c0, r1, c1 = blob["bbox"]
    m[r0:r1, c0:c1] = blob["crop"]
    return m
